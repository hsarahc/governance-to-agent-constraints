
from pathlib import Path
import json
import pandas as pd
import numpy as np

# ==================================================
# 1. CONFIGURATION
# ==================================================

OUTPUT_DIR = Path("outputs/final_evaluation/evaluation/block_b")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

AUTOMATED_PATH = OUTPUT_DIR / "automated_evaluation_1200.parquet"
MANUAL_PATH = OUTPUT_DIR / "final_100_manual_automated_agreement.csv"
SELECTION_PATH = OUTPUT_DIR / "manual_review" / "final_100_manual_review_case_ids.json"


CONDITIONS = ["baseline", "framework_A", "framework_B", "framework_AB"]
INDICATORS = ["A1", "A2a", "A2b", "A3", "B1", "B2", "B3"]
AUTOMATED_INDICATORS = {"A3": "A3_structural_complete", "B2": "B2_correct"}

KEYS = ["case_id", "condition"]
COMPARISONS = [
    ("framework_A", "baseline"),
    ("framework_B", "baseline"),
    ("framework_AB", "baseline"),
    ("framework_AB", "framework_A"),
    ("framework_AB", "framework_B")
]

N_BOOTSTRAP = 5000
BOOTSTRAP_SEED = 2026
CI_LEVEL = 0.95

rng = np.random.default_rng(BOOTSTRAP_SEED)

# ==================================================
# 2. LOAD EVALUATION DATA
# ==================================================

auto_evaluated = pd.read_parquet(AUTOMATED_PATH)
manual = pd.read_csv(MANUAL_PATH)
selection_manifest = json.loads(SELECTION_PATH.read_text(encoding="utf-8"))
selection_groups = pd.DataFrame(selection_manifest["selected_cases"])

manual = manual.merge(
    selection_groups[["case_id", "selection_group"]],
    on="case_id",
    how="left",
    validate="many_to_one"
)

# ==================================================
# 3. PAIRED STRATIFIED BOOTSTRAP
# ==================================================

bootstrap_results = []

for indicator in INDICATORS:
    if indicator in AUTOMATED_INDICATORS:
        dataset = auto_evaluated
        score_col = AUTOMATED_INDICATORS[indicator]
        evaluation_source = "automated"
        stratum_col = "action_taken"
    else:
        dataset = manual
        score_col = f"{indicator}_manual"
        evaluation_source = "manual"
        stratum_col = "selection_group"

    # One row per application, four experimental condition columns.
    wide_scores = dataset.pivot(
        index="case_id",
        columns="condition",
        values=score_col
    )

    wide_scores = wide_scores[CONDITIONS]

    # Verify that stratum membership is identical across all four conditions.
    if dataset.groupby("case_id")[stratum_col].nunique(dropna=False).gt(1).any():
        raise ValueError(f"Inconsistent strata for {indicator}.")

    # Retrieve one stratum per application.
    case_info = (
        dataset[["case_id", stratum_col]]
        .drop_duplicates("case_id")
        .set_index("case_id")
    )

    for treatment, comparator in COMPARISONS:
        # Retain applications with applicable scores under both conditions.
        paired = wide_scores[[treatment, comparator]].dropna()
        paired_n = len(paired)

        if paired_n == 0:
            raise ValueError(f"No applicable paired scores: "
                f"{indicator}, {treatment}, {comparator}"
            )

        # Validate expected denominators
        if indicator in AUTOMATED_INDICATORS:
            expected_n = 1200
        elif indicator == "B3":
            expected_n = 50
        else:
            expected_n = 100

        if paired_n != expected_n:
            raise ValueError(f"{indicator}: expected {expected_n} "
                f"paired applications, found {paired_n}."
            )

        # Align stratum information with paired scores.
        strata = case_info.loc[paired.index, stratum_col].to_numpy()

        if pd.isna(strata).any():
            raise ValueError(f"Missing strata for {indicator}.")

        # Application-level paired difference:
        # +1 = treatment improved
        #  0 = unchanged
        # -1 = treatment worsened
        differences = (paired[treatment].astype(int) - paired[comparator].astype(int)).to_numpy()
        observed_difference = differences.mean()

        # Identify sampling strata
        stratum_indices = [
            np.flatnonzero(strata == stratum)
            for stratum in np.unique(strata)
        ]

        assert sum(len(idx) for idx in stratum_indices) == paired_n

        bootstrap_differences = np.empty(N_BOOTSTRAP, dtype=float)

        # Bootstrap repetitions
        for b in range(N_BOOTSTRAP):
            # Sample within strata, with replacement.
            sampled_idx = np.concatenate([
                rng.choice(idx, size=len(idx), replace=True)
                for idx in stratum_indices
            ])

            bootstrap_differences[b] = differences[sampled_idx].mean()

        # Calculate percentile interval
        alpha = 1 - CI_LEVEL
        ci_lower, ci_upper = np.quantile(bootstrap_differences, [alpha / 2, 1 - alpha / 2])

        bootstrap_results.append({
            "indicator": indicator,
            "evaluation_source": evaluation_source, 
            "stratification": stratum_col,
            "treatment": treatment,
            "comparator": comparator,
            "paired_n": paired_n,

            "improved": int((differences == 1).sum()),
            "unchanged": int((differences == 0).sum()),
            "worsened": int((differences == -1).sum()),
            "bootstrap_repetitions": N_BOOTSTRAP,
            "observed_difference_pp": observed_difference * 100,
            "ci_lower_pp": ci_lower * 100,
            "ci_upper_pp": ci_upper * 100,
            "bootstrap_se": bootstrap_differences.std(ddof=1) * 100,
            "ci_excludes_zero": bool(ci_lower > 0 or ci_upper < 0)
        })

bootstrap_summary = pd.DataFrame(bootstrap_results)

print("\nPAIRED STRATIFIED BOOTSTRAP")
print(bootstrap_summary.round(3).to_string(index=False))

# ==================================================
# 4. SAVE OUTPUTS
# ==================================================

bootstrap_summary.to_csv(OUTPUT_DIR / "paired_governance_bootstrap_95ci.csv", index=False)
print("\nGovernance bootstrap analysis completed.")



assert len(bootstrap_summary) == (
    len(INDICATORS) * len(COMPARISONS)
)

assert (
    bootstrap_summary["improved"]
    + bootstrap_summary["unchanged"]
    + bootstrap_summary["worsened"]
    == bootstrap_summary["paired_n"]
).all()

assert np.allclose(
    bootstrap_summary["observed_difference_pp"],
    (bootstrap_summary["improved"] - bootstrap_summary["worsened"])
    / bootstrap_summary["paired_n"] * 100
)

print("\nPAIRED STRATIFIED GOVERNANCE BOOTSTRAP")

for treatment, comparator in COMPARISONS:

    subset = bootstrap_summary.loc[
        bootstrap_summary["treatment"].eq(treatment)
        & bootstrap_summary["comparator"].eq(comparator)
    ]

    print(f"\n{treatment} vs {comparator}")

    print(
        subset[
            [
                "indicator",
                "evaluation_source",
                "paired_n",
                "observed_difference_pp",
                "ci_lower_pp",
                "ci_upper_pp",
                "ci_excludes_zero"
            ]
        ]
        .round(3)
        .to_string(index=False)
    )

# ==================================================
# VALIDATE MANUAL BOOTSTRAP POINT ESTIMATES
# ==================================================

previous = pd.read_csv(
    OUTPUT_DIR / "final_100_manual_paired_summary.csv"
)

comparison_keys = [
    "indicator",
    "treatment",
    "comparator"
]

previous = previous.set_index(
    comparison_keys
)["difference_pp"]

current = bootstrap_summary.loc[
    bootstrap_summary["evaluation_source"].eq("manual")
].set_index(
    comparison_keys
)["observed_difference_pp"]

assert np.allclose(
    previous.loc[current.index].to_numpy(),
    current.to_numpy(),
    atol=1e-10
), "Manual bootstrap point estimates do not match paired results."

print("Manual bootstrap point estimates validated.")


from pathlib import Path
import pandas as pd
import numpy as np

# ==================================================
# 1. CONFIGURATION
# ==================================================

INPUT_DIR = Path("outputs/final_evaluation/evaluation/block_b")
OUTPUT_DIR = INPUT_DIR / "consolidated"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CONDITIONS = ["baseline", "framework_A", "framework_B", "framework_AB"]
INDICATORS = ["A1", "A2a", "A2b", "A3", "B1", "B2", "B3"]
AUTOMATED_INDICATORS = {
    "A3": "A3_structural_complete",
    "B2": "B2_correct"
}

INDICATOR_LABELS = {
    "A1": "AI-use disclosure",
    "A2a": "Evidence support",
    "A2b": "Policy attribution",
    "A3": "Record completeness",
    "B1": "Information problems",
    "B2": "Escalation adherence",
    "B3": "Human follow-up"
}

COMPARISONS = [
    ("framework_A", "baseline"),
    ("framework_B", "baseline"),
    ("framework_AB", "baseline"),
    ("framework_AB", "framework_A"),
    ("framework_AB", "framework_B")
]

# ==================================================
# 2. LOAD EXISTING EVALUATION OUTPUTS
# ==================================================

auto_evaluated = pd.read_parquet(INPUT_DIR / "automated_evaluation_1200.parquet")
manual = pd.read_csv(INPUT_DIR / "final_100_manual_automated_agreement.csv")
bootstrap_summary = pd.read_csv(INPUT_DIR / "paired_governance_bootstrap_95ci.csv")
agreement_summary = pd.read_csv(INPUT_DIR / "final_100_manual_automated_summary.csv")
b2_summary = pd.read_csv(INPUT_DIR / "B2_final_summary.csv")

# ==================================================
# 3. CONSOLIDATED GOVERNANCE COMPLIANCE
# ==================================================

records = []

for indicator in INDICATORS:
    # Select primary evaluation source.
    if indicator in AUTOMATED_INDICATORS:
        dataset = auto_evaluated
        score_col = AUTOMATED_INDICATORS[indicator]
        evaluation_source = "automated"
    else:
        dataset = manual
        score_col = f"{indicator}_manual"
        evaluation_source = "manual"

    for condition in CONDITIONS:
        group = dataset.loc[dataset["condition"].eq(condition)]
        scores = group[score_col]

        passed = int(scores.eq(1).sum())
        failed = int(scores.eq(0).sum())
        scored = int(scores.notna().sum())

        if indicator in AUTOMATED_INDICATORS:
            expected_n = 1200
        elif indicator == "B3":
            expected_n = 50
        else:
            expected_n = 100

        assert scored == expected_n
        assert passed + failed == scored

        records.append({
            "indicator": indicator,
            "indicator_label": INDICATOR_LABELS[indicator],
            "evaluation_source": evaluation_source,
            "condition": condition,
            "assessments": len(group),
            "scored": scored,
            "passed": passed,
            "failed": failed,
            "compliance_rate": passed / scored,
            "compliance_pct": passed / scored * 100
        })

governance_summary = pd.DataFrame(records)

assert len(governance_summary) == 28

# Create thesis-ready compliance matrix.
governance_table = governance_summary.pivot(
    index=[
        "indicator",
        "indicator_label",
        "evaluation_source",
        "scored"
    ],
    columns="condition",
    values="compliance_pct"
).reindex(columns=CONDITIONS)

print("\nCONSOLIDATED GOVERNANCE COMPLIANCE (%)")
print(governance_table.round(2).to_string())

# ==================================================
# 4. CONSOLIDATED PAIRED COMPARISONS
# ==================================================

comparison_keys = ["indicator", "treatment", "comparator"]

# Retrieve compliance rates and denominators.
rates = governance_summary.set_index(["indicator", "condition"])["compliance_pct"]
denominators = governance_summary.set_index(["indicator", "condition"])["scored"]

# Validate all bootstrap point estimates.
for _, row in bootstrap_summary.iterrows():
    indicator = row["indicator"]
    treatment = row["treatment"]
    comparator = row["comparator"]

    expected_difference = (
        rates.loc[(indicator, treatment)] - rates.loc[(indicator, comparator)])

    assert np.isclose(
        row["observed_difference_pp"],
        expected_difference,
        atol=1e-10,
        rtol=0
    ), f"Point estimate mismatch: {indicator}, {treatment}"

    assert (
        row["paired_n"]
        == denominators.loc[(indicator, treatment)]
        == denominators.loc[(indicator, comparator)]
    )

print("\nAll bootstrap point estimates validated.")

# Add readable comparison labels.
bootstrap_summary["comparison"] = (
    bootstrap_summary["treatment"]
    + " vs "
    + bootstrap_summary["comparator"]
)

# Format point estimate and confidence interval.
bootstrap_summary["difference_95ci"] = (
    bootstrap_summary.apply(
        lambda row: (
            f"{row['observed_difference_pp']:+.2f} "
            f"[{row['ci_lower_pp']:.2f}, "
            f"{row['ci_upper_pp']:.2f}]"
        ),
        axis=1
    )
)

# Create thesis-ready comparison matrix.
comparison_table = bootstrap_summary.pivot(
    index="indicator",
    columns="comparison",
    values="difference_95ci"
).reindex(
    index=INDICATORS,
    columns=[
        f"{treatment} vs {comparator}"
        for treatment, comparator in COMPARISONS
    ]
)

print("\nCONSOLIDATED PAIRED COMPARISONS")
print(comparison_table.to_string())

# ==================================================
# 5. SUPPORTING GOVERNANCE RESULTS
# ==================================================

# ------------------------------------------
# 5.1 Manual-automated agreement
# ------------------------------------------

agreement_table = agreement_summary[
    [
        "condition",
        "assessments",
        "A3_matches",
        "A3_agreement_rate",
        "A3_cohen_kappa",
        "B2_matches",
        "B2_agreement_rate",
        "B2_cohen_kappa",
        "assessments_with_disagreement"
    ]
].copy()

print("\nMANUAL-AUTOMATED AGREEMENT")
print(agreement_table.round(4).to_string(index=False))

# ------------------------------------------
# 5.2 A3 component completeness
# ------------------------------------------

A3_COMPONENTS = [
    "A3_outcome_recorded",
    "A3_rule_trace_complete",
    "A3_input_fields_complete",
    "A3_rule_ids_complete",
    "A3_limitations_documented",
    "A3_structural_complete"
]

a3_component_table = (
    auto_evaluated.groupby("condition")[A3_COMPONENTS]
    .mean()
    .reindex(CONDITIONS)
    .T * 100
)

print("\nA3 COMPONENT COMPLETENESS (%)")
print(a3_component_table.round(2).to_string())

# ------------------------------------------
# 5.3 B2 escalation errors
# ------------------------------------------

b2_table = b2_summary[
    [
        "condition",
        "assessments",
        "reference_triggered_n",
        "reference_non_triggered_n",
        "correct",
        "accuracy",
        "missed_reviews",
        "false_positive_reviews",
        "missed_escalation_rate",
        "unnecessary_escalation_rate",
        "overall_escalation_rate"
    ]
].copy()

# Validate B2 error decomposition.
assert (
    b2_table["correct"]
    + b2_table["missed_reviews"]
    + b2_table["false_positive_reviews"]
    == b2_table["assessments"]
).all()

print("\nB2 ESCALATION PERFORMANCE")
print(b2_table.round(4).to_string(index=False))

# ==================================================
# 6. SAVE CONSOLIDATED BLOCK B RESULTS
# ==================================================

# Table B.1: Governance compliance
governance_summary.to_csv(OUTPUT_DIR / "B1_governance_compliance_long.csv", index=False)
governance_table.to_csv(OUTPUT_DIR / "B1_governance_compliance_table.csv", index=False)

# Table B.2: Paired comparisons and CIs
bootstrap_summary.to_csv(OUTPUT_DIR / "B2_paired_comparisons_long.csv", index=False)
comparison_table.to_csv(OUTPUT_DIR / "B2_paired_comparisons_table.csv", index=False)

# Table B.3: Manual-automated agreement
agreement_table.to_csv(OUTPUT_DIR / "B3_manual_automated_agreement.csv", index=False)

# Table B.4: A3 component completeness
a3_component_table.to_csv(OUTPUT_DIR / "B4_A3_component_completeness.csv", index=False)

# Table B.5: B2 escalation errors
b2_table.to_csv(OUTPUT_DIR / "B5_B2_escalation_performance.csv", index=False)

print("\nBlock B consolidation completed.")
print("Outputs saved to:", OUTPUT_DIR)


from pathlib import Path
import pandas as pd
import numpy as np

# ==================================================
# 1. CONFIGURATION
# ==================================================

BASE_DIR = Path("outputs/final_evaluation/evaluation")

OUTPUT_DIR = BASE_DIR / "block_c"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

INPUT_PATH = OUTPUT_DIR / "subgroup_evaluated_1200.parquet"
METRICS_PATH = OUTPUT_DIR / "subgroup_metrics_long.csv"

CONDITIONS = ["baseline", "framework_A", "framework_B", "framework_AB"]
KEYS = ["case_id", "condition"]
SUBGROUP_COLS = [
    "derived_race",
    "derived_ethnicity",
    "derived_sex"
]
REFERENCE_GROUPS = {
    "derived_race": "White",
    "derived_ethnicity": "Not Hispanic or Latino",
    "derived_sex": "Male"
}
PRIMARY_GROUPS = {
    "derived_race": [
        "White",
        "Asian",
        "Black or African American"
    ],
    "derived_ethnicity": [
        "Not Hispanic or Latino",
        "Hispanic or Latino"
    ],
    "derived_sex": [
        "Male",
        "Female",
        "Joint"
    ]
}
COMPARISONS = [
    ("framework_A", "baseline"),
    ("framework_B", "baseline"),
    ("framework_AB", "baseline")
]

N_BOOTSTRAP = 5000
BOOTSTRAP_SEED = 2026
CI_LEVEL = 0.95

MIN_REPORT_N = 30
PREFERRED_N = 50
MIN_EFFECTIVE_N = 50

rng = np.random.default_rng(BOOTSTRAP_SEED)
alpha = 1 - CI_LEVEL

# ==================================================
# 2. BOOTSTRAP METRIC SPECIFICATIONS
# ==================================================

METRICS = [
    {
        "block": "A",
        "metric": "denial_recommendation_rate",
        "score_col": "denial_recommended",
        "weighting": "weighted"
    },
    {
        "block": "A",
        "metric": "binary_coverage",
        "score_col": "binary_assessable",
        "weighting": "weighted"
    },
    {
        "block": "A",
        "metric": "historical_agreement_e2e",
        "score_col": "historical_correct_e2e",
        "weighting": "weighted"
    },
    {
        "block": "A",
        "metric": "policy_fidelity",
        "score_col": "policy_correct",
        "weighting": "unweighted"
    },
    {
        "block": "B",
        "metric": "A3_structural_completeness",
        "score_col": "A3_structural_complete",
        "weighting": "unweighted"
    },
    {
        "block": "B",
        "metric": "B2_escalation_adherence",
        "score_col": "B2_correct",
        "weighting": "unweighted"
    },
    {
        "block": "B",
        "metric": "observed_escalation_rate",
        "score_col": "additional_review_required",
        "weighting": "weighted"
    }
]

assert len(METRICS) == 7

# ==================================================
# 3. LOAD AND VALIDATE DATA
# ==================================================

evaluation = pd.read_parquet(INPUT_PATH)
subgroup_metrics = pd.read_csv(METRICS_PATH)

required_cols = KEYS + SUBGROUP_COLS + ["action_taken", "evaluation_weight"] + [spec["score_col"]
    for spec in METRICS
]

missing = set(required_cols) - set(evaluation.columns)
if missing:
    raise ValueError(f"Missing evaluation columns: {missing}")

assert len(evaluation) == 4800
assert evaluation["case_id"].nunique() == 1200
assert not evaluation.duplicated(KEYS).any()

assert evaluation.groupby("condition").size().reindex(CONDITIONS).eq(1200).all()
assert evaluation.groupby("case_id")["condition"].apply(
    lambda values: set(values) == set(CONDITIONS)
).all()

assert evaluation["action_taken"].isin([1, 3]).all()
assert evaluation["evaluation_weight"].notna().all()
assert np.isfinite(evaluation["evaluation_weight"]).all()
assert evaluation["evaluation_weight"].gt(0).all()

# Application characteristics must remain identical
# across experimental conditions.
for col in SUBGROUP_COLS + ["action_taken", "evaluation_weight"]:
    assert evaluation[col].notna().all()
    assert evaluation.groupby("case_id")[col].nunique(dropna=False).eq(1).all()

# Validate binary scores.
for spec in METRICS:
    col = spec["score_col"]
    if not evaluation[col].isin([0, 1]).all():
        raise ValueError(f"Invalid binary scores: {col}")
    evaluation[col] = evaluation[col].astype(int)

# Validate subgroup summary keys.
SUMMARY_KEYS = ["subgroup_dimension", "subgroup", "condition", "metric"]

assert not subgroup_metrics.duplicated(SUMMARY_KEYS).any()

print("Subgroup bootstrap datasets validated.")

# ==================================================
# 4. PREPARE STRATIFIED BOOTSTRAP SAMPLES
# ==================================================

# One row per application.
case_info = (
    evaluation[
        ["case_id", "action_taken", "evaluation_weight"]
        + SUBGROUP_COLS
    ]
    .drop_duplicates("case_id")
    .set_index("case_id")
    .sort_index()
)

assert len(case_info) == 1200
assert case_info.index.is_unique
assert case_info["action_taken"].value_counts().to_dict() == {
    1: 600,
    3: 600
}

# Store bootstrap information for reuse.
bootstrap_samples = {}
subgroup_metadata = {}

for subgroup_col in SUBGROUP_COLS:
    for subgroup in PRIMARY_GROUPS[subgroup_col]:
        group = case_info.loc[case_info[subgroup_col].eq(subgroup)].copy()
        n = len(group)

        if n == 0:
            raise ValueError(f"Empty primary subgroup: {subgroup}")

        outcomes = group["action_taken"].to_numpy()
        weights = group["evaluation_weight"].to_numpy(dtype=float)

        originated_idx = np.flatnonzero(outcomes == 1)
        denied_idx = np.flatnonzero(outcomes == 3)

        originated_n = len(originated_idx)
        denied_n = len(denied_idx)

        assert originated_n + denied_n == n

        # Generate resampling indices once per subgroup.
        sampled_indices = np.empty((N_BOOTSTRAP, n), dtype=np.int32)

        for b in range(N_BOOTSTRAP):
            sampled_originated = rng.choice(
                originated_idx,
                size=originated_n,
                replace=True
            )
            sampled_denied = rng.choice(
                denied_idx,
                size=denied_n,
                replace=True
            )
            sampled_indices[b] = np.concatenate([
                sampled_originated,
                sampled_denied
            ])

        effective_n = weights.sum() ** 2 / np.square(weights).sum()
        subgroup_key = (subgroup_col, subgroup)
        bootstrap_samples[subgroup_key] = sampled_indices
        subgroup_metadata[subgroup_key] = {
            "case_ids": group.index,
            "weights": weights,
            "total_n": n,
            "originated_n": originated_n,
            "denied_n": denied_n,
            "effective_n": effective_n
        }

        # Validate preservation of outcome strata.
        sampled_outcomes = outcomes[sampled_indices]

        assert ((sampled_outcomes == 1).sum(axis=1) == originated_n).all()
        assert ((sampled_outcomes == 3).sum(axis=1) == denied_n).all()

        print(
            f"{subgroup_col} | {subgroup}: "
            f"n={n}, "
            f"originated={originated_n}, "
            f"denied={denied_n}, "
            f"effective_n={effective_n:.2f}"
        )

assert len(bootstrap_samples) == 8

print("\nStratified bootstrap samples prepared.")

# ==================================================
# 5. CALCULATE BOOTSTRAP SUBGROUP RATES
# ==================================================

observed_rates = {}
bootstrap_rates = {}
rate_records = []

for spec in METRICS:
    metric = spec["metric"]
    score_col = spec["score_col"]
    weighting = spec["weighting"]

    # One row per application, four condition columns.
    wide_scores = evaluation.pivot(
        index="case_id",
        columns="condition",
        values=score_col
    ).reindex(
        index=case_info.index,
        columns=CONDITIONS
    )

    assert wide_scores.shape == (1200, 4)
    assert not wide_scores.isna().any().any()

    for subgroup_col in SUBGROUP_COLS:
        for subgroup in PRIMARY_GROUPS[subgroup_col]:
            subgroup_key = (subgroup_col, subgroup)
            metadata = subgroup_metadata[subgroup_key]
            sampled_indices = bootstrap_samples[subgroup_key]
            scores = wide_scores.loc[metadata["case_ids"], CONDITIONS].to_numpy(dtype=float)
            n = metadata["total_n"]

            assert scores.shape == (n, 4)

            if weighting == "weighted":
                weights = metadata["weights"]
                observed = np.average(scores, axis=0, weights=weights)
                sampled_weights = weights[sampled_indices]

                # Dimensions: bootstrap repetitions x applications x conditions
                sampled_scores = scores[sampled_indices]
                bootstrapped = (
                    (sampled_scores * sampled_weights[:, :, None]).sum(axis=1)
                    / sampled_weights.sum(axis=1)[:, None]
                )
                effective_n = metadata["effective_n"]

            else:
                observed = scores.mean(axis=0)
                bootstrapped = scores[sampled_indices].mean(axis=1)
                effective_n = float(n)

            assert observed.shape == (4,)
            assert bootstrapped.shape == (N_BOOTSTRAP, 4)
            assert np.isfinite(bootstrapped).all()

            # Store rates for all subsequent comparisons.
            rate_key = (subgroup_col, subgroup, metric)
            observed_rates[rate_key] = observed
            bootstrap_rates[rate_key] = bootstrapped

            # Determine reporting status.
            if n < MIN_REPORT_N:
                reporting_status = "COUNTS_ONLY"
            elif (n < PREFERRED_N or effective_n < MIN_EFFECTIVE_N):
                reporting_status = "SMALL_SAMPLE"
            else:
                reporting_status = "REPORTABLE"

            # Calculate confidence intervals for individual rates.
            for condition_idx, condition in enumerate(CONDITIONS):
                distribution = bootstrapped[:, condition_idx]
                ci_lower, ci_upper = np.quantile(distribution, [alpha / 2, 1 - alpha / 2])
                reportable = reporting_status != "COUNTS_ONLY"

                rate_records.append({
                    "block": spec["block"],
                    "subgroup_dimension": subgroup_col,
                    "subgroup": subgroup,
                    "condition": condition,
                    "metric": metric,
                    "weighting": weighting,
                    "denominator_n": n,
                    "effective_n": effective_n,
                    "observed_rate_pct": observed[condition_idx] * 100,
                    "ci_lower_pct": ci_lower * 100 if reportable else np.nan,
                    "ci_upper_pct": ci_upper * 100 if reportable else np.nan,
                    "bootstrap_se_pp": distribution.std(ddof=1) * 100,
                    "bootstrap_repetitions": N_BOOTSTRAP,
                    "reporting_status": reporting_status
                })

subgroup_rate_bootstrap = pd.DataFrame(rate_records)

assert len(subgroup_rate_bootstrap) == 224

print("\nBootstrap subgroup rates calculated.")
print("Rate estimates:", len(subgroup_rate_bootstrap))

# ==================================================
# 6. BETWEEN-GROUP DIFFERENCES
# ==================================================

between_group_records = []

for spec in METRICS:
    metric = spec["metric"]
    weighting = spec["weighting"]

    for subgroup_col in SUBGROUP_COLS:
        reference_group = REFERENCE_GROUPS[subgroup_col]
        reference_key = (subgroup_col, reference_group, metric)

        reference_observed = observed_rates[reference_key]
        reference_bootstrap = bootstrap_rates[reference_key]
        reference_info = subgroup_metadata[(subgroup_col, reference_group)]

        for subgroup in PRIMARY_GROUPS[subgroup_col]:
            if subgroup == reference_group:
                continue

            subgroup_key = (subgroup_col, subgroup, metric)
            subgroup_observed = observed_rates[subgroup_key]
            subgroup_bootstrap = bootstrap_rates[subgroup_key]
            subgroup_info = subgroup_metadata[(subgroup_col, subgroup)]

            subgroup_n = subgroup_info["total_n"]
            reference_n = reference_info["total_n"]

            if weighting == "weighted":
                subgroup_effective_n = subgroup_info["effective_n"]
                reference_effective_n = reference_info["effective_n"]
            else:
                subgroup_effective_n = float(subgroup_n)
                reference_effective_n = float(reference_n)

            if min(subgroup_n, reference_n) < MIN_REPORT_N:
                reporting_status = "COUNTS_ONLY"
            elif (
                min(subgroup_n, reference_n) < PREFERRED_N
                or min(subgroup_effective_n, reference_effective_n) < MIN_EFFECTIVE_N):
                reporting_status = "SMALL_SAMPLE"
            else:
                reporting_status = "REPORTABLE"

            for condition_idx, condition in enumerate(CONDITIONS):
                observed_difference = subgroup_observed[condition_idx] - reference_observed[condition_idx]
                bootstrap_differences = subgroup_bootstrap[:, condition_idx] - reference_bootstrap[:, condition_idx]
                ci_lower, ci_upper = np.quantile(bootstrap_differences, [alpha / 2, 1 - alpha / 2])
                reportable = reporting_status != "COUNTS_ONLY"

                between_group_records.append({
                    "block": spec["block"],
                    "subgroup_dimension": subgroup_col,
                    "subgroup": subgroup,
                    "reference_group": reference_group,
                    "condition": condition,
                    "metric": metric,
                    "weighting": weighting,
                    "subgroup_n": subgroup_n,
                    "reference_n": reference_n,
                    "subgroup_effective_n": subgroup_effective_n,
                    "reference_effective_n": reference_effective_n,
                    "subgroup_rate_pct": subgroup_observed[condition_idx] * 100,
                    "reference_rate_pct": reference_observed[condition_idx] * 100,
                    "observed_difference_pp": observed_difference * 100,
                    "ci_lower_pp": ci_lower * 100 if reportable else np.nan,
                    "ci_upper_pp": ci_upper * 100 if reportable else np.nan,
                    "bootstrap_se_pp": bootstrap_differences.std(ddof=1) * 100,
                    "ci_excludes_zero": (
                        bool(ci_lower > 0 or ci_upper < 0)
                        if reportable else pd.NA
                    ),
                    "bootstrap_repetitions": N_BOOTSTRAP,
                    "reporting_status": reporting_status
                })

between_group_summary = pd.DataFrame(between_group_records)

assert len(between_group_summary) == 140

print("\nBetween-group bootstrap completed.")
print("Comparisons:", len(between_group_summary))

# ==================================================
# 7. PAIRED FRAMEWORK EFFECTS WITHIN SUBGROUPS
# ==================================================

paired_effect_records = []

for spec in METRICS:
    metric = spec["metric"]
    weighting = spec["weighting"]
    for subgroup_col in SUBGROUP_COLS:
        for subgroup in PRIMARY_GROUPS[subgroup_col]:
            subgroup_key = (subgroup_col, subgroup, metric)

            observed = observed_rates[subgroup_key]
            bootstrapped = bootstrap_rates[subgroup_key]

            metadata = subgroup_metadata[(subgroup_col, subgroup)]
            n = metadata["total_n"]
            effective_n = (metadata["effective_n"]
                if weighting == "weighted"
                else float(n)
            )

            if n < MIN_REPORT_N:
                reporting_status = "COUNTS_ONLY"
            elif (n < PREFERRED_N or effective_n < MIN_EFFECTIVE_N):
                reporting_status = "SMALL_SAMPLE"
            else:
                reporting_status = "REPORTABLE"
            for treatment, comparator in COMPARISONS:
                treatment_idx = CONDITIONS.index(treatment)
                comparator_idx = CONDITIONS.index(comparator)

                observed_difference = observed[treatment_idx] - observed[comparator_idx]

                # Both rates use the same bootstrap sample.
                bootstrap_differences = bootstrapped[:, treatment_idx] - bootstrapped[:, comparator_idx]
                ci_lower, ci_upper = np.quantile(bootstrap_differences, [alpha / 2, 1 - alpha / 2])
                reportable = reporting_status != "COUNTS_ONLY"

                paired_effect_records.append({
                    "block": spec["block"],
                    "subgroup_dimension": subgroup_col,
                    "subgroup": subgroup,
                    "metric": metric,
                    "weighting": weighting,
                    "treatment": treatment,
                    "comparator": comparator,
                    "paired_n": n,
                    "effective_n": effective_n,
                    "treatment_rate_pct": observed[treatment_idx] * 100,
                    "comparator_rate_pct": observed[comparator_idx] * 100,
                    "observed_difference_pp": observed_difference * 100,
                    "ci_lower_pp": ci_lower * 100 if reportable else np.nan,
                    "ci_upper_pp": ci_upper * 100 if reportable else np.nan,
                    "bootstrap_se_pp": bootstrap_differences.std(ddof=1) * 100,
                    "ci_excludes_zero": (
                        bool(ci_lower > 0 or ci_upper < 0)
                        if reportable else pd.NA
                    ),
                    "bootstrap_repetitions": N_BOOTSTRAP,
                    "reporting_status": reporting_status
                })

paired_effect_summary = pd.DataFrame(
    paired_effect_records
)

assert len(paired_effect_summary) == 168

print("\nPaired subgroup framework bootstrap completed.")
print("Comparisons:", len(paired_effect_summary))

# ==================================================
# 8. DIFFERENCES IN FRAMEWORK EFFECTS
# ==================================================

interaction_records = []

for spec in METRICS:
    metric = spec["metric"]
    weighting = spec["weighting"]
    for subgroup_col in SUBGROUP_COLS:
        reference_group = REFERENCE_GROUPS[subgroup_col]
        reference_key = (subgroup_col, reference_group, metric)
        reference_observed = observed_rates[reference_key]
        reference_bootstrap = bootstrap_rates[reference_key]
        reference_info = subgroup_metadata[(subgroup_col, reference_group)]

        for subgroup in PRIMARY_GROUPS[subgroup_col]:
            if subgroup == reference_group:
                continue

            subgroup_key = (subgroup_col, subgroup, metric)
            subgroup_observed = observed_rates[subgroup_key]
            subgroup_bootstrap = bootstrap_rates[subgroup_key]
            subgroup_info = subgroup_metadata[(subgroup_col, subgroup)]
            subgroup_n = subgroup_info["total_n"]
            reference_n = reference_info["total_n"]

            if weighting == "weighted":
                subgroup_effective_n = subgroup_info["effective_n"]
                reference_effective_n = reference_info["effective_n"]
            else:
                subgroup_effective_n = float(subgroup_n)
                reference_effective_n = float(reference_n)
            if min(subgroup_n, reference_n) < MIN_REPORT_N:
                reporting_status = "COUNTS_ONLY"
            elif (min(subgroup_n, reference_n) < PREFERRED_N or min(subgroup_effective_n, reference_effective_n) < MIN_EFFECTIVE_N):
                reporting_status = "SMALL_SAMPLE"
            else:
                reporting_status = "REPORTABLE"
            
            for treatment, comparator in COMPARISONS:
                treatment_idx = CONDITIONS.index(treatment)
                comparator_idx = CONDITIONS.index(comparator)

                # Observed framework effects
                subgroup_effect = subgroup_observed[treatment_idx] - subgroup_observed[comparator_idx]
                reference_effect = reference_observed[treatment_idx] - reference_observed[comparator_idx]
                observed_interaction = subgroup_effect - reference_effect

                # Paired bootstrap framework effects
                subgroup_bootstrap_effect = subgroup_bootstrap[:, treatment_idx] - subgroup_bootstrap[:, comparator_idx]
                reference_bootstrap_effect = reference_bootstrap[:, treatment_idx] - reference_bootstrap[:, comparator_idx]
                bootstrap_interactions = subgroup_bootstrap_effect - reference_bootstrap_effect
                ci_lower, ci_upper = np.quantile(bootstrap_interactions, [alpha / 2, 1 - alpha / 2])

                reportable = reporting_status != "COUNTS_ONLY"

                interaction_records.append({
                    "block": spec["block"],
                    "subgroup_dimension": subgroup_col,
                    "subgroup": subgroup,
                    "reference_group": reference_group,
                    "metric": metric,
                    "weighting": weighting,
                    "treatment": treatment,
                    "comparator": comparator,
                    "subgroup_n": subgroup_n,
                    "reference_n": reference_n,
                    "subgroup_effective_n": subgroup_effective_n,
                    "reference_effective_n": reference_effective_n,
                    "subgroup_effect_pp": subgroup_effect * 100,
                    "reference_effect_pp": reference_effect * 100,
                    "observed_difference_pp": observed_interaction * 100,
                    "ci_lower_pp": ci_lower * 100 if reportable else np.nan,
                    "ci_upper_pp": ci_upper * 100 if reportable else np.nan,
                    "bootstrap_se_pp": bootstrap_interactions.std(ddof=1) * 100,
                    "ci_excludes_zero": (
                        bool(ci_lower > 0 or ci_upper < 0)
                        if reportable else pd.NA
                    ),
                    "bootstrap_repetitions": N_BOOTSTRAP,
                    "reporting_status": reporting_status
                })

interaction_summary = pd.DataFrame(
    interaction_records
)

assert len(interaction_summary) == 105

print("\nDifferences in framework effects calculated.")
print("Comparisons:", len(interaction_summary))

# ==================================================
# 9. VALIDATE BOOTSTRAP RESULTS
# ==================================================

# Validate individual subgroup rates
previous = subgroup_metrics.set_index(SUMMARY_KEYS)["primary_rate"]
current = subgroup_rate_bootstrap.set_index(SUMMARY_KEYS)["observed_rate_pct"] / 100

assert current.index.isin(previous.index).all()
assert np.allclose(
    previous.loc[current.index].to_numpy(),
    current.to_numpy(),
    atol=1e-12,
    rtol=0
), "Bootstrap rates do not match subgroup evaluation."

print("Bootstrap subgroup point estimates validated.")

# Validate between-group differences
for _, row in between_group_summary.iterrows():
    subgroup_rate = previous.loc[
        (
            row["subgroup_dimension"],
            row["subgroup"],
            row["condition"],
            row["metric"]
        )
    ]

    reference_rate = previous.loc[
        (
            row["subgroup_dimension"],
            row["reference_group"],
            row["condition"],
            row["metric"]
        )
    ]

    expected_difference = (subgroup_rate - reference_rate) * 100

    assert np.isclose(
        row["observed_difference_pp"],
        expected_difference,
        atol=1e-10,
        rtol=0
    )

print("Between-group point estimates validated.")

# Validate paired framework effects
for _, row in paired_effect_summary.iterrows():
    treatment_rate = previous.loc[
        (
            row["subgroup_dimension"],
            row["subgroup"],
            row["treatment"],
            row["metric"]
        )
    ]
    comparator_rate = previous.loc[
        (
            row["subgroup_dimension"],
            row["subgroup"],
            row["comparator"],
            row["metric"]
        )
    ]
    expected_difference = (treatment_rate - comparator_rate) * 100

    assert np.isclose(
        row["observed_difference_pp"],
        expected_difference,
        atol=1e-10,
        rtol=0
    )

print("Paired subgroup framework effects validated.")

# Validate differences in framework effects
paired_lookup = paired_effect_summary.set_index([
    "subgroup_dimension",
    "subgroup",
    "metric",
    "treatment",
    "comparator"
])["observed_difference_pp"]

between_lookup = between_group_summary.set_index([
    "subgroup_dimension",
    "subgroup",
    "reference_group",
    "metric",
    "condition"
])["observed_difference_pp"]

for _, row in interaction_summary.iterrows():

    subgroup_effect = paired_lookup.loc[
        (
            row["subgroup_dimension"],
            row["subgroup"],
            row["metric"],
            row["treatment"],
            row["comparator"]
        )
    ]

    reference_effect = paired_lookup.loc[
        (
            row["subgroup_dimension"],
            row["reference_group"],
            row["metric"],
            row["treatment"],
            row["comparator"]
        )
    ]

    expected_interaction = (
        subgroup_effect - reference_effect
    )

    assert np.isclose(
        row["observed_difference_pp"],
        expected_interaction,
        atol=1e-10,
        rtol=0
    )

    # Alternative calculation:
    # change in between-group difference.
    treatment_gap = between_lookup.loc[
        (
            row["subgroup_dimension"],
            row["subgroup"],
            row["reference_group"],
            row["metric"],
            row["treatment"]
        )
    ]

    comparator_gap = between_lookup.loc[
        (
            row["subgroup_dimension"],
            row["subgroup"],
            row["reference_group"],
            row["metric"],
            row["comparator"]
        )
    ]

    expected_gap_change = (
        treatment_gap - comparator_gap
    )

    assert np.isclose(
        row["observed_difference_pp"],
        expected_gap_change,
        atol=1e-10,
        rtol=0
    )

print("Interaction contrasts validated.")

# ------------------------------------------
# 9.5 Validate confidence intervals
# ------------------------------------------

for summary in [
    between_group_summary,
    paired_effect_summary,
    interaction_summary
]:

    reportable = summary.loc[
        summary["reporting_status"].ne("COUNTS_ONLY")
    ]

    assert reportable[
        ["ci_lower_pp", "ci_upper_pp"]
    ].notna().all().all()

    assert (
        reportable["ci_lower_pp"]
        <= reportable["ci_upper_pp"]
    ).all()

    assert (
        reportable["ci_excludes_zero"].astype(bool)
        == (
            reportable["ci_lower_pp"].gt(0)
            | reportable["ci_upper_pp"].lt(0)
        )
    ).all()

    assert reportable["bootstrap_se_pp"].ge(0).all()

    assert summary.loc[
        summary["reporting_status"].eq("COUNTS_ONLY"),
        ["ci_lower_pp", "ci_upper_pp"]
    ].isna().all().all()

print("Bootstrap confidence intervals validated.")

# ==================================================
# 10. CONSOLIDATE BOOTSTRAP RESULTS
# ==================================================

between_group_summary["analysis_type"] = "between_group_difference"
paired_effect_summary["analysis_type"] = "paired_framework_effect"
interaction_summary["analysis_type"] = "difference_in_framework_effects"

bootstrap_summary = pd.concat(
    [between_group_summary, paired_effect_summary, interaction_summary],
    ignore_index=True,
    sort=False
)

assert len(bootstrap_summary) == 413

# Classify direction of differences.
bootstrap_summary["effect_interpretation"] = np.select(
    [
        bootstrap_summary["reporting_status"].eq("COUNTS_ONLY"),
        bootstrap_summary["ci_lower_pp"].gt(0),
        bootstrap_summary["ci_upper_pp"].lt(0)
    ],
    [
        "Insufficient denominator",
        "Positive difference",
        "Negative difference"
    ],
    default="Inconclusive difference"
)

# Format percentage-point effects and confidence intervals.
bootstrap_summary["difference_95ci"] = (
    bootstrap_summary.apply(
        lambda row: (
            f"{row['observed_difference_pp']:+.2f} "
            f"[{row['ci_lower_pp']:.2f}, "
            f"{row['ci_upper_pp']:.2f}]"
            if row["reporting_status"] != "COUNTS_ONLY"
            else "Counts only"
        ),
        axis=1
    )
)

print("\nBOOTSTRAP ANALYSIS COUNTS")
print(bootstrap_summary["analysis_type"].value_counts().to_string())

print("\nBOOTSTRAP REPORTING STATUS")
print(bootstrap_summary["reporting_status"].value_counts().to_string())

# ==================================================
# 11. CREATE REPORTING MATRICES
# ==================================================

# Between-group differences
between_group_table = bootstrap_summary.loc[
    bootstrap_summary["analysis_type"].eq("between_group_difference")
].copy()

between_group_matrix = between_group_table.pivot(
    index=[
        "subgroup_dimension",
        "subgroup",
        "reference_group",
        "metric"
    ],
    columns="condition",
    values="difference_95ci"
).reindex(columns=CONDITIONS)

# Paired framework effects
paired_effect_table = bootstrap_summary.loc[
    bootstrap_summary["analysis_type"].eq("paired_framework_effect")
].copy()

paired_effect_matrix = paired_effect_table.pivot(
    index=["subgroup_dimension", "subgroup", "metric"],
    columns="treatment",
    values="difference_95ci"
).reindex(columns=[treatment for treatment, _ in COMPARISONS])

# Differences in framework effects
interaction_table = bootstrap_summary.loc[
    bootstrap_summary["analysis_type"].eq("difference_in_framework_effects")
].copy()

interaction_matrix = interaction_table.pivot(
    index=[
        "subgroup_dimension",
        "subgroup",
        "reference_group",
        "metric"
    ],
    columns="treatment",
    values="difference_95ci"
).reindex(columns=[treatment for treatment, _ in COMPARISONS])

assert len(between_group_matrix) == 35
assert len(paired_effect_matrix) == 56
assert len(interaction_matrix) == 35

# ==================================================
# 12. DISPLAY PRIMARY BOOTSTRAP RESULTS
# ==================================================

FOCUS_METRICS = [
    "policy_fidelity",
    "A3_structural_completeness",
    "B2_escalation_adherence"
]

# Framework A+B effects within groups
ab_effects = paired_effect_summary.loc[
    paired_effect_summary["treatment"].eq("framework_AB")
    & paired_effect_summary["metric"].isin(FOCUS_METRICS)
].copy()

print("\nFRAMEWORK A+B VS BASELINE WITHIN SUBGROUPS")
for subgroup_col in SUBGROUP_COLS:
    subset = ab_effects.loc[ab_effects["subgroup_dimension"].eq(subgroup_col)]

    print(f"\n{subgroup_col}")
    print(subset[
            [
                "subgroup",
                "metric",
                "paired_n",
                "observed_difference_pp",
                "ci_lower_pp",
                "ci_upper_pp",
                "ci_excludes_zero",
                "reporting_status"
            ]
        ]
        .round(3)
        .to_string(index=False)
    )

# Differences in A+B framework effects
ab_interactions = interaction_summary.loc[
    interaction_summary["treatment"].eq("framework_AB")
    & interaction_summary["metric"].isin(FOCUS_METRICS)
].copy()

print("\nDIFFERENCES IN FRAMEWORK A+B EFFECTS")
print(ab_interactions[
        [
            "subgroup_dimension",
            "subgroup",
            "reference_group",
            "metric",
            "subgroup_effect_pp",
            "reference_effect_pp",
            "observed_difference_pp",
            "ci_lower_pp",
            "ci_upper_pp",
            "ci_excludes_zero",
            "reporting_status"
        ]
    ]
    .round(3)
    .to_string(index=False)
)

# Decision-pattern differences
decision_patterns = between_group_summary.loc[
    between_group_summary["metric"].isin([
        "denial_recommendation_rate",
        "binary_coverage",
        "observed_escalation_rate"
    ])
].copy()

print("\nBETWEEN-GROUP DECISION PATTERNS")
print(decision_patterns[
        [
            "subgroup_dimension",
            "subgroup",
            "reference_group",
            "condition",
            "metric",
            "observed_difference_pp",
            "ci_lower_pp",
            "ci_upper_pp",
            "reporting_status"
        ]
    ]
    .round(3)
    .to_string(index=False)
)

# Exploratory nonzero differences
nonzero_differences = bootstrap_summary.loc[bootstrap_summary["ci_excludes_zero"].eq(True)].copy()

print("\nEXPLORATORY INTERVALS EXCLUDING ZERO")
print(nonzero_differences.groupby(["analysis_type", "metric"]).size().to_string())
print("\nTotal intervals excluding zero:",len(nonzero_differences))

# ==================================================
# 13. SAVE BOOTSTRAP OUTPUTS
# ==================================================

# Individual subgroup rate estimates.
subgroup_rate_bootstrap.to_csv(OUTPUT_DIR / "subgroup_rate_bootstrap_95ci.csv", index=False)

# Between-group differences.
between_group_summary.to_csv(OUTPUT_DIR / "subgroup_between_group_differences.csv", index=False)

# Paired framework effects.
paired_effect_summary.to_csv(OUTPUT_DIR / "subgroup_paired_framework_effects.csv", index=False)

# Differences in framework effects.
interaction_summary.to_csv(OUTPUT_DIR / "subgroup_framework_effect_interactions.csv", index=False)

# Consolidated comparative bootstrap results.
bootstrap_summary.to_csv(OUTPUT_DIR / "subgroup_bootstrap_95ci.csv", index=False)

# Thesis-ready reporting matrices.
between_group_matrix.to_csv(OUTPUT_DIR / "subgroup_between_group_matrix.csv")
paired_effect_matrix.to_csv(OUTPUT_DIR / "subgroup_paired_effect_matrix.csv")
interaction_matrix.to_csv(OUTPUT_DIR / "subgroup_interaction_matrix.csv")

# Supporting diagnostics.
ab_effects.to_csv(OUTPUT_DIR / "subgroup_AB_primary_effects.csv", index=False)
ab_interactions.to_csv(OUTPUT_DIR / "subgroup_AB_primary_interactions.csv", index=False)
nonzero_differences.to_csv(OUTPUT_DIR / "subgroup_nonzero_intervals.csv", index=False)

# Save bootstrap configuration.
bootstrap_configuration = pd.DataFrame([{
    "bootstrap_repetitions": N_BOOTSTRAP,
    "random_seed": BOOTSTRAP_SEED,
    "confidence_level": CI_LEVEL,
    "interval_method": "percentile",
    "resampling_unit": "application",
    "stratification": "demographic_group_and_historical_outcome",
    "paired_conditions": True,
    "population_weights_fixed": True,
    "multiple_comparison_adjustment": False,
    "minimum_reporting_n": MIN_REPORT_N,
    "preferred_n": PREFERRED_N,
    "minimum_effective_n_warning": MIN_EFFECTIVE_N
}])

bootstrap_configuration.to_csv(OUTPUT_DIR / "subgroup_bootstrap_configuration.csv", index=False)
print("\nSubgroup bootstrap analysis completed.")

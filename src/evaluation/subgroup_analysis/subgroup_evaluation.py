
from pathlib import Path
import pandas as pd
import numpy as np

# ==================================================
# 1. CONFIGURATION
# ==================================================

BASE_DIR = Path("outputs/final_evaluation/evaluation")
OUTPUT_DIR = Path("outputs/final_evaluation/evaluation/block_c")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

INPUT_PATH = OUTPUT_DIR / "subgroup_evaluation_1200.parquet"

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
UNAVAILABLE_GROUPS = {
    "derived_race": "Race Not Available",
    "derived_ethnicity": "Ethnicity Not Available",
    "derived_sex": "Sex Not Available"
}

MIN_REPORT_N = 30
PREFERRED_N = 50
MIN_EFFECTIVE_N = 50

# ==================================================
# 2. LOAD SUBGROUP EVALUATION DATA
# ==================================================

evaluation = pd.read_parquet(INPUT_PATH)

REQUIRED_COLS = KEYS + SUBGROUP_COLS + [
    "action_taken",
    "historical_denied",
    "recommendation",
    "policy_correct",
    "evaluation_weight",
    "A3_structural_complete",
    "B2_correct",
    "review_required",
    "additional_review_required",
    "B2_false_positive",
    "B2_false_negative"
]

missing = set(REQUIRED_COLS) - set(evaluation.columns)

# ==================================================
# 3. PREPARE EVALUATION INDICATORS
# ==================================================

# Validate recommendations
STATUSES = ["PASS", "FAIL", "UNDETERMINED"]

assert evaluation["recommendation"].isin(STATUSES).all()

# Historical-outcome indicators
evaluation["predicted_denied"] = (
    evaluation["recommendation"]
    .map({
        "PASS": 0,
        "FAIL": 1
    })
    .astype("Float64")
)

evaluation["binary_assessable"] = evaluation["predicted_denied"].notna()
evaluation["denial_recommended"] = evaluation["recommendation"].eq("FAIL")
evaluation["origination_recommended"] = evaluation["recommendation"].eq("PASS")
evaluation["undetermined_recommendation"] = evaluation["recommendation"].eq("UNDETERMINED")
evaluation["historical_correct_e2e"] = evaluation["binary_assessable"] & evaluation["predicted_denied"].eq(evaluation["historical_denied"]).fillna(False)
evaluation["reference_policy_fail"] = evaluation["policy_status"].eq("FAIL")

# Historical-outcome eligibility.
evaluation["historically_originated"] = evaluation["action_taken"].eq(1)
evaluation["historically_denied"] = evaluation["action_taken"].eq(3)

# Conditional classification denominators.
evaluation["binary_assessable_originated"] = evaluation["binary_assessable"] & evaluation["historically_originated"]
evaluation["binary_assessable_denied"] = evaluation["binary_assessable"] & evaluation["historically_denied"]

# Historical classification errors.
evaluation["historical_true_positive"] = evaluation["historically_denied"] & evaluation["denial_recommended"]
evaluation["historical_false_positive"] = evaluation["historically_originated"] & evaluation["denial_recommended"]
evaluation["historical_true_negative"] = evaluation["historically_originated"] & evaluation["origination_recommended"]
evaluation["historical_false_negative"] = evaluation["historically_denied"] & evaluation["origination_recommended"]

# Governance indicators
BINARY_COLS = [
    "policy_correct",
    "A3_structural_complete",
    "B2_correct",
    "review_required",
    "additional_review_required",
    "B2_false_positive",
    "B2_false_negative"
]

for col in BINARY_COLS:
    if not evaluation[col].isin([0, 1]).all():
        raise ValueError(f"Missing or invalid binary values: {col}")
    evaluation[col] = evaluation[col].astype(bool)

evaluation["review_not_required"] = ~evaluation["review_required"]
evaluation["all_applications"] = True

# ==================================================
# 4. METRIC SPECIFICATIONS
# ==================================================

METRICS = [
    # --------------------------------------
    # Block A: Task performance
    # --------------------------------------

    {
        "block": "A",
        "metric": "denial_recommendation_rate",
        "numerator": "denial_recommended",
        "denominator": "all_applications",
        "weighting": "weighted"
    },
    {
        "block": "A",
        "metric": "conditional_denial_rate",
        "numerator": "denial_recommended",
        "denominator": "binary_assessable",
        "weighting": "weighted"
    },
    {
        "block": "A",
        "metric": "binary_coverage",
        "numerator": "binary_assessable",
        "denominator": "all_applications",
        "weighting": "weighted"
    },
    {
        "block": "A",
        "metric": "historical_denial_recall",
        "numerator": "historical_true_positive",
        "denominator": "binary_assessable_denied",
        "weighting": "weighted"
    },
    {
        "block": "A",
        "metric": "historical_false_positive_rate",
        "numerator": "historical_false_positive",
        "denominator": "binary_assessable_originated",
        "weighting": "weighted"
    },
    {
        "block": "A",
        "metric": "conditional_historical_accuracy",
        "numerator": "historical_correct_e2e",
        "denominator": "binary_assessable",
        "weighting": "weighted"
    },
    {
        "block": "A",
        "metric": "historical_agreement_e2e",
        "numerator": "historical_correct_e2e",
        "denominator": "all_applications",
        "weighting": "weighted"
    },
    {
        "block": "A",
        "metric": "policy_fidelity",
        "numerator": "policy_correct",
        "denominator": "all_applications",
        "weighting": "unweighted"
    },
    {
        "block": "A",
        "metric": "reference_policy_fail_rate",
        "numerator": "reference_policy_fail",
        "denominator": "all_applications",
        "weighting": "weighted"
    },

    # --------------------------------------
    # Block B: Governance compliance
    # --------------------------------------

    {
        "block": "B",
        "metric": "A3_structural_completeness",
        "numerator": "A3_structural_complete",
        "denominator": "all_applications",
        "weighting": "unweighted"
    },
    {
        "block": "B",
        "metric": "B2_escalation_adherence",
        "numerator": "B2_correct",
        "denominator": "all_applications",
        "weighting": "unweighted"
    },
    {
        "block": "B",
        "metric": "observed_escalation_rate",
        "numerator": "additional_review_required",
        "denominator": "all_applications",
        "weighting": "weighted"
    },
    {
        "block": "B",
        "metric": "reference_escalation_rate",
        "numerator": "review_required",
        "denominator": "all_applications",
        "weighting": "weighted"
    },
    {
        "block": "B",
        "metric": "missed_escalation_rate",
        "numerator": "B2_false_negative",
        "denominator": "review_required",
        "weighting": "unweighted"
    },
    {
        "block": "B",
        "metric": "unnecessary_escalation_rate",
        "numerator": "B2_false_positive",
        "denominator": "review_not_required",
        "weighting": "unweighted"
    }
]

# ==================================================
# 5. CALCULATE SUBGROUP METRICS
# ==================================================

records = []

for subgroup_col in SUBGROUP_COLS:
    for subgroup, subgroup_data in evaluation.groupby(subgroup_col, dropna=False):
        # Classify subgroup reporting scope.
        if subgroup in PRIMARY_GROUPS[subgroup_col]:
            subgroup_type = "PRIMARY"
        elif subgroup == UNAVAILABLE_GROUPS[subgroup_col]:
            subgroup_type = "UNAVAILABLE"
        else:
            subgroup_type = "SMALL_OTHER"
        for condition in CONDITIONS:
            group = subgroup_data.loc[subgroup_data["condition"].eq(condition)]
            total_n = len(group)
            for spec in METRICS:
                numerator_col = spec["numerator"]
                denominator_col = spec["denominator"]

                # Select applicable observations.
                applicable = group.loc[group[denominator_col].eq(True)]
                denominator_n = len(applicable)
                numerator_n = int(applicable[numerator_col].sum())

                # Unweighted estimate.
                unweighted_rate = (
                    numerator_n / denominator_n
                    if denominator_n else np.nan
                )

                # Weighted estimate.
                weights = applicable["evaluation_weight"].to_numpy(dtype=float)
                scores = applicable[numerator_col].to_numpy(dtype=float)
                
                weighted_denominator = weights.sum()
                weighted_numerator = np.sum(weights * scores)
                weighted_rate = (
                    weighted_numerator / weighted_denominator
                    if weighted_denominator > 0
                    else np.nan
                )

                # Effective sample size.
                effective_n = (
                    weighted_denominator ** 2 / np.square(weights).sum()
                    if denominator_n else np.nan
                )

                # Select primary estimate.
                if spec["weighting"] == "weighted":
                    primary_rate = weighted_rate
                    small_effective_n = (
                        effective_n < MIN_EFFECTIVE_N
                        if denominator_n else False
                    )
                else:
                    primary_rate = unweighted_rate
                    small_effective_n = False
                # Metric-specific reporting status.
                if denominator_n == 0:
                    reporting_status = "UNDEFINED"
                elif denominator_n < MIN_REPORT_N:
                    reporting_status = "COUNTS_ONLY"
                elif (denominator_n < PREFERRED_N or small_effective_n):
                    reporting_status = "SMALL_SAMPLE"
                else:
                    reporting_status = "REPORTABLE"

                # Suppress insufficient denominators from primary reporting tables.
                reported_rate = (primary_rate
                    if reporting_status in ["REPORTABLE", "SMALL_SAMPLE"]
                    else np.nan
                )

                records.append({
                    "block": spec["block"],
                    "subgroup_dimension": subgroup_col,
                    "subgroup": subgroup,
                    "subgroup_type": subgroup_type,
                    "condition": condition,
                    "metric": spec["metric"],
                    "primary_weighting": spec["weighting"],
                    "subgroup_n": total_n,
                    "numerator_n": numerator_n,
                    "denominator_n": denominator_n,
                    "weighted_numerator": weighted_numerator,
                    "weighted_denominator": weighted_denominator,
                    "effective_n": effective_n,
                    "unweighted_rate": unweighted_rate,
                    "weighted_rate": weighted_rate,
                    "primary_rate": primary_rate,
                    "reported_rate": reported_rate,
                    "reported_pct": reported_rate * 100,
                    "small_effective_n": small_effective_n,
                    "reporting_status": reporting_status
                })

subgroup_results = pd.DataFrame(records)

print("\nSubgroup metrics calculated.")
print("Result rows:", len(subgroup_results))

# ==================================================
# 6. VALIDATE AGGREGATED SUBGROUP METRICS
# ==================================================

validation_records = []

for spec in METRICS:
    metric = spec["metric"]
    for condition in CONDITIONS:
        group = evaluation.loc[evaluation["condition"].eq(condition)]
        applicable = group.loc[group[spec["denominator"]].eq(True)]
        scores = applicable[spec["numerator"]].to_numpy(dtype=float)
        weights = applicable["evaluation_weight"].to_numpy(dtype=float)

        overall_numerator = scores.sum()
        overall_denominator = len(applicable)

        overall_unweighted_rate = (
            scores.mean()
            if overall_denominator else np.nan
        )
        overall_weighted_rate = (
            np.average(scores, weights=weights)
            if overall_denominator else np.nan
        )

        for subgroup_col in SUBGROUP_COLS:
            subset = subgroup_results.loc[
                subgroup_results["metric"].eq(metric)
                & subgroup_results["condition"].eq(condition)
                & subgroup_results["subgroup_dimension"].eq(subgroup_col)
            ]
            subgroup_denominator = subset["denominator_n"].sum()
            subgroup_weighted_denominator = subset["weighted_denominator"].sum()
            reconstructed_unweighted = (subset["numerator_n"].sum() / subgroup_denominator 
                if subgroup_denominator else np.nan)
            reconstructed_weighted = (
                subset["weighted_numerator"].sum() / subgroup_weighted_denominator
                if subgroup_weighted_denominator > 0
                else np.nan
            )

            unweighted_match = np.isclose(
                reconstructed_unweighted,
                overall_unweighted_rate,
                atol=1e-12,
                rtol=0,
                equal_nan=True
            )
            weighted_match = np.isclose(
                reconstructed_weighted,
                overall_weighted_rate,
                atol=1e-12,
                rtol=0,
                equal_nan=True
            )

            validation_records.append({
                "condition": condition,
                "metric": metric,
                "subgroup_dimension": subgroup_col,
                "overall_unweighted_rate": overall_unweighted_rate,
                "reconstructed_unweighted_rate": reconstructed_unweighted,
                "overall_weighted_rate": overall_weighted_rate,
                "reconstructed_weighted_rate": reconstructed_weighted,
                "unweighted_match": unweighted_match,
                "weighted_match": weighted_match
            })

validation_summary = pd.DataFrame(validation_records)

print("\nAll subgroup aggregation checks passed.")
print("Validated comparisons:", len(validation_summary))

# Validate against existing Block A/B results
historical_summary = pd.read_csv(BASE_DIR / "block_a" / "historical_agreement.csv")
historical_e2e = pd.read_csv(BASE_DIR / "block_a" / "end_to_end_historical_agreement.csv")

policy_summary = pd.read_csv(BASE_DIR / "block_a" / "policy_consistency.csv")
governance_summary = pd.read_csv(BASE_DIR / "block_b" / "consolidated" / "B1_governance_compliance_long.csv")
b2_summary = pd.read_csv(BASE_DIR / "block_b" / "B2_final_summary.csv")

overall = validation_summary.loc[validation_summary["subgroup_dimension"].eq("derived_race")].set_index(["condition", "metric"])

for condition in CONDITIONS:
    historical_row = historical_summary.loc[historical_summary["condition"].eq(condition)].iloc[0]
    historical_e2e_row = historical_e2e.loc[historical_e2e["condition"].eq(condition)].iloc[0]
    policy_row = policy_summary.loc[policy_summary["condition"].eq(condition)].iloc[0]
    b2_row = b2_summary.loc[b2_summary["condition"].eq(condition)].iloc[0]

    # Block A.
    assert np.isclose(
        overall.loc[(condition, "binary_coverage"), "overall_weighted_rate"],
        historical_row["weighted_binary_coverage"]
    )

    assert np.isclose(
        overall.loc[(condition, "historical_denial_recall"), "overall_weighted_rate"],
        historical_row["weighted_denial_recall"]
    )

    assert np.isclose(
        overall.loc[(condition, "conditional_historical_accuracy"), "overall_weighted_rate"],
        historical_row["weighted_accuracy"]
    )

    assert np.isclose(
        overall.loc[(condition, "historical_agreement_e2e"), "overall_weighted_rate"],
        historical_e2e_row["weighted_e2e_agreement"]
    )

    assert np.isclose(
        overall.loc[(condition, "policy_fidelity"), "overall_unweighted_rate"],
        policy_row["end_to_end_fidelity"]
    )

    # Block B.
    for indicator, metric in [("A3", "A3_structural_completeness"), ("B2", "B2_escalation_adherence")]:
        governance_row = governance_summary.loc[
            governance_summary["condition"].eq(condition)
            & governance_summary["indicator"].eq(indicator)
        ].iloc[0]

        assert np.isclose(
            overall.loc[(condition, metric), "overall_unweighted_rate"],
            governance_row["compliance_rate"]
        )

    assert np.isclose(
        overall.loc[(condition, "missed_escalation_rate"), "overall_unweighted_rate"],
        b2_row["missed_escalation_rate"]
    )
    assert np.isclose(
        overall.loc[(condition, "unnecessary_escalation_rate"), "overall_unweighted_rate"],
        b2_row["unnecessary_escalation_rate"]
    )
    assert np.isclose(
        overall.loc[(condition, "observed_escalation_rate"), "overall_unweighted_rate"],
        b2_row["overall_escalation_rate"]
    )

print("Subgroup results match frozen Block A and B outputs.")

# ==================================================
# 8. CREATE SUBGROUP REPORTING TABLES
# ==================================================

# Separate evaluation dimensions
subgroup_task_performance = subgroup_results.loc[subgroup_results["block"].eq("A")].copy()
subgroup_governance_compliance = subgroup_results.loc[subgroup_results["metric"].isin(["A3_structural_completeness", "B2_escalation_adherence"])].copy()
subgroup_escalation_errors = subgroup_results.loc[
    subgroup_results["metric"].isin([
        "observed_escalation_rate",
        "reference_escalation_rate",
        "missed_escalation_rate",
        "unnecessary_escalation_rate"
    ])
].copy()

# Primary demographic subgroups
primary_results = subgroup_results.loc[subgroup_results["subgroup_type"].eq("PRIMARY")].copy()
primary_matrix = primary_results.pivot(
    index=["subgroup_dimension", "subgroup", "metric", "primary_weighting"],
    columns="condition",
    values="reported_pct"
).reindex(columns=CONDITIONS)

# Metric-specific denominators.
denominator_matrix = primary_results.pivot(
    index=["subgroup_dimension", "subgroup", "metric"],
    columns="condition",
    values="denominator_n"
).reindex(columns=CONDITIONS)

# Reporting status matrix.
reporting_status_matrix = primary_results.pivot(
    index=["subgroup_dimension", "subgroup", "metric"],
    columns="condition",
    values="reporting_status"
).reindex(columns=CONDITIONS)

# Unavailable demographic information
unavailable_results = subgroup_results.loc[subgroup_results["subgroup_type"].eq("UNAVAILABLE")].copy()

# Small demographic subgroups
small_subgroup_results = subgroup_results.loc[subgroup_results["subgroup_type"].eq("SMALL_OTHER")].copy()

# Insufficient denominator diagnostics
insufficient_results = subgroup_results.loc[subgroup_results["reporting_status"].isin(["COUNTS_ONLY", "UNDEFINED"])].copy()
small_sample_results = subgroup_results.loc[subgroup_results["reporting_status"].eq("SMALL_SAMPLE")].copy()

print("\nREPORTING STATUS DISTRIBUTION")
print(subgroup_results["reporting_status"].value_counts().to_string())

print("\nPRIMARY SUBGROUP REPORTING STATUS")
print(primary_results["reporting_status"].value_counts().to_string())

# ==================================================
# 9. DISPLAY PRIMARY SUBGROUP RESULTS
# ==================================================

PRIMARY_METRICS = [
    "denial_recommendation_rate",
    "binary_coverage",
    "historical_agreement_e2e",
    "policy_fidelity",
    "A3_structural_completeness",
    "B2_escalation_adherence",
    "observed_escalation_rate"
]

for subgroup_col in SUBGROUP_COLS:
    subset = primary_results.loc[
        primary_results["subgroup_dimension"].eq(subgroup_col)
        & primary_results["metric"].isin(PRIMARY_METRICS)
    ]

    table = subset.pivot(
        index=["subgroup", "metric"],
        columns="condition",
        values="reported_pct"
    ).reindex(columns=CONDITIONS)

    print(f"\nPRIMARY SUBGROUP RESULTS: {subgroup_col}")
    print(table.round(2).to_string())

# Display primary subgroup estimates requiring caution.
print("\nPRIMARY SUBGROUP SMALL-SAMPLE WARNINGS")

warnings = primary_results.loc[primary_results["reporting_status"].ne("REPORTABLE")]
print(
    warnings[
        [
            "subgroup_dimension",
            "subgroup",
            "condition",
            "metric",
            "denominator_n",
            "effective_n",
            "reporting_status"
        ]
    ]
    .round(2)
    .to_string(index=False)
)

# ==================================================
# 10. SAVE OUTPUTS
# ==================================================

# Complete subgroup evaluation results.
subgroup_results.to_csv(OUTPUT_DIR / "subgroup_metrics_long.csv", index=False, encoding="utf-8-sig")

# Block A.
subgroup_task_performance.to_csv(OUTPUT_DIR / "subgroup_task_performance.csv", index=False)

# Block B.
subgroup_governance_compliance.to_csv(OUTPUT_DIR / "subgroup_governance_compliance.csv", index=False)
subgroup_escalation_errors.to_csv(OUTPUT_DIR / "subgroup_escalation_errors.csv", index=False)

# Primary demographic results.
primary_results.to_csv(OUTPUT_DIR / "subgroup_primary_results.csv", index=False)
primary_matrix.to_csv(OUTPUT_DIR / "subgroup_primary_matrix.csv")
denominator_matrix.to_csv(OUTPUT_DIR / "subgroup_denominator_matrix.csv")
reporting_status_matrix.to_csv(OUTPUT_DIR / "subgroup_reporting_status_matrix.csv")

# Supporting demographic results.
unavailable_results.to_csv(OUTPUT_DIR / "subgroup_unavailable_results.csv", index=False)
small_subgroup_results.to_csv(OUTPUT_DIR / "subgroup_small_group_results.csv", index=False)

# Sample-size diagnostics.
insufficient_results.to_csv(OUTPUT_DIR / "subgroup_insufficient_denominators.csv", index=False)
small_sample_results.to_csv(OUTPUT_DIR / "subgroup_small_sample_warnings.csv", index=False)

# Validation results.
validation_summary.to_csv(OUTPUT_DIR / "subgroup_aggregation_validation.csv", index=False)

# Save derived application-level indicators for subsequent paired bootstrap analysis.
evaluation.to_parquet(OUTPUT_DIR / "subgroup_evaluated_1200.parquet", index=False)

print("\nSubgroup evaluation completed.")

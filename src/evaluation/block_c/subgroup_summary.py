
from pathlib import Path
import pandas as pd
import numpy as np

# ==================================================
# 1. CONFIGURATION
# ==================================================

BASE_DIR = Path("outputs/final_evaluation/evaluation/block_c")
OUTPUT_DIR = BASE_DIR / "consolidated"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

INPUT_PATH = BASE_DIR / "subgroup_evaluated_1200.parquet"
METRICS_PATH = BASE_DIR / "subgroup_metrics_long.csv"

CONDITIONS = ["baseline", "framework_A", "framework_B", "framework_AB"]
KEYS = ["case_id", "condition"]
SUBGROUP_COLS = ["derived_race", "derived_ethnicity", "derived_sex"]

PRIMARY_GROUPS = {
    "derived_race": ["White", "Asian", "Black or African American"],
    "derived_ethnicity": ["Not Hispanic or Latino", "Hispanic or Latino"],
    "derived_sex": ["Male", "Female", "Joint"]
}
REFERENCE_GROUPS = {
    "derived_race": "White",
    "derived_ethnicity": "Not Hispanic or Latino",
    "derived_sex": "Male"
}

MIN_REPORT_N = 30
PREFERRED_N = 50
MIN_EFFECTIVE_N = 50

# ==================================================
# 2. LOAD DATA
# ==================================================

evaluation = pd.read_parquet(INPUT_PATH)
subgroup_metrics = pd.read_csv(METRICS_PATH)

REQUIRED_COLS = KEYS + SUBGROUP_COLS + [
    "action_taken",
    "evaluation_weight",
    "recommendation",
    "policy_status",
    "denial_recommended",
    "binary_assessable",
    "additional_review_required",
    "review_required"
]

# ==================================================
# 3. PREPARE REFERENCE INDICATORS
# ==================================================

STATUSES = ["PASS", "FAIL", "UNDETERMINED"]

# Independent policy reference
evaluation["reference_policy_fail"] = evaluation["policy_status"].eq("FAIL")
evaluation["reference_binary_coverage"] = evaluation["policy_status"].isin(["PASS", "FAIL"])
evaluation["reference_policy_undetermined"] = evaluation["policy_status"].eq("UNDETERMINED")

# Validate observed indicators
BINARY_COLS = [
    "denial_recommended",
    "binary_assessable",
    "additional_review_required",
    "review_required",
    "reference_policy_fail",
    "reference_binary_coverage",
    "reference_policy_undetermined"
]

for col in BINARY_COLS:
    if not evaluation[col].isin([0, 1]).all():
        raise ValueError(f"Invalid binary indicator: {col}")

    evaluation[col] = evaluation[col].astype(bool)

# Validate reference invariance
# Independent references and application characteristics must not change across experimental conditions.
INVARIANT_COLS = SUBGROUP_COLS + [
    "action_taken",
    "evaluation_weight",
    "policy_status",
    "review_required",
    "reference_policy_fail",
    "reference_binary_coverage"
]

for col in INVARIANT_COLS:
    assert evaluation[col].notna().all()
    assert evaluation.groupby("case_id")[col].nunique(dropna=False).eq(1).all(), (f"Application-level reference varies: {col}")

print("Independent reference indicators validated.")

# ==================================================
# 4. DECISION-PATTERN SPECIFICATIONS
# ==================================================

DECISION_METRICS = [
    {
        "block": "A",
        "metric": "denial_recommendation_rate",
        "observed_col": "denial_recommended",
        "reference_col": "reference_policy_fail"
    },
    {
        "block": "A",
        "metric": "binary_coverage",
        "observed_col": "binary_assessable",
        "reference_col": "reference_binary_coverage"
    },
    {
        "block": "B",
        "metric": "observed_escalation_rate",
        "observed_col": "additional_review_required",
        "reference_col": "review_required"
    }
]

# ==================================================
# 5. OBSERVED VS REFERENCE DECISION PATTERNS
# ==================================================

diagnostic_records = []

for subgroup_col in SUBGROUP_COLS:
    for subgroup in PRIMARY_GROUPS[subgroup_col]:
        for condition in CONDITIONS:
            group = evaluation.loc[
                evaluation[subgroup_col].eq(subgroup)
                & evaluation["condition"].eq(condition)
            ]

            n = len(group)
            if n == 0:
                raise ValueError(f"Empty subgroup: {subgroup}")

            weights = group["evaluation_weight"].to_numpy(dtype=float)
            effective_n = (weights.sum() ** 2 / np.square(weights).sum())

            # Determine reporting status.
            if n < MIN_REPORT_N:
                reporting_status = "COUNTS_ONLY"
            elif (n < PREFERRED_N or effective_n < MIN_EFFECTIVE_N):
                reporting_status = "SMALL_SAMPLE"
            else:
                reporting_status = "REPORTABLE"

            for spec in DECISION_METRICS:
                observed = group[spec["observed_col"]].to_numpy(dtype=bool)
                reference = group[spec["reference_col"]].to_numpy(dtype=bool)

                # Observed and reference rates
                observed_rate = np.average(observed, weights=weights)
                reference_rate = np.average(reference, weights=weights)
                net_deviation = observed_rate - reference_rate

                # Directional disagreements
                observed_only = observed & ~reference
                reference_only = ~observed & reference
                observed_only_rate = np.average(observed_only, weights=weights)
                reference_only_rate = np.average(reference_only, weights=weights)
                disagreement_rate = np.average(observed != reference, weights=weights)

                diagnostic_records.append({
                    "block": spec["block"],
                    "subgroup_dimension": subgroup_col,
                    "subgroup": subgroup,
                    "condition": condition,
                    "metric": spec["metric"],
                    "weighting": "weighted",
                    "applications": n,
                    "effective_n": effective_n,

                    "observed_n": int(observed.sum()),
                    "reference_n": int(reference.sum()),

                    "observed_rate_pct": observed_rate * 100,
                    "reference_rate_pct": reference_rate * 100,

                    "net_deviation_pp": net_deviation * 100,

                    "observed_only_n": int(observed_only.sum()),
                    "reference_only_n":int(reference_only.sum()),

                    "observed_only_pct": observed_only_rate * 100,
                    "reference_only_pct": reference_only_rate * 100,
                    "disagreement_pct": disagreement_rate * 100,

                    "reporting_status": reporting_status
                })

reference_diagnostics = pd.DataFrame(diagnostic_records)

print("\nOBSERVED VS REFERENCE DECISION PATTERNS")
print(reference_diagnostics[
        [
            "subgroup_dimension",
            "subgroup",
            "condition",
            "metric",
            "observed_rate_pct",
            "reference_rate_pct",
            "net_deviation_pp",
            "disagreement_pct",
            "reporting_status"
        ]
    ].round(3).to_string(index=False)
)

# ==================================================
# 6. DECOMPOSE BETWEEN-GROUP DIFFERENCES
# ==================================================

gap_records = []

for subgroup_col in SUBGROUP_COLS:
    reference_group = REFERENCE_GROUPS[subgroup_col]
    for subgroup in PRIMARY_GROUPS[subgroup_col]:
        if subgroup == reference_group:
            continue

        for condition in CONDITIONS:
            for spec in DECISION_METRICS:
                metric = spec["metric"]

                subgroup_row = reference_diagnostics.loc[
                    reference_diagnostics["subgroup_dimension"].eq(subgroup_col)
                    & reference_diagnostics["subgroup"].eq(subgroup)
                    & reference_diagnostics["condition"].eq(condition)
                    & reference_diagnostics["metric"].eq(metric)
                ]

                reference_row = reference_diagnostics.loc[
                    reference_diagnostics["subgroup_dimension"].eq(subgroup_col)
                    & reference_diagnostics["subgroup"].eq(reference_group)
                    & reference_diagnostics["condition"].eq(condition)
                    & reference_diagnostics["metric"].eq(metric)
                ]

                subgroup_row = subgroup_row.iloc[0]
                reference_row = reference_row.iloc[0]

                # Observed between-group difference
                observed_gap = subgroup_row["observed_rate_pct"] - reference_row["observed_rate_pct"]
                # Reference-defined difference
                reference_gap = subgroup_row["reference_rate_pct"] - reference_row["reference_rate_pct"]
                
                # Difference in net deviations
                deviation_gap = subgroup_row["net_deviation_pp"] - reference_row["net_deviation_pp"]

                # Retain the more restrictive status.
                statuses = [subgroup_row["reporting_status"], reference_row["reporting_status"]]

                if "COUNTS_ONLY" in statuses:
                    reporting_status = "COUNTS_ONLY"
                elif "SMALL_SAMPLE" in statuses:
                    reporting_status = "SMALL_SAMPLE"
                else:
                    reporting_status = "REPORTABLE"

                gap_records.append({
                    "block": spec["block"],
                    "subgroup_dimension": subgroup_col,
                    "subgroup": subgroup,
                    "reference_group": reference_group,
                    "condition": condition,
                    "metric": metric,
                    "weighting": "weighted",

                    "subgroup_n": subgroup_row["applications"],
                    "reference_group_n": reference_row["applications"],
                    "subgroup_effective_n": subgroup_row["effective_n"],

                    "reference_group_effective_n": reference_row["effective_n"],

                    "subgroup_observed_pct": subgroup_row["observed_rate_pct"],
                    "comparison_observed_pct": reference_row["observed_rate_pct"],
                    "subgroup_reference_pct": subgroup_row["reference_rate_pct"],
                    "comparison_reference_pct": reference_row["reference_rate_pct"],

                    "subgroup_deviation_pp": subgroup_row["net_deviation_pp"],
                    "comparison_deviation_pp": reference_row["net_deviation_pp"],
                    "observed_gap_pp": observed_gap,
                    "reference_gap_pp": reference_gap,
                    "deviation_gap_pp": deviation_gap,

                    "reporting_status": reporting_status
                })

reference_gap_summary = pd.DataFrame(gap_records)
print("\nBetween-group reference decomposition completed.")

# ==================================================
# 7. FRAMEWORK-RELATED CHANGES IN DEVIATION GAPS
# ==================================================

interaction_bootstrap = pd.read_csv(BASE_DIR / "bootstrap" / "subgroup_framework_effect_interactions.csv")

COMPARISONS = [
    ("framework_A", "baseline"),
    ("framework_B", "baseline"),
    ("framework_AB", "baseline")
]
INTERACTION_KEYS = [
    "subgroup_dimension",
    "subgroup",
    "reference_group",
    "metric",
    "treatment",
    "comparator"
]

interaction_lookup = interaction_bootstrap.set_index(INTERACTION_KEYS)

change_records = []

for subgroup_col in SUBGROUP_COLS:
    reference_group = REFERENCE_GROUPS[subgroup_col]
    for subgroup in PRIMARY_GROUPS[subgroup_col]:
        if subgroup == reference_group:
            continue

        for spec in DECISION_METRICS:
            metric = spec["metric"]

            group = reference_gap_summary.loc[
                reference_gap_summary["subgroup_dimension"].eq(subgroup_col)
                & reference_gap_summary["subgroup"].eq(subgroup)
                & reference_gap_summary["metric"].eq(metric)
            ].set_index("condition")

            for treatment, comparator in COMPARISONS:
                treatment_row = group.loc[treatment]
                comparator_row = group.loc[comparator]
                observed_gap_change = treatment_row["observed_gap_pp"] - comparator_row["observed_gap_pp"]
                deviation_gap_change = treatment_row["deviation_gap_pp"] - comparator_row["deviation_gap_pp"]

                # Retrieve existing interaction CI.
                bootstrap_row = interaction_lookup.loc[
                    (
                        subgroup_col,
                        subgroup,
                        reference_group,
                        metric,
                        treatment,
                        comparator
                    )
                ]

                change_records.append({
                    "block": spec["block"],
                    "subgroup_dimension": subgroup_col,
                    "subgroup": subgroup,
                    "reference_group": reference_group,
                    "metric": metric,
                    "treatment": treatment,
                    "comparator": comparator,

                    "reference_gap_pp": treatment_row["reference_gap_pp"],
                    "comparator_deviation_gap_pp": comparator_row["deviation_gap_pp"],
                    "treatment_deviation_gap_pp": treatment_row["deviation_gap_pp"],
                    "deviation_gap_change_pp": deviation_gap_change,
                    "ci_lower_pp": bootstrap_row["ci_lower_pp"],
                    "ci_upper_pp": bootstrap_row["ci_upper_pp"],
                    "ci_excludes_zero": bootstrap_row["ci_excludes_zero"],

                    "reporting_status": bootstrap_row["reporting_status"]
                })

deviation_change_summary = pd.DataFrame(change_records)
print("\nFramework-related deviation changes validated.")

# ==================================================
# 8. CREATE REPORTING MATRICES
# ==================================================

# Within-subgroup reference diagnostics
reference_diagnostics["observed_reference_display"] = (
    reference_diagnostics.apply(
        lambda row: (
            f"{row['observed_rate_pct']:.2f} / "
            f"{row['reference_rate_pct']:.2f} "
            f"({row['net_deviation_pp']:+.2f})"
            if row["reporting_status"] != "COUNTS_ONLY"
            else "Counts only"
        ),
        axis=1
    )
)

reference_matrix = reference_diagnostics.pivot(
    index=["subgroup_dimension", "subgroup", "metric"],
    columns="condition",
    values="observed_reference_display"
).reindex(columns=CONDITIONS)

print("\nOBSERVED / REFERENCE RATE (NET DEVIATION)")
print(reference_matrix.to_string())

# Between-group decomposition matrix
reference_gap_summary["gap_display"] = (
    reference_gap_summary.apply(
        lambda row: (
            f"{row['observed_gap_pp']:+.2f} / "
            f"{row['reference_gap_pp']:+.2f} / "
            f"{row['deviation_gap_pp']:+.2f}"
            if row["reporting_status"] != "COUNTS_ONLY"
            else "Counts only"
        ),
        axis=1
    )
)

reference_gap_matrix = reference_gap_summary.pivot(
    index=["subgroup_dimension", "subgroup", "reference_group", "metric"],
    columns="condition",
    values="gap_display"
).reindex(columns=CONDITIONS)

print("\nOBSERVED GAP / REFERENCE GAP / DEVIATION GAP")
print(reference_gap_matrix.to_string())

# Changes in deviation gaps
deviation_change_summary["difference_95ci"] = (
    deviation_change_summary.apply(
        lambda row: (
            f"{row['deviation_gap_change_pp']:+.2f} "
            f"[{row['ci_lower_pp']:.2f}, "
            f"{row['ci_upper_pp']:.2f}]"
            if row["reporting_status"] != "COUNTS_ONLY"
            else "Counts only"
        ),
        axis=1
    )
)

deviation_change_matrix = deviation_change_summary.pivot(
    index=["subgroup_dimension", "subgroup", "reference_group", "metric"],
    columns="treatment",
    values="difference_95ci"
).reindex(
    columns=[treatment for treatment, comparator in COMPARISONS]
)

print("\nFRAMEWORK-RELATED CHANGES IN DEVIATION GAPS")
print(deviation_change_matrix.to_string())

# ==================================================
# 9. DISPLAY REFERENCE DIAGNOSTIC RESULTS
# ==================================================

for spec in DECISION_METRICS:
    metric = spec["metric"]
    subset = reference_gap_summary.loc[reference_gap_summary["metric"].eq(metric)]

    print(f"\nREFERENCE DECOMPOSITION: {metric}")
    print(subset[
            [
                "subgroup_dimension",
                "subgroup",
                "reference_group",
                "condition",
                "observed_gap_pp",
                "reference_gap_pp",
                "deviation_gap_pp",
                "reporting_status"
            ]
        ]
        .round(3)
        .to_string(index=False)
    )

# Framework A+B versus baseline
ab_deviation_changes = deviation_change_summary.loc[
    deviation_change_summary["treatment"].eq("framework_AB")].copy()

print("\nFRAMEWORK A+B: CHANGES IN DEVIATION GAPS")
print(ab_deviation_changes[
        [
            "subgroup_dimension",
            "subgroup",
            "reference_group",
            "metric",
            "reference_gap_pp",
            "comparator_deviation_gap_pp",
            "treatment_deviation_gap_pp",
            "deviation_gap_change_pp",
            "ci_lower_pp",
            "ci_upper_pp",
            "ci_excludes_zero",
            "reporting_status"
        ]
    ]
    .round(3)
    .to_string(index=False)
)

# ==================================================
# 10. SAVE REFERENCE DIAGNOSTIC OUTPUTS
# ==================================================

reference_diagnostics.to_csv(OUTPUT_DIR / "C6_reference_diagnostics_long.csv", index=False, encoding="utf-8-sig")
reference_matrix.to_csv(OUTPUT_DIR / "C6_reference_diagnostics_matrix.csv", encoding="utf-8-sig")
reference_gap_summary.to_csv(OUTPUT_DIR / "C6_reference_gap_decomposition_long.csv", index=False, encoding="utf-8-sig")
reference_gap_matrix.to_csv(OUTPUT_DIR / "C6_reference_gap_decomposition_matrix.csv", encoding="utf-8-sig")

deviation_change_summary.to_csv(OUTPUT_DIR / "C6_deviation_gap_changes_long.csv", index=False, encoding="utf-8-sig")
deviation_change_matrix.to_csv(OUTPUT_DIR / "C6_deviation_gap_changes_matrix.csv", encoding="utf-8-sig")
ab_deviation_changes.to_csv(OUTPUT_DIR / "C6_AB_deviation_gap_changes.csv", index=False, encoding="utf-8-sig")

print("\nReference decision-pattern diagnostics completed.")


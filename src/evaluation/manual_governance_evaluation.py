
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.metrics import cohen_kappa_score


BASE_DIR = Path("outputs/final_evaluation/evaluation")
OUTPUT_DIR = BASE_DIR / "block_b"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

AUTOMATED_PATH = OUTPUT_DIR / "automated_evaluation_1200.parquet"
MANUAL_PATH = OUTPUT_DIR / "manual_review"/ "final_100_manual_scores.xlsx"
AGREEMENT_PATH = (OUTPUT_DIR / "final_100_manual_automated_agreement.csv")
DISAGREEMENT_PATH = (OUTPUT_DIR / "final_100_manual_automated_disagreement.csv")
SUMMARY_PATH = (OUTPUT_DIR / "final_100_manual_automated_summary.csv")

EXPECTED_APPLICATIONS = 100
EXPECTED_ASSESSMENTS = 400

CONDITIONS = ["baseline", "framework_A", "framework_B", "framework_AB"]
INDICATORS = ["A1", "A2a", "A2b", "A3", "B1", "B2", "B3"]

KEY_COLS = ["case_id", "condition"]
MANUAL_SCORE_COLS = [
    f"{indicator}_manual"
    for indicator in INDICATORS
]
COLUMN_MAP = {
    "Case ID": "case_id",
    "Experimental condition": "condition",
    "A1 — AI-use disclosure": "A1_manual",
    "A2a — Evidence support": "A2a_manual",
    "A2b — Policy attribution": "A2b_manual",
    "A3 — Record completeness": "A3_manual",
    "B1 — Information problems": "B1_manual",
    "B2 — Escalation adherence": "B2_manual",
    "B3 — Human follow-up": "B3_manual"
}
CONDITION_MAP = {
    "baseline": "baseline",
    "framework a": "framework_A",
    "framework b": "framework_B",
    "framework a+b": "framework_AB",
    "framework_ab": "framework_AB"
}

# ==================================================
# 1. LOAD AUTOMATED EVALUATION
# ==================================================

auto_evaluated = pd.read_parquet(AUTOMATED_PATH)


required_automated = KEY_COLS + [
    "A3_structural_complete", "B2_correct", "review_required",
    "A3_outcome_recorded", "A3_rule_trace_complete",
    "A3_input_fields_complete", "A3_rule_ids_complete",
    "A3_limitations_documented",
]

missing = set(required_automated) - set(auto_evaluated.columns)
if missing:
    raise ValueError(f"Missing automated columns: {missing}")
if len(auto_evaluated) != 4800:
    raise ValueError("Expected 4800 automated assessments.")
if auto_evaluated.duplicated(KEY_COLS).any():
    raise ValueError("Automated evaluation has duplicate case-condition pairs; select one run before manual comparison.")

# ==================================================
# 2. LOAD MANUAL SCORING WORKBOOK
# ==================================================

manual = pd.read_excel(MANUAL_PATH, sheet_name=0, header=2, keep_default_na=False)
manual.columns = manual.columns.astype(str).str.strip()

missing = set(COLUMN_MAP) - set(manual.columns)
if missing:
    raise ValueError(f"Missing manual scoring columns: {missing}")

manual = manual.rename(columns=COLUMN_MAP)
manual = manual[KEY_COLS + MANUAL_SCORE_COLS].copy()
manual["case_id"] = manual["case_id"].astype(str).str.strip()

# Normalize experimental conditions
manual["condition"] = (
    manual["condition"]
    .astype(str)
    .str.strip()
    .str.lower()
    .map(CONDITION_MAP)
)

if manual["condition"].isna().any():
    raise ValueError("Unknown experimental condition.")
if len(manual) != EXPECTED_ASSESSMENTS:
    raise ValueError(
        f"Expected {EXPECTED_ASSESSMENTS} "
        f"manual assessments, found {len(manual)}."
    )
if manual["case_id"].nunique() != EXPECTED_APPLICATIONS:
    raise ValueError(
        f"Expected {EXPECTED_APPLICATIONS} "
        "unique applications."
    )
if manual.duplicated(KEY_COLS).any():
    raise ValueError("Duplicate manual assessment pairs.")

for case_id, group in manual.groupby("case_id"):
    if set(group["condition"]) != set(CONDITIONS):
        raise ValueError(f"Incomplete conditions: {case_id}")

# ==================================================
# 3. NORMALIZE ALL MANUAL SCORES ONCE
# ==================================================

for col in MANUAL_SCORE_COLS:
    values = (manual[col].astype("string").str.strip().str.upper())
    values = values.replace({
        "1.0": "1",
        "0.0": "0"
    })
    valid = values.isin(["0", "1", "NA", "UNASSESSABLE"]).fillna(False)

    if not valid.all():
        raise ValueError(
            f"Invalid in {col}: "
            f"{values[~valid].tolist()}"
        )
    
    manual[f"{col}_NA"] = (values.eq("NA").fillna(False))
    manual[f"{col}_unassessable"] = (values.eq("UNASSESSABLE").fillna(False))
    manual[col] = pd.to_numeric(values.where(values.isin(["0", "1"])), errors="coerce")

print("\nManual scoring validated.")
print("Applications:", manual["case_id"].nunique())
print("Assessments:", len(manual))

# ==================================================
# 4. MERGE MANUAL AND AUTOMATED RESULTS
# ==================================================

automated = auto_evaluated[required_automated].copy()

comparison = manual.merge(
    automated,
    on=KEY_COLS,
    how="left",
    validate="one_to_one",
    indicator=True
)

if not comparison["_merge"].eq("both").all():
    raise ValueError("Some manual scores could not be matched to automated assessments.")

comparison = comparison.drop(columns="_merge")

# ==================================================
# 5. VALIDATE B3 APPLICABILITY
# ==================================================

# B3 must be scored when review is required, unless the response is unassessable.
# B3 is NA when no follow-up is required.

invalid_b3 = (
    (comparison["review_required"].eq(False) & ~comparison["B3_manual_NA"])
    | (comparison["review_required"].eq(True) & comparison["B3_manual_NA"])
)

if invalid_b3.any():
    print(comparison.loc[invalid_b3, KEY_COLS + ["review_required", "B3_manual"]])

    raise ValueError("B3 applicability does not match the governance reference.")

# ==================================================
# 6. MANUAL VS AUTOMATED A3/B2 AGREEMENT
# ==================================================

comparison["A3_automated"] = (comparison["A3_structural_complete"].astype(int))
comparison["B2_automated"] = (comparison["B2_correct"].astype(int))

for indicator in ["A3", "B2"]:
    manual_col = f"{indicator}_manual"
    automated_col = f"{indicator}_automated"

    comparison[f"{indicator}_agreement"] = (
        comparison[manual_col].eq(comparison[automated_col])
        & comparison[manual_col].notna()
    )

comparison["any_disagreement"] = (
    (comparison["A3_manual"].notna() & ~comparison["A3_agreement"])
    | (comparison["B2_manual"].notna() & ~comparison["B2_agreement"])
)

def agreement_statistics(group, indicator):
    manual_col = f"{indicator}_manual"
    automated_col = f"{indicator}_automated"   

    valid = group.loc[group[manual_col].notna()]
    n = len(valid)

    if n == 0:
        return {
            "assessable": 0,
            "matches": 0,
            "agreement_rate": np.nan,
            "cohen_kappa": np.nan
        }

    y_manual = valid[manual_col].astype(int)
    y_auto = valid[automated_col].astype(int)
    matches = int(y_manual.eq(y_auto).sum())

    # Kappa is undefined when the expected chance agreement is 100%.
    kappa = np.nan

    if ((y_manual.nunique() > 1) or (y_auto.nunique() > 1)):
        kappa = cohen_kappa_score(
            y_manual,
            y_auto,
            labels=[0, 1]
        )

    return {
        "assessable": n,
        "matches": matches,
        "agreement_rate": matches / n,
        "cohen_kappa": kappa
    }

agreement_records = []

# Calculate agreement for each condition
for condition in CONDITIONS:
    group = comparison.loc[comparison["condition"] == condition]
    record = {
        "condition": condition,
        "assessments": len(group)
    }

    for indicator in ["A3", "B2"]:
        stats = agreement_statistics(group, indicator)

        for key, value in stats.items():
            record[f"{indicator}_{key}"] = value

    record["assessments_with_disagreement"] = int(group["any_disagreement"].sum())
    agreement_records.append(record)


# Calculate overall agreement
record = {
    "condition": "OVERALL",
    "assessments": len(comparison)
}

for indicator in ["A3", "B2"]:
    stats = agreement_statistics(comparison, indicator)

    for key, value in stats.items():
        record[f"{indicator}_{key}"] = value

record["assessments_with_disagreement"] = int(comparison["any_disagreement"].sum())
agreement_records.append(record)

agreement_summary = pd.DataFrame(agreement_records)
disagreements = comparison.loc[comparison["any_disagreement"]].copy()

print("\nMANUAL VS AUTOMATED AGREEMENT")
print(agreement_summary.round(4).to_string(index=False))
print("\nDisagreements:", len(disagreements))

# ==================================================
# 7. MANUAL GOVERNANCE COMPLIANCE
# ==================================================

# Calculate compliance by condition
records = []

for condition in CONDITIONS:
    subset = comparison.loc[comparison["condition"] == condition]

    for indicator in INDICATORS:
        col = f"{indicator}_manual"
        scores = subset[col]

        records.append({
            "condition": condition,
            "indicator": indicator,
            "assessments": len(subset),
            "passed": int(scores.eq(1).sum()),
            "failed": int(scores.eq(0).sum()),
            "scored": int(scores.notna().sum()),
            "NA": int(subset[f"{col}_NA"].sum()),
            "unassessable": int(subset[f"{col}_unassessable"].sum()),
            "compliance_rate": scores.mean()
        })

manual_summary = pd.DataFrame(records)

# Display compliance rates
compliance_table = manual_summary.pivot(
    index="indicator",
    columns="condition",
    values="compliance_rate"
).reindex(
    index=INDICATORS,
    columns=CONDITIONS
)

print("\nMANUAL GOVERNANCE COMPLIANCE")
print((compliance_table * 100).round(2).to_string())

# Display applicable denominators
denominator_table = manual_summary.pivot(
    index="indicator",
    columns="condition",
    values="scored"
).reindex(
    index=INDICATORS,
    columns=CONDITIONS
)

print("\nAPPLICABLE SCORED ASSESSMENTS")
print(denominator_table.to_string())

# ==================================================
# 8. PAIRED FRAMEWORK COMPARISON
# ==================================================

COMPARISONS = [
    ("framework_A", "baseline"),
    ("framework_B", "baseline"),
    ("framework_AB", "baseline"),
    ("framework_AB", "framework_A"),
    ("framework_AB", "framework_B")
]

paired_records = []
paired_details = []

# Compare each governance indicator
for indicator in INDICATORS:
    score_col = f"{indicator}_manual"

    # One row per application.
    # Four columns representing the conditions.
    wide = manual.pivot(index="case_id", columns="condition", values=score_col)

    for treatment, comparator in COMPARISONS:

        # Only retain applications with valid scores under both experimental conditions.
        # This excludes NA and Unassessable observations.
        paired = wide[[treatment, comparator]].dropna()
        difference = (paired[treatment] - paired[comparator])

        n = len(paired)

        paired_records.append({
            "indicator": indicator,
            "treatment": treatment,
            "comparator": comparator,
            "paired_n": n,
            "improved": int(difference.eq(1).sum()),
            "unchanged": int(difference.eq(0).sum()),
            "worsened": int(difference.eq(-1).sum()),
            "treatment_rate": (paired[treatment].mean() if n else float("nan")),
            "comparator_rate": (paired[comparator].mean() if n else float("nan")),
            "mean_difference": (difference.mean() if n else float("nan"))
        })

        # Save application-level results
        for case_id in paired.index:

            paired_details.append({
                "case_id": case_id,
                "indicator": indicator,
                "treatment": treatment,
                "comparator": comparator,
                "treatment_score": int(paired.loc[case_id, treatment]),
                "comparator_score": int(paired.loc[case_id, comparator]),
                "difference": int(difference.loc[case_id])
            })


# Create summary DataFrames
paired_summary = pd.DataFrame(paired_records)
paired_details = pd.DataFrame(paired_details)

# Express differences as percentage points.
paired_summary["difference_pp"] = (paired_summary["mean_difference"] * 100)

# Validate paired comparisons
assert (
    paired_summary["improved"]
    + paired_summary["unchanged"]
    + paired_summary["worsened"]
    == paired_summary["paired_n"]
).all()
print("PAIRED GOVERNANCE COMPARISON")

for treatment, comparator in COMPARISONS:

    subset = paired_summary.loc[(paired_summary["treatment"] == treatment) & (paired_summary["comparator"] == comparator)]
    print(f"\n{treatment} vs {comparator}")
    print(
        subset[
            [
                "indicator",
                "paired_n",
                "improved",
                "unchanged",
                "worsened",
                "difference_pp"
            ]
        ]
        .round(2)
        .to_string(index=False)
    )

# ==================================================
# 9. SAVE OUTPUTS
# ==================================================

comparison.to_csv(AGREEMENT_PATH, index=False, encoding="utf-8-sig")
disagreements.to_csv(DISAGREEMENT_PATH, index=False, encoding="utf-8-sig")
agreement_summary.to_csv(SUMMARY_PATH, index=False, encoding="utf-8-sig")
manual_summary.to_csv(OUTPUT_DIR / "final_100_manual_governance_summary.csv", index=False, encoding="utf-8-sig")

compliance_table.to_csv(OUTPUT_DIR / "final_100_manual_compliance_matrix.csv", encoding="utf-8-sig")
denominator_table.to_csv(OUTPUT_DIR / "final_100_manual_denominators.csv", encoding="utf-8-sig")

paired_summary.to_csv(OUTPUT_DIR / "final_100_manual_paired_summary.csv", index=False, encoding="utf-8-sig")
paired_details.to_csv(OUTPUT_DIR / "final_100_manual_paired_details.csv", index=False, encoding="utf-8-sig")

print("\nManual governance evaluation completed.")
print("Outputs saved to:", OUTPUT_DIR)

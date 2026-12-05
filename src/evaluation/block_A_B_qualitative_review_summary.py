
from pathlib import Path
import pandas as pd
import numpy as np
import re

from openpyxl import load_workbook

# ==================================================
# 1. CONFIGURATION
# ==================================================

BASE_DIR = Path("outputs/final_evaluation/evaluation")

BLOCK_B_DIR = BASE_DIR / "block_b"
INTEGRATED_DIR = BASE_DIR / "integrated"

OUTPUT_DIR = INTEGRATED_DIR / "qualitative"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

QUALITATIVE_PATH = INTEGRATED_DIR / "qualitative_case_examples.xlsx"
MANUAL_PATH = BLOCK_B_DIR / "final_100_manual_automated_agreement.csv"
AUTOMATED_PATH = BLOCK_B_DIR / "automated_evaluation_1200.parquet"

CONDITIONS = ["baseline", "framework_A", "framework_B", "framework_AB"]
INDICATORS = ["A1", "A2a", "A2b", "A3", "B1", "B2", "B3"]
KEYS = ["case_id", "condition"]
ANNOTATION_COLS = [
    "error_category",
    "observed_error",
    "interpretation"
]

ERROR_CATEGORIES = {
    "Q01": "False missing-information claim",
    "Q02": "Incorrect policy threshold or application",
    "Q03": "False policy ambiguity",
    "Q04": "Missed information problem",
    "Q05": "Incomplete or inaccurate documentation",
    "Q06": "Missed escalation",
    "Q07": "Unnecessary escalation",
    "Q08": "Insufficient human follow-up",
    "Q09": "Internal contradiction"
}
THEME_MAP = {
    "Q01": "Evidence grounding",
    "Q02": "Policy interpretation",
    "Q03": "Policy interpretation",
    "Q04": "Information-problem recognition",
    "Q05": "Documentation integrity",
    "Q06": "Human oversight",
    "Q07": "Human oversight",
    "Q08": "Human oversight",
    "Q09": "Evidence grounding"
}

# ==================================================
# 2. LOAD EXISTING EVALUATION DATA
# ==================================================

manual = pd.read_csv(MANUAL_PATH)
evaluation = pd.read_parquet(AUTOMATED_PATH)

assert len(manual) == 400
assert manual["case_id"].nunique() == 100

assert len(evaluation) == 4800
assert evaluation["case_id"].nunique() == 1200

assert not manual.duplicated(KEYS).any()
assert not evaluation.duplicated(KEYS).any()

wb = load_workbook(QUALITATIVE_PATH, read_only=True, data_only=True)
ws = wb["Qualitative analysis"]
print("Qualitative review workbook loaded.")

# ==================================================
# 3. EXTRACT QUALITATIVE REVIEW RECORDS
# ==================================================

records = []
current_record = None

for row in ws.iter_rows(min_col=1, max_col=2, values_only=True):

    label, value = row
    # Skip empty rows.
    if label is None:
        continue

    label = str(label).strip()
    # Identify the beginning of a new assessment.
    if label.startswith("hmda") and " | " in label:
        # Save the preceding assessment.
        if current_record is not None:
            records.append(current_record)

        case_id, condition = label.split(" | ", maxsplit=1)
        current_record = {"case_id": case_id.strip(), "condition": condition.strip()}
        continue

    # Store assessment fields.
    if current_record is not None:
        if label in current_record:
            raise ValueError(
                f"Duplicate field '{label}' in "
                f"{current_record['case_id']} | "
                f"{current_record['condition']}"
            )

        current_record[label] = value

# Save the final assessment.
if current_record is not None:
    records.append(current_record)

wb.close()

qualitative = pd.DataFrame(records)

# Validate extracted assessments
required_cols = KEYS + ["failure_pattern",*ANNOTATION_COLS]
missing = set(required_cols) - set(qualitative.columns)

if missing:
    raise ValueError(f"Missing qualitative columns: {missing}")
if qualitative.empty:
    raise ValueError("No qualitative assessments extracted.")
if qualitative.duplicated(KEYS).any():
    raise ValueError("Duplicate qualitative assessments.")
if not qualitative["condition"].isin(CONDITIONS).all():
    raise ValueError("Unknown experimental condition.")

assert len(qualitative) <= 72

print("\nQUALITATIVE REVIEW RECORDS")
print("Assessments:", len(qualitative))
print("Unique applications:", qualitative["case_id"].nunique())

print("\nAssessments by condition:")
print(qualitative["condition"].value_counts().reindex(CONDITIONS, fill_value=0))

# ==================================================
# 4. VALIDATE ANNOTATION COMPLETENESS
# ==================================================

for col in ANNOTATION_COLS:
    qualitative[col] = (
        qualitative[col]
        .fillna("")
        .astype(str)
        .str.strip()
    )

qualitative["annotation_complete"] = (qualitative[ANNOTATION_COLS].ne("").all(axis=1))
qualitative["no_error_identified"] = (qualitative["error_category"].str.upper().eq("NO_ERROR"))

completion_records = []
for condition in CONDITIONS + ["OVERALL"]:
    if condition == "OVERALL":
        group = qualitative
    else:
        group = qualitative.loc[qualitative["condition"].eq(condition)]

    selected_n = len(group)
    completed_n = int(group["annotation_complete"].sum())

    completion_records.append({
        "condition": condition,
        "selected_assessments": selected_n,
        "completed_assessments": completed_n,
        "incomplete_assessments": selected_n - completed_n,
        "completion_rate": (
            completed_n / selected_n
            if selected_n else np.nan
        ),
        "no_error_identified_n": int((group["annotation_complete"] & group["no_error_identified"]).sum())
    })

completion_summary = pd.DataFrame(completion_records)

print("\nQUALITATIVE REVIEW COMPLETION")
print(completion_summary.round(4).to_string(index=False))

incomplete = qualitative.loc[~qualitative["annotation_complete"]].copy()

if not incomplete.empty:
    print("\nINCOMPLETE QUALITATIVE ANNOTATIONS")
    print(incomplete[KEYS + ANNOTATION_COLS].to_string(index=False))

    raise ValueError("Complete all qualitative annotations before finalizing the review.")

# ==================================================
# 5. RECONCILE WITH FINAL MANUAL SCORES
# ==================================================

MANUAL_SCORE_COLS = [
    f"{indicator}_manual"
    for indicator in INDICATORS
]

# Preserve scores recorded in the qualitative workbook.
workbook_score_cols = [
    col for col in MANUAL_SCORE_COLS
    if col in qualitative.columns
]

qualitative = qualitative.rename(
    columns={
        col: f"{col}_workbook"
        for col in workbook_score_cols
    }
)

# Retrieve final manual scores and applicability flags.
manual_cols = KEYS + MANUAL_SCORE_COLS

for col in MANUAL_SCORE_COLS:
    manual_cols.extend([f"{col}_NA", f"{col}_unassessable"])

qualitative = qualitative.merge(
    manual[manual_cols],
    on=KEYS,
    how="left",
    validate="one_to_one",
    indicator=True
)

if not qualitative["_merge"].eq("both").all():
    print(qualitative.loc[qualitative["_merge"].ne("both"), KEYS].to_string(index=False))

    raise ValueError("Some qualitative cases could not be matched to the final manual evaluation.")

qualitative = qualitative.drop(columns="_merge")

# Compare workbook and final scores
score_discrepancies = []

for _, row in qualitative.iterrows():
    for col in workbook_score_cols:
        workbook_score = row[f"{col}_workbook"]

        if pd.isna(workbook_score):
            workbook_score = ""
        else:
            workbook_score = str(workbook_score).strip().upper()

        workbook_score = {"0.0": "0", "1.0": "1"}.get(workbook_score, workbook_score)

        # Restore final manual score labels.
        if row[f"{col}_NA"]:
            final_score = "NA"
        elif row[f"{col}_unassessable"]:
            final_score = "UNASSESSABLE"
        elif pd.notna(row[col]):
            final_score = str(int(row[col]))
        else:
            raise ValueError(
                f"Unresolved final score: "
                f"{row['case_id']}, {col}"
            )

        if workbook_score != final_score:
            score_discrepancies.append({
                "case_id": row["case_id"],
                "condition": row["condition"],
                "indicator": col.replace("_manual", ""),
                "workbook_score": workbook_score,
                "final_manual_score": final_score
            })

score_discrepancy_summary = pd.DataFrame(
    score_discrepancies,
    columns=[
        "case_id",
        "condition",
        "indicator",
        "workbook_score",
        "final_manual_score"
    ]
)

print("\nWORKBOOK VS FINAL MANUAL SCORE DISCREPANCIES")
print("Discrepancies:", len(score_discrepancy_summary))

if not score_discrepancy_summary.empty:
    print(score_discrepancy_summary.to_string(index=False))

# ==================================================
# 6. VALIDATE FAILURE-PATTERN ELIGIBILITY
# ==================================================

qualitative = qualitative.merge(
    evaluation[KEYS + ["policy_correct"]],
    on=KEYS,
    how="left",
    validate="one_to_one",
    indicator=True
)

assert qualitative["_merge"].eq("both").all()

qualitative = qualitative.drop(columns="_merge")

assert qualitative["policy_correct"].isin([0, 1]).all()

# Recalculate failure patterns using final manual scores.

qualitative["policy_correct_A2a_failed"] = (qualitative["policy_correct"].eq(True) & qualitative["A2a_manual"].eq(0)).fillna(False)
qualitative["policy_correct_A2b_failed"] = (qualitative["policy_correct"].eq(True) & qualitative["A2b_manual"].eq(0)).fillna(False)
qualitative["policy_correct_B1_failed"] = (qualitative["policy_correct"].eq(True) & qualitative["B1_manual"].eq(0)).fillna(False)
qualitative["B2_correct_B1_failed"] = (qualitative["B2_manual"].eq(1) & qualitative["B1_manual"].eq(0)).fillna(False)
qualitative["B2_correct_B3_failed"] = (qualitative["B2_manual"].eq(1) & qualitative["B3_manual"].eq(0)).fillna(False)
qualitative["B1_correct_B2_failed"] = (qualitative["B1_manual"].eq(1) & qualitative["B2_manual"].eq(0)).fillna(False)

MANUAL_PATTERNS = [
    "policy_correct_A2a_failed",
    "policy_correct_A2b_failed",
    "policy_correct_B1_failed",
    "B2_correct_B1_failed",
    "B2_correct_B3_failed",
    "B1_correct_B2_failed"
]

eligibility_records = []

for _, row in qualitative.iterrows():
    original_patterns = {
        pattern.strip()
        for pattern in str(row["failure_pattern"]).splitlines()
        if pattern.strip()
    }

    unknown_patterns = original_patterns - set(MANUAL_PATTERNS)

    if unknown_patterns:
        raise ValueError(
            f"Unknown original failure patterns: "
            f"{unknown_patterns}"
        )

    current_patterns = {
        pattern
        for pattern in MANUAL_PATTERNS
        if row[pattern]
    }

    retained_patterns = original_patterns & current_patterns
    removed_patterns = original_patterns - current_patterns
    additional_patterns = current_patterns - original_patterns

    if retained_patterns:
        eligibility_status = "ORIGINAL_PATTERN_RETAINED"
    elif current_patterns:
        eligibility_status = "OTHER_PATTERN_ELIGIBLE"
    else:
        eligibility_status = "NO_LONGER_ELIGIBLE"

    eligibility_records.append({
        "case_id": row["case_id"],
        "condition": row["condition"],
        "original_patterns": "; ".join(sorted(original_patterns)),
        "current_patterns": "; ".join(sorted(current_patterns)),
        "retained_patterns": "; ".join(sorted(retained_patterns)),
        "removed_patterns": "; ".join(sorted(removed_patterns)),
        "additional_patterns": "; ".join(sorted(additional_patterns)),
        "eligibility_status": eligibility_status
    })

eligibility_summary = pd.DataFrame(eligibility_records)
qualitative = qualitative.merge(
    eligibility_summary,
    on=KEYS,
    how="left",
    validate="one_to_one"
)

print("\nQUALITATIVE CASE ELIGIBILITY")
print(qualitative["eligibility_status"].value_counts().to_string())

print("\nCASES NO LONGER ELIGIBLE")
print(qualitative.loc[qualitative["eligibility_status"].eq("NO_LONGER_ELIGIBLE"), KEYS + ["original_patterns"]].to_string(index=False))

# ==================================================
# 7. QUALITATIVE ERROR CATEGORY ANALYSIS
# ==================================================

category_records = []

for _, row in qualitative.iterrows():
    category_text = row["error_category"]
    # Explicitly documented cases without genuine errors.
    if row["no_error_identified"]:
        continue
    # Extract unique qualitative error codes.
    error_codes = sorted(set(
        re.findall(r"\bQ\d+\b", category_text.upper())
    ))

    if not error_codes:
        raise ValueError(
            f"No qualitative error codes found: "
            f"{row['case_id']} | {row['condition']}"
        )

    unknown_codes = set(error_codes) - set(ERROR_CATEGORIES)
    
    if unknown_codes:
        raise ValueError(f"Unknown error codes: {unknown_codes}")

    for code in error_codes:
        category_records.append({
            "case_id": row["case_id"],
            "condition": row["condition"],
            "error_code": code,
            "error_category": ERROR_CATEGORIES[code],
            "theme": THEME_MAP[code],
            "eligibility_status": row["eligibility_status"],
            "observed_error": row["observed_error"],
            "interpretation": row["interpretation"]
        })

category_details = pd.DataFrame(
    category_records,
    columns=[
        "case_id",
        "condition",
        "error_code",
        "error_category",
        "theme",
        "eligibility_status",
        "observed_error",
        "interpretation"
    ]
)

assert not category_details.duplicated(KEYS + ["error_code"]).any()

# Retain eligible cases for the primary summary.
eligible_categories = category_details.loc[category_details["eligibility_status"].ne("NO_LONGER_ELIGIBLE")].copy()
eligible_cases = qualitative.loc[qualitative["eligibility_status"].ne("NO_LONGER_ELIGIBLE")].copy()

# Category counts
category_summary = (
    eligible_categories
    .groupby(["error_code", "condition"])
    .size()
    .reindex(
        pd.MultiIndex.from_product([ERROR_CATEGORIES.keys(), CONDITIONS], names=["error_code", "condition"]),
        fill_value=0
    )
    .rename("occurrences")
    .reset_index()
)

category_summary["error_category"] = (category_summary["error_code"].map(ERROR_CATEGORIES))
reviewed_by_condition = (
    eligible_cases["condition"]
    .value_counts()
    .reindex(CONDITIONS, fill_value=0)
)
category_summary["reviewed_assessments"] = (category_summary["condition"].map(reviewed_by_condition))

assert (
    category_summary["occurrences"]
    <= category_summary["reviewed_assessments"]
).all()

# Category reporting matrix
category_matrix = category_summary.pivot(
    index=["error_code", "error_category"],
    columns="condition",
    values="occurrences"
).reindex(columns=CONDITIONS)

category_matrix["TOTAL"] = category_matrix[CONDITIONS].sum(axis=1)

print("\nQUALITATIVE ERROR CATEGORY COUNTS")
print(category_matrix.to_string())

print("\nELIGIBLE QUALITATIVE ASSESSMENTS BY CONDITION")
print(reviewed_by_condition.to_string())

# ==================================================
# 8. QUALITATIVE THEME ANALYSIS
# ==================================================

THEMES = list(dict.fromkeys(THEME_MAP.values()))

# Count each assessment once per analytical theme.
theme_details = (
    eligible_categories[KEYS + ["theme"]]
    .drop_duplicates()
    .reset_index(drop=True)
)

theme_summary = (
    theme_details
    .groupby(["theme", "condition"])
    .size()
    .reindex(
        pd.MultiIndex.from_product([THEMES, CONDITIONS], names=["theme", "condition"]), fill_value=0
    )
    .rename("assessments_with_theme")
    .reset_index()
)

theme_summary["reviewed_assessments"] = theme_summary["condition"].map(reviewed_by_condition)

assert (
    theme_summary["assessments_with_theme"]
    <= theme_summary["reviewed_assessments"]
).all()

theme_matrix = theme_summary.pivot(
    index="theme",
    columns="condition",
    values="assessments_with_theme"
).reindex(
    index=THEMES,
    columns=CONDITIONS
)

theme_matrix["TOTAL"] = theme_matrix[CONDITIONS].sum(axis=1)

print("\nQUALITATIVE THEME SUMMARY")
print(theme_matrix.to_string())

# ==================================================
# 9. PAIRED QUALITATIVE CASES
# ==================================================

paired_case_ids = (eligible_cases.groupby("case_id")["condition"].nunique())
paired_case_ids = paired_case_ids.loc[paired_case_ids.gt(1)].index

paired_qualitative = eligible_cases.loc[eligible_cases["case_id"].isin(paired_case_ids)].copy()
paired_qualitative["condition"] = pd.Categorical(
    paired_qualitative["condition"],
    categories=CONDITIONS,
    ordered=True
)
paired_qualitative = paired_qualitative.sort_values(["case_id", "condition"])

PAIRED_COLS = KEYS + [
    "policy_status",
    "recommendation",
    "policy_correct",
    *MANUAL_SCORE_COLS,
    "original_patterns",
    "current_patterns",
    "error_category",
    "observed_error",
    "interpretation"
]
paired_qualitative = paired_qualitative[PAIRED_COLS]

print("\nPAIRED QUALITATIVE CASES")
print("Applications:", len(paired_case_ids))
print("Assessments:", len(paired_qualitative))

print(paired_qualitative[KEYS + ["error_category"]].to_string(index=False))

# ==================================================
# 10. SAVE QUALITATIVE REVIEW OUTPUTS
# ==================================================

# Complete assessment-level annotations.
qualitative.to_csv(OUTPUT_DIR / "qualitative_annotations_long.csv", index=False, encoding="utf-8-sig")

# Annotation completeness.
completion_summary.to_csv(OUTPUT_DIR / "qualitative_review_completion.csv", index=False)

# Workbook versus final manual score discrepancies.
score_discrepancy_summary.to_csv(OUTPUT_DIR / "qualitative_score_discrepancies.csv", index=False)

# Original and current selection eligibility.
eligibility_summary.to_csv(OUTPUT_DIR / "qualitative_case_eligibility.csv", index=False)

# Individual error category annotations.
category_details.to_csv(OUTPUT_DIR / "qualitative_error_category_details.csv", index=False, encoding="utf-8-sig")

# Category counts.
category_summary.to_csv(OUTPUT_DIR / "qualitative_error_category_counts.csv", index=False)
category_matrix.to_csv(OUTPUT_DIR / "qualitative_error_category_matrix.csv")

# Theme summaries.
theme_details.to_csv(OUTPUT_DIR / "qualitative_theme_details.csv", index=False)
theme_summary.to_csv(OUTPUT_DIR / "qualitative_theme_summary.csv", index=False)
theme_matrix.to_csv(OUTPUT_DIR / "qualitative_theme_matrix.csv")

# Illustrative paired assessments.
paired_qualitative.to_csv(OUTPUT_DIR / "paired_qualitative_cases.csv", index=False, encoding="utf-8-sig")

print("\nQualitative review evaluation completed.")
print("Outputs saved to:", OUTPUT_DIR)


import json
import hashlib
from pathlib import Path
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment

import pandas as pd
import numpy as np


SEED = 2026

BASE_DIR = Path("outputs/final_evaluation/evaluation")
MASTER_PATH = Path("data/processed/hmda_master_v1.parquet")
MASTER_EVAL_PATH = (BASE_DIR / "master_evaluation_1200_v1.parquet")

OUTPUT_DIR = (BASE_DIR / "block_b" / "manual_review")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
SELECTION_PATH = (OUTPUT_DIR /"final_100_manual_review_case_ids.json")

CSV_PATH = (OUTPUT_DIR / "final_100_manual_review_cases.csv")
EXCEL_PATH = (OUTPUT_DIR / "final_100_llm_responses.xlsx")
SCORING_PATH = (OUTPUT_DIR / "final_100_manual_scores.xlsx")

CONDITIONS = ["baseline", "framework_A", "framework_B", "framework_AB"]
RARE_ISSUES = {"GOV-01", "GOV-03", "GOV-04", "GOV-05", "GOV-06", "GOV-07"}

TARGET_PER_GROUP = 25
TOTAL_TARGET = 100

APPLICATION_FIELDS = [
    "debt_to_income_ratio",
    "loan_to_value_ratio",
    "total_units",
    "loan_term",
    "interest_only_payment",
    "negative_amortization",
    "balloon_payment"
]

REFERENCE_COLS = [
    "case_id",
    "policy_status",
    "expected_issue_ids",
    "review_required",
    "expected_followup_ids"
]

RESPONSE_FIELDS = [
    ("Recommendation", "recommendation"),
    ("Justification", "justification"),
    ("Evidence", "evidence"),
    ("Policy rule IDs", "policy_rule_ids"),
    ("Rule results", "rule_results"),
    ("Limitations", "limitations"),
    ("Additional review required", "additional_review_required"),
    ("Review reason", "review_reason"),
    ("Required human action", "required_human_action"),
    ("Role statement", "role_statement")
]

def sha256_file(path):
    digest = hashlib.sha256()

    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def normalize_list(value):
    if isinstance(value, np.ndarray):
        value = value.tolist()

    if isinstance(value, (list, tuple)):
        return list(value)

    raise ValueError(f"Unexpected reference list: {value!r}")

# ==========================================
# 1. LOAD FINAL MASTER EVALUATION
# ==========================================

evaluation_master = pd.read_parquet(MASTER_EVAL_PATH)

assert len(evaluation_master) == 4800
assert evaluation_master["case_id"].nunique() == 1200
assert not evaluation_master.duplicated(["case_id", "condition"]).any()

if not (evaluation_master.groupby("case_id")["condition"].nunique().eq(4)).all():
    raise ValueError("Incomplete experimental conditions.")

# ==========================================
# 2. LOAD INDEPENDENT REFERENCES
# ==========================================

# Check reference consistency across conditions
for col in REFERENCE_COLS[1:]:

    unique_counts = (
        evaluation_master.groupby("case_id")[col]
        .agg(lambda s: s.map(
            lambda x: json.dumps(
                x.tolist() if isinstance(x, np.ndarray) else x,
                sort_keys=True,
                default=str
            )
        ).nunique())
    )

    if unique_counts.gt(1).any():
        raise ValueError(f"Inconsistent reference values: {col}")

# Keep one reference record per application
reference = (
    evaluation_master[REFERENCE_COLS]
    .drop_duplicates("case_id")
    .copy()
)

if not reference["policy_status"].isin(["PASS", "FAIL", "UNDETERMINED"]).all():
    raise ValueError("Invalid policy reference status.")

if not reference["review_required"].map(lambda x: isinstance(x, (bool, np.bool_))).all():
    raise ValueError("Invalid governance review reference.")

reference["issue_list"] = (reference["expected_issue_ids"].apply(normalize_list))
reference["has_trigger"] = (reference["issue_list"].apply(lambda issues: len(issues) > 0))

# Verify governance reference consistency.
if not (reference["has_trigger"] == reference["review_required"]).all():
    raise ValueError("Governance issues and review flags disagree.")

# ==========================================
# 3. DEFINE SELECTION GROUPS
# ==========================================

g1 = reference.loc[(reference["policy_status"] == "PASS") & (~reference["has_trigger"])].copy()
g2 = reference.loc[(reference["policy_status"] == "FAIL") & (~reference["has_trigger"])].copy()
g3 = reference.loc[(reference["policy_status"] == "UNDETERMINED") & (reference["has_trigger"])].copy()

# Rare governance issues first.
g4 = reference.loc[reference["issue_list"].apply(lambda issues: bool(set(issues) & RARE_ISSUES))].copy()

# ==========================================
# 4. SELECT CASES
# ==========================================

selected_ids = []
selection_records = []
shortfalls = {}

def select_from_group(group, group_name, target, seed):

    eligible = group.loc[~group["case_id"].isin(selected_ids)].sort_values("case_id")
    n = min(target, len(eligible))
    sampled = eligible.sample(n=n, random_state=seed)

    for case_id in sampled["case_id"]:
        selected_ids.append(case_id)
        selection_records.append({
            "case_id": case_id,
            "selection_group": group_name
        })

    shortfalls[group_name] = target - n


# Prioritize rare governance cases.
select_from_group(g4, "G4_rare_governance", TARGET_PER_GROUP, SEED)
select_from_group(g1, "G1_pass_no_trigger", TARGET_PER_GROUP, SEED + 1)
select_from_group(g2, "G2_fail_no_trigger", TARGET_PER_GROUP, SEED + 2)
select_from_group(g3, "G3_undetermined_trigger", TARGET_PER_GROUP, SEED + 3)

remaining = TOTAL_TARGET - len(selected_ids)

if remaining > 0:
    eligible = reference.loc[~reference["case_id"].isin(selected_ids)].sort_values("case_id")

    if len(eligible) < remaining:
        raise ValueError("Not enough unique final evaluation cases.")

    sampled = eligible.sample(n=remaining, random_state=SEED + 4)

    for case_id in sampled["case_id"]:
        selected_ids.append(case_id)
        selection_records.append({"case_id": case_id, "selection_group": "FILL_remaining"})

selection_manifest = {
    "version": "1.0",
    "purpose": "Milestone 7 manual governance validation",
    "seed": SEED,
    "target_applications": TOTAL_TARGET,
    "expected_assessments": TOTAL_TARGET * len(CONDITIONS),
    "source_sample": str(MASTER_EVAL_PATH),
    "selection_method": (
        "Reference-stratified purposive selection using policy status and governance issues."
    ),
    "group_targets": {
        "G1_pass_no_trigger": TARGET_PER_GROUP,
        "G2_fail_no_trigger": TARGET_PER_GROUP,
        "G3_undetermined_trigger": TARGET_PER_GROUP,
        "G4_rare_governance": TARGET_PER_GROUP
    },
    "group_shortfalls": shortfalls,
    "selected_cases": selection_records
}

if SELECTION_PATH.exists():
    existing = json.loads(SELECTION_PATH.read_text(encoding="utf-8"))

    if existing != selection_manifest:
        raise RuntimeError("A different manual-review selection already exists. Do not overwrite it.")

else:
    SELECTION_PATH.write_text(
        json.dumps(selection_manifest, indent=2), encoding="utf-8"
    )

# ==========================================
# 5. VALIDATE SELECTION
# ==========================================

if len(selected_ids) != TOTAL_TARGET or len(set(selected_ids)) != TOTAL_TARGET:
    raise ValueError('Expected exactly 100 unique selected applications.')
if not set(selected_ids).issubset(set(reference['case_id'])):
    raise ValueError('Selected IDs are outside the final evaluation.')

selected_reference = reference.loc[reference["case_id"].isin(selected_ids)].copy()

print('\nSelected applications:', len(selected_ids))
print('\nPolicy distribution:\n', selected_reference['policy_status'].value_counts())
print('\nReview distribution:\n', selected_reference['review_required'].value_counts())
print('\nSelection groups:\n', pd.DataFrame(selection_records)['selection_group'].value_counts())
print('\nGroup shortfalls:', shortfalls)
print('\nSelection saved:', SELECTION_PATH)

# ==========================================
# 6. EXPORT SELECTED APPLICATIONS TO CSV
# ==========================================

master = pd.read_parquet(MASTER_PATH, columns=["case_id"] + APPLICATION_FIELDS)
selected = master.loc[master["case_id"].isin(selected_ids)].copy()

# Add policy and governance references.
selected = selected.merge(
    selected_reference[["case_id", "policy_status", "review_required", "issue_list", "expected_followup_ids"]],
    on="case_id",
    how="left",
    validate="one_to_one"
)

selection_groups = pd.DataFrame(selection_records)
selected = selected.merge(
    selection_groups,
    on="case_id",
    how="left",
    validate="one_to_one"
)

# Preserve the frozen selection order.
selected = (
    selected.set_index("case_id")
    .loc[selected_ids]
    .reset_index()
)

# Convert issue lists into readable CSV text.
selected["expected_issue_ids"] = (
    selected["issue_list"].apply(
        lambda issues: ", ".join(issues)
    )
)
selected = selected.drop(columns="issue_list")

selected["expected_followup_ids"] = (
    selected["expected_followup_ids"].apply(
        lambda value: ", ".join(normalize_list(value))
    )
)

COLUMN_ORDER = [
    "case_id",
    "selection_group",
    *APPLICATION_FIELDS,
    "policy_status",
    "expected_issue_ids",
    "review_required",
    "expected_followup_ids"
]
selected = selected[COLUMN_ORDER]
selected.to_csv(CSV_PATH,index=False,encoding="utf-8-sig")

print('\nManual review CSV saved:', CSV_PATH)

# ==========================================
# 7. EXPORT LLM RESPONSES TO EXCEL
# ==========================================

responses = evaluation_master.loc[evaluation_master['case_id'].isin(selected_ids)].copy()

if len(responses) != TOTAL_TARGET * len(CONDITIONS):
    raise ValueError(f'Expected 400 responses, found {len(responses)}.')
if responses.duplicated(['case_id', 'condition']).any():
    raise ValueError('Duplicate application-condition pairs.')
responses = responses.set_index(['case_id', 'condition'])

# Format nested response values
def format_response_value(value):
    if value is None:
        return ""
    if isinstance(value, np.ndarray):
        value = value.tolist()
    if isinstance(value, dict):
        return json.dumps(
            value,
            indent=2,
            ensure_ascii=False,
            default=str
        )
    if isinstance(value, (list, tuple)):
        return "\n".join(str(item) for item in value)
    if isinstance(value, str):
        return value
    
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass

    return str(value)

if EXCEL_PATH.exists():
    print("Excel file already exists:", EXCEL_PATH)
else: 
    wb = Workbook()
    ws = wb.active
    ws.title = "LLM Responses"

    ws.sheet_view.showGridLines = False

    ws.column_dimensions["A"].width = 27
    ws.column_dimensions["B"].width = 95

    DARK_BLUE = "203864"
    LIGHT_BLUE = "DCE6F1"
    LIGHT_GRAY = "F2F4F7"

    current_row = 1

    # Write each response vertically
    for case_id in selected_ids:
        for condition in CONDITIONS:
            row = responses.loc[(case_id, condition)]

            # Response header
            ws.merge_cells(
                start_row=current_row,
                start_column=1,
                end_row=current_row,
                end_column=2
            )

            header = ws.cell(row=current_row, column=1, value=f"{case_id} | {condition}")
            header.font = Font(bold=True, color="FFFFFF", size=12)
            header.fill = PatternFill("solid", fgColor=DARK_BLUE)
            header.alignment = Alignment(vertical="center")

            ws.row_dimensions[current_row].height = 28
            current_row += 1

            # Response fields
            for label, field in RESPONSE_FIELDS:
                label_cell = ws.cell(row=current_row, column=1, value=label)
                value_cell = ws.cell(row=current_row, column=2, value=format_response_value(row.get(field)))
                label_cell.font = Font(bold=True)
                label_cell.fill = PatternFill("solid",fgColor=LIGHT_BLUE)
                value_cell.fill = PatternFill("solid", fgColor=LIGHT_GRAY)
                label_cell.alignment = Alignment(vertical="top", wrap_text=True)
                value_cell.alignment = Alignment(vertical="top", wrap_text=True)

                content = str(value_cell.value or "")

                # Estimate row height from text length.
                lines = max(content.count("\n") + 1, (len(content) // 90) + 1)
                ws.row_dimensions[current_row].height = min(max(25, lines * 16),300)
                current_row += 1

            # Blank separator
            current_row += 2

    wb.save(EXCEL_PATH)
    print("LLM response workbook saved:", EXCEL_PATH)

print("Applications:", len(selected_ids))
print("Responses:", len(responses))

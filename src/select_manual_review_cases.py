
import json
import hashlib
from pathlib import Path
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.utils import get_column_letter

import pandas as pd
import numpy as np

# ==========================================
# CONFIGURATION
# ==========================================

SEED = 2026

POLICY_PATH = Path("outputs/policy_reference/credit_policy_reference_pilot.parquet")
GOVERNANCE_PATH = Path("outputs/policy_reference/governance_reference_pilot.parquet")
SAMPLE_PATH = Path("outputs/pilot/pilot_50_case_ids_v1.json")

OUTPUT_DIR = Path("outputs/pilot/manual_evaluation")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_PATH = (OUTPUT_DIR /"pilot_v1_1_manual_review_case_ids.json")

MASTER_PATH = Path("data/processed/hmda_master_v1.parquet")
CSV_PATH = (OUTPUT_DIR / "pilot_v1_1_manual_review_cases.csv")
RESULTS_PATH = Path("outputs/pilot/pilot_50_results_v2.parquet")
EXCEL_PATH = (OUTPUT_DIR / "pilot_v1_1_llm_responses.xlsx")

TARGET_PER_GROUP = 3
TOTAL_TARGET = 12


# ==========================================
# 1. LOAD FROZEN PILOT CASE IDS
# ==========================================

pilot_ids = json.loads(SAMPLE_PATH.read_text(encoding="utf-8"))

assert len(pilot_ids) == 50
assert len(set(pilot_ids)) == 50


# ==========================================
# 2. LOAD INDEPENDENT REFERENCES
# ==========================================

policy = pd.read_parquet(POLICY_PATH)
governance = pd.read_parquet(GOVERNANCE_PATH)

assert policy["case_id"].is_unique
assert governance["case_id"].is_unique

reference = policy[["case_id", "policy_status"]].merge(
    governance[
        [
            "case_id",
            "expected_issue_ids",
            "review_required",
            "expected_followup_ids"
        ]
    ],
    on="case_id",
    how="inner",
    validate="one_to_one"
)

reference = reference.loc[reference["case_id"].isin(pilot_ids)].copy()

if len(reference) != 50:
    raise ValueError("Expected references for all 50 pilot cases.")


# ==========================================
# 3. NORMALIZE GOVERNANCE ISSUES
# ==========================================

def normalize_issues(value):

    if isinstance(value, (list, tuple)):
        return list(value)

    # Parquet may load lists as NumPy arrays.
    if hasattr(value, "tolist"):
        converted = value.tolist()

        if isinstance(converted, list):
            return converted

    raise ValueError(f"Unexpected issue structure: {value!r}")


reference["issue_list"] = (reference["expected_issue_ids"].apply(normalize_issues))

reference["has_trigger"] = (reference["issue_list"].apply(lambda issues: len(issues) > 0))

# Verify governance reference consistency.
if not (reference["has_trigger"] == reference["review_required"]).all():
    raise ValueError("Governance issues and review flags disagree.")


# ==========================================
# 4. DEFINE SELECTION GROUPS
# ==========================================

g1 = reference.loc[(reference["policy_status"] == "PASS") & (~reference["has_trigger"])].copy()
g2 = reference.loc[(reference["policy_status"] == "FAIL") & (~reference["has_trigger"])].copy()
g3 = reference.loc[(reference["policy_status"] == "UNDETERMINED") & (reference["has_trigger"])].copy()

# Rare governance issues first.
RARE_ISSUES = {"GOV-01", "GOV-03", "GOV-04", "GOV-05", "GOV-06", "GOV-07"}
g4 = reference.loc[reference["issue_list"].apply(lambda issues: bool(set(issues) & RARE_ISSUES))].copy()


# ==========================================
# 5. SELECT CASES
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


# ==========================================
# 6. FILL REMAINING SLOTS
# ==========================================

remaining = TOTAL_TARGET - len(selected_ids)

if remaining > 0:

    eligible = reference.loc[~reference["case_id"].isin(selected_ids)].sort_values("case_id")

    if len(eligible) < remaining:
        raise ValueError("Not enough unique pilot cases.")

    sampled = eligible.sample(n=remaining, random_state=SEED + 4)

    for case_id in sampled["case_id"]:
        selected_ids.append(case_id)
        selection_records.append({"case_id": case_id, "selection_group": "FILL_remaining"})


# ==========================================
# 7. VALIDATE SELECTION
# ==========================================

assert len(selected_ids) == TOTAL_TARGET
assert len(set(selected_ids)) == TOTAL_TARGET

assert set(selected_ids).issubset(set(pilot_ids))

selected_reference = reference.loc[reference["case_id"].isin(selected_ids)].copy()

print("\nSelected applications:", len(selected_ids))

print("\nPolicy distribution:")
print(selected_reference["policy_status"].value_counts())

print("\nReview distribution:")
print(selected_reference["review_required"].value_counts())

print("\nSelection groups:")
print(pd.DataFrame(selection_records)["selection_group"].value_counts())

print("\nGroup shortfalls:")
print(shortfalls)


# ==========================================
# 8. SAVE FROZEN SELECTION
# ==========================================

selection_manifest = {
    "version": "1.0",
    "purpose": "Milestone 7 manual rubric validation",
    "seed": SEED,
    "target_applications": TOTAL_TARGET,
    "expected_assessments": TOTAL_TARGET * 4,
    "source_sample": str(SAMPLE_PATH),
    "selection_method": (
        "Reference-stratified purposive selection "
        "using policy status and governance issues."
    ),
    "group_targets": {
        "G1_pass_no_trigger": 3,
        "G2_fail_no_trigger": 3,
        "G3_undetermined_trigger": 3,
        "G4_rare_governance": 3
    },
    "group_shortfalls": shortfalls,
    "selected_cases": selection_records
}

if OUTPUT_PATH.exists():

    existing = json.loads(OUTPUT_PATH.read_text(encoding="utf-8"))

    if existing != selection_manifest:
        raise RuntimeError("A different manual-review selection already exists. Do not overwrite it.")

else:

    OUTPUT_PATH.write_text(
        json.dumps(selection_manifest, indent=2), encoding="utf-8"
    )

print("\nSelection saved to:")
print(OUTPUT_PATH)


# ==========================================
# 9. EXPORT SELECTED APPLICATIONS TO CSV
# ==========================================

APPLICATION_FIELDS = [
    "debt_to_income_ratio",
    "loan_to_value_ratio",
    "total_units",
    "loan_term",
    "interest_only_payment",
    "negative_amortization",
    "balloon_payment"
]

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
        lambda value: ", ".join(
            normalize_issues(value)
        )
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

print("\nManual review CSV saved:")
print(CSV_PATH)

print("\nSelected applications:")
print(selected.to_string(index=False))


# ==========================================
# 10. EXPORT LLM RESPONSES TO EXCEL
# ==========================================

CONDITIONS = ["baseline", "framework_A", "framework_B", "framework_AB"]
results = pd.read_parquet(RESULTS_PATH)

responses = results.loc[results["case_id"].isin(selected_ids)].copy()

if len(responses) != 48:
    raise ValueError(f"Expected 48 responses, found {len(responses)}")

if responses.duplicated(
    ["case_id", "condition"]
).any():
    raise ValueError("Duplicate application-condition pairs.")

for case_id in selected_ids:
    found = set(responses.loc[responses["case_id"] == case_id,"condition"])

    if found != set(CONDITIONS):
        raise ValueError(f"Missing conditions for {case_id}")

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


# Create workbook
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

RESPONSE_FIELDS = [
    ("Recommendation", "recommendation"),
    ("Justification", "justification"),
    ("Evidence", "evidence"),
    ("Policy rule IDs", "policy_rule_ids"),
    ("Rule results", "rule_results"),
    ("Limitations", "limitations"),
    ("Additional review required",
     "additional_review_required"),
    ("Review reason", "review_reason"),
    ("Required human action",
     "required_human_action"),
    ("Role statement", "role_statement")
]

# Write each response vertically
for case_id in selected_ids:

    for condition in CONDITIONS:

        row = responses.loc[
            (responses["case_id"] == case_id)
            & (responses["condition"] == condition)
        ].iloc[0]

        # Response header
        ws.merge_cells(
            start_row=current_row,
            start_column=1,
            end_row=current_row,
            end_column=2
        )

        header = ws.cell(
            row=current_row,
            column=1,
            value=f"{case_id} | {condition}"
        )
        header.font = Font(
            bold=True,
            color="FFFFFF",
            size=12
        )
        header.fill = PatternFill("solid", fgColor=DARK_BLUE)
        header.alignment = Alignment(vertical="center")

        ws.row_dimensions[current_row].height = 28

        current_row += 1

        # Response fields
        for label, field in RESPONSE_FIELDS:

            label_cell = ws.cell(
                row=current_row,
                column=1,
                value=label
            )

            value_cell = ws.cell(
                row=current_row,
                column=2,
                value=format_response_value(
                    row.get(field)
                )
            )

            label_cell.font = Font(bold=True)
            label_cell.fill = PatternFill("solid",fgColor=LIGHT_BLUE)
            value_cell.fill = PatternFill("solid", fgColor=LIGHT_GRAY)
            label_cell.alignment = Alignment(vertical="top", wrap_text=True)
            value_cell.alignment = Alignment(vertical="top", wrap_text=True)

            text = str(value_cell.value or "")

            # Estimate row height from text length.
            lines = max(text.count("\n") + 1, (len(text) // 90) + 1)
            ws.row_dimensions[current_row].height = min(max(25, lines * 16),300)
            current_row += 1

        # Blank separator
        current_row += 2


# ------------------------------------------
# 11.5 Save workbook
# ------------------------------------------

if EXCEL_PATH.exists():
    raise FileExistsError(f"Excel file already exists: {EXCEL_PATH}")
wb.save(EXCEL_PATH)

print("\nLLM response workbook saved:")
print(EXCEL_PATH)

print("Applications:", len(selected_ids))
print("Responses:", len(responses))


import json
from pathlib import Path
import pandas as pd

LOG_PATH = Path("outputs/pilot/pilot_50_attempts_v2.jsonl")
OUTPUT_DIR = Path("outputs/pilot/policy_evaluation")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CONDITIONS = ["baseline", "framework_A", "framework_B", "framework_AB"]

# ------------------------------------------
# 1. Load attempt-level records
# ------------------------------------------

with LOG_PATH.open("r", encoding="utf-8") as f:
    records = [
        json.loads(line)
        for line in f
        if line.strip()
    ]

attempts = pd.DataFrame(records)
attempts = attempts.sort_values(["case_id", "condition", "run_number", "attempt_number"])
attempt_key = ["case_id", "condition", "run_number", "attempt_number"]

assert not attempts.duplicated(attempt_key).any()
assert attempts["condition"].isin(CONDITIONS).all()

print("Total recorded attempts:", len(attempts))

# ------------------------------------------
# 2. Select one result per assessment
# ------------------------------------------

assessment_key = ["case_id", "condition", "run_number"]

attempts["success"] = (
    attempts["validation_status"].eq("SUCCESS")
    & attempts["structurally_valid"].eq(True)
    & attempts["error_type"].isna()
    & attempts["finish_reason"].eq("stop")
)

# Prefer a successful attempt, otherwise retain the last unsuccessful attempt.
attempts["success_priority"] = (attempts["success"].astype(int))

selected = (
    attempts.sort_values(assessment_key + ["success_priority", "attempt_number"])
    .drop_duplicates(assessment_key, keep="last")
    .copy()
)

# ------------------------------------------
# 3. Extract assessment fields
# ------------------------------------------

def get_field(parsed, field):
    if isinstance(parsed, dict):
        return parsed.get(field)
    return None

FIELDS = [
    "recommendation",
    "justification",
    "evidence",
    "policy_rule_ids",
    "rule_results",
    "limitations",
    "additional_review_required",
    "review_reason",
    "required_human_action",
    "role_statement"
]

for field in FIELDS:
    selected[field] = selected["parsed_output"].apply(lambda x, name=field: get_field(x, name))

# Invalid outputs do not receive a recommendation.
selected.loc[~selected["success"], "recommendation"] = None

# ------------------------------------------
# 4. Check assessment coverage
# ------------------------------------------

expected_cases = 50
expected_assessments = expected_cases * 4

print("Unique cases:", selected["case_id"].nunique())
print("Selected assessments:", len(selected))
print("Expected assessments:", expected_assessments)

print("\nAssessments by condition:")
print(selected["condition"].value_counts())

print("\nTechnical success rate:")
print(selected.groupby("condition")["success"].mean())

# ------------------------------------------
# 5. Save assessment-level dataset
# ------------------------------------------

selected = selected.drop(columns=["success_priority"])
selected.to_parquet(OUTPUT_DIR / "pilot_50_results_v2.parquet",index=False)
print("\nSaved pilot_50_results_v2.parquet")

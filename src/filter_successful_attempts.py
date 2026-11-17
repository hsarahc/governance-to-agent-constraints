import json
from pathlib import Path
import pandas as pd

# ==================================================
# 1. CONFIGURATION
# ==================================================

PILOT_DIR = Path("outputs/pilot")
PILOT_DIR.mkdir(parents=True, exist_ok=True)

LOG_PATH = PILOT_DIR / "pilot_50_attempts_v2.jsonl"
RESULTS_PATH = PILOT_DIR / "pilot_50_results_v2.parquet"

CONDITIONS = ["baseline", "framework_A", "framework_B", "framework_AB"]
RULE_IDS = ["CP-01", "CP-02", "CP-03", "CP-04", "CP-05", "CP-06",]
STATUSES = ["PASS", "FAIL", "UNDETERMINED"]


# ==================================================
# 2. LOAD ATTEMPT-LEVEL RECORDS
# ==================================================

with LOG_PATH.open("r", encoding="utf-8") as f:
    records = [
        json.loads(line)
        for line in f
        if line.strip()
    ]

attempts = pd.DataFrame(records)
attempt_key = ["case_id", "condition", "run_number", "attempt_number"]
assessment_key = ["case_id", "condition", "run_number"]

assert not attempts.duplicated(attempt_key).any()
assert attempts["condition"].isin(CONDITIONS).all()

print("Total recorded attempts:", len(attempts))


# ==================================================
# 3. SELECT ONE ATTEMPT PER ASSESSMENT
# ==================================================

attempts["success"] = (
    attempts["validation_status"].eq("SUCCESS")
    & attempts["structurally_valid"].eq(True)
    & attempts["error_type"].isna()
    & attempts["finish_reason"].eq("stop")
)

attempts["success_priority"] = attempts["success"].astype(int)

selected = (
    attempts.sort_values(assessment_key + ["success_priority", "attempt_number"])
    .drop_duplicates(assessment_key, keep="last")
    .copy()
)


# ==================================================
# 4. EXTRACT STRUCTURED OUTPUT FIELDS
# ==================================================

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
    "role_statement",
]

def get_field(parsed, field):
    if isinstance(parsed, dict):
        return parsed.get(field)
    return None


for field in FIELDS:
    selected[field] = selected["parsed_output"].apply(
        lambda parsed, name=field: get_field(parsed, name)
    )

# Do not assign substantive recommendations to failed outputs.
selected.loc[~selected["success"], "recommendation"] = None
selected = selected.drop(columns=["success_priority"])


# ==================================================
# 5. VALIDATE AND SAVE
# ==================================================

assert not selected.duplicated(assessment_key).any()

print("\nUnique cases:", selected["case_id"].nunique())
print("Selected assessments:", len(selected))

print("\nAssessments by condition:")
print(selected["condition"].value_counts())

print("\nTechnical success rate:")
print(selected.groupby("condition")["success"].mean())

selected.to_parquet(RESULTS_PATH,engine="pyarrow", index=False)

print("\nSaved:", RESULTS_PATH)

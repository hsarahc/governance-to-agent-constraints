
from pathlib import Path
import json

import pandas as pd


BASE_DIR = Path("outputs/final_evaluation")
MASTER_PATH = Path("data/processed/hmda_master_v1.parquet")

POLICY_PATH = Path("outputs/policy_reference/credit_policy_reference_final.parquet")
GOVERNANCE_PATH = Path("outputs/policy_reference/governance_reference_final.parquet")

ORIGINAL_IDS_PATH = (BASE_DIR / "final_1000_case_ids_v1.json")
EXTENSION_IDS_PATH = (BASE_DIR / "final_extension_200_case_ids_v1.json")

ATTEMPT_PATHS = {
    "original": (BASE_DIR / "final_1000_attempts_v1.jsonl"),
    "extension": (BASE_DIR / "final_extension_200_attempts_v1.jsonl")
}

OUTPUT_DIR = BASE_DIR / "evaluation"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CONDITIONS = ["baseline", "framework_A", "framework_B", "framework_AB"]
KEY_COLS = ["case_id", "condition"]


# ==================================================
# 1. LOAD FROZEN APPLICATION SELECTIONS
# ==================================================

# Remove if no error pops up
def load_ids(path, expected_count):

    ids = json.loads(
        path.read_text(encoding="utf-8")
    )

    if len(ids) != expected_count:
        raise ValueError(
            f"{path}: expected {expected_count} IDs, "
            f"found {len(ids)}."
        )

    if len(set(ids)) != expected_count:
        raise ValueError(f"Duplicate case IDs in {path}")

    return ids


original_ids = load_ids(ORIGINAL_IDS_PATH, 1000)
extension_ids = load_ids(EXTENSION_IDS_PATH, 200)

if not set(original_ids).isdisjoint(extension_ids):
    raise ValueError("Original and extension samples overlap.")

selection = pd.DataFrame({
    "case_id": original_ids + extension_ids,
    "batch": (["original"] * 1000 + ["extension"] * 200)
})

assert len(selection) == 1200
print("Selected applications:", len(selection))


# ==================================================
# 2. CREATE ALL EXPECTED ASSESSMENT PAIRS
# ==================================================

# This ensures missing assessments remain visible.

expected = selection.merge(
    pd.DataFrame({"condition": CONDITIONS}),
    how="cross"
)

assert len(expected) == 4800

assert not expected.duplicated(
    KEY_COLS
).any()


# ==================================================
# 3. LOAD RAW ATTEMPT LOGS
# ==================================================

def load_jsonl(path, batch):

    records = []

    with path.open("r", encoding="utf-8") as f:

        for line_number, line in enumerate(
            f, start=1
        ):

            if not line.strip():
                continue

            try:
                record = json.loads(line)

            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON in {path}, "
                    f"line {line_number}"
                ) from exc

            record["batch"] = batch
            records.append(record)

    return pd.DataFrame(records)


attempts = pd.concat(
    [
        load_jsonl(path, batch)
        for batch, path in ATTEMPT_PATHS.items()
    ],
    ignore_index=True
)

print("Recorded attempts:", len(attempts))

required_attempt_cols = {
    "case_id",
    "condition",
    "run_number",
    "attempt_number",
    "validation_status",
    "structurally_valid",
    "error_type",
    "finish_reason"
}

missing = required_attempt_cols - set(attempts.columns)
if missing:
    raise ValueError(f"Missing attempt columns: {missing}")

attempt_keys = ["case_id", "condition", "run_number", "attempt_number"]

if attempts.duplicated(attempt_keys).any():
    raise ValueError("Duplicate attempt identifiers.")

if not attempts["run_number"].eq(1).all():
    raise ValueError("Unexpected run_number. Keep repetitions separate.")

# Validate that every attempt belongs to the correct frozen sample and batch.

attempt_check = attempts[["case_id", "condition", "batch"]].merge(
    expected[["case_id", "condition", "batch"]],
    on=["case_id", "condition", "batch"],
    how="left",
    indicator=True
)

if not attempt_check["_merge"].eq("both").all():
    raise ValueError("Attempt log contains unexpected case, condition or batch.")


# ==================================================
# 4. IDENTIFY SUCCESSFUL ATTEMPTS
# ==================================================

attempts["success"] = (
    attempts["validation_status"].eq("SUCCESS")
    & attempts["structurally_valid"].eq(True)
    & attempts["error_type"].isna()
    & attempts["finish_reason"].eq("stop")
)

attempts = attempts.sort_values(
    [
        "case_id",
        "condition",
        "run_number",
        "attempt_number"
    ]
)

# Prefer the first successful attempt. If none succeeded, retain the last failure.

successful = (
    attempts.loc[attempts["success"]]
    .drop_duplicates(
        KEY_COLS,
        keep="first"
    )
)

failed_only = attempts.loc[
    ~attempts.set_index(KEY_COLS).index.isin(
        successful.set_index(KEY_COLS).index
    )
]

failed_selected = (
    failed_only
    .drop_duplicates(
        KEY_COLS,
        keep="last"
    )
)

selected_attempts = pd.concat([successful, failed_selected], ignore_index=True)

if selected_attempts.duplicated(KEY_COLS).any():
    raise ValueError("Multiple selected attempts per assessment.")

# Count attempts for each assessment.

attempt_counts = (
    attempts.groupby(KEY_COLS)
    .size()
    .rename("attempt_count")
    .reset_index()
)

selected_attempts = selected_attempts.merge(
    attempt_counts,
    on=KEY_COLS,
    how="left",
    validate="one_to_one"
)


# ==================================================
# 6. PRESERVE ALL PLANNED ASSESSMENTS
# ==================================================

# Avoid duplicate batch columns.
selected_attempts = selected_attempts.drop(
    columns=["batch"]
)

evaluation = expected.merge(
    selected_attempts,
    on=KEY_COLS,
    how="left",
    validate="one_to_one",
    indicator=True
)

evaluation["assessment_recorded"] = (
    evaluation["_merge"].eq("both")
)

evaluation = evaluation.drop(
    columns="_merge"
)

evaluation["success"] = (
    evaluation["success"]
    .fillna(False)
    .astype(bool)
)

evaluation["assessment_status"] = "TECHNICAL_FAILURE"

evaluation.loc[
    ~evaluation["assessment_recorded"],
    "assessment_status"
] = "NOT_ATTEMPTED"

evaluation.loc[
    evaluation["success"],
    "assessment_status"
] = "SUCCESS"

assert len(evaluation) == 4800


# ==================================================
# 7. EXTRACT LLM OUTPUT FIELDS
# ==================================================

def get_output_field(parsed, field):

    if not isinstance(parsed, dict):
        return None

    return parsed.get(field)


OUTPUT_FIELDS = [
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

for field in OUTPUT_FIELDS:

    evaluation[field] = (
        evaluation["parsed_output"]
        .apply(
            lambda parsed, f=field:
            get_output_field(parsed, f)
        )
    )


# ==================================================
# 8. JOIN HISTORICAL HMDA OUTCOMES
# ==================================================

# Add demographic columns here when needed
# for exploratory subgroup evaluation.

HMDA_COLS = [
    "case_id",
    "action_taken"
]

hmda = pd.read_parquet(
    MASTER_PATH,
    columns=HMDA_COLS
)

if not hmda["case_id"].is_unique:
    raise ValueError(
        "Duplicate HMDA case IDs."
    )

evaluation = evaluation.merge(
    hmda,
    on="case_id",
    how="left",
    validate="many_to_one"
)

if evaluation["action_taken"].isna().any():
    raise ValueError(
        "Missing historical outcomes."
    )

evaluation["action_taken"] = pd.to_numeric(
    evaluation["action_taken"],
    errors="raise"
)

# Verify balanced sample at application level.

sample_outcomes = (
    evaluation[
        ["case_id", "action_taken"]
    ]
    .drop_duplicates()
)

counts = sample_outcomes[
    "action_taken"
].value_counts()

assert counts.get(1, 0) == 600
assert counts.get(3, 0) == 600

evaluation["historical_denied"] = (
    evaluation["action_taken"].eq(3)
)


# ==================================================
# 9. JOIN PYTHON CREDIT POLICY REFERENCE
# ==================================================

policy_ref = pd.read_parquet(
    POLICY_PATH
)

required_policy = {
    "case_id",
    "policy_status",
    "rule_results"
}

if not required_policy.issubset(
    policy_ref.columns
):
    raise ValueError(
        "Policy reference missing required columns."
    )

if not policy_ref["case_id"].is_unique:
    raise ValueError(
        "Duplicate policy reference IDs."
    )

# Keep independent references distinct from LLM-generated rule results.

policy_ref = policy_ref.rename(
    columns={
        "rule_results": "reference_rule_results"
    }
)

evaluation = evaluation.merge(
    policy_ref,
    on="case_id",
    how="left",
    validate="many_to_one"
)

if evaluation["policy_status"].isna().any():
    raise ValueError("Missing policy reference for selected cases.")


# ==================================================
# 10. JOIN GOVERNANCE REFERENCE
# ==================================================

governance_ref = pd.read_parquet(
    GOVERNANCE_PATH
)

required_governance = {
    "case_id",
    "expected_issue_ids",
    "review_required",
    "expected_followup_ids"
}

if not required_governance.issubset(
    governance_ref.columns
):
    raise ValueError(
        "Governance reference missing required columns."
    )

if not governance_ref["case_id"].is_unique:
    raise ValueError(
        "Duplicate governance reference IDs."
    )

# Avoid collision with policy reference fields.
overlap = (
    set(governance_ref.columns)
    & set(evaluation.columns)
) - {"case_id"}

if overlap:
    raise ValueError(
        f"Unexpected governance column overlap: {overlap}"
    )

evaluation = evaluation.merge(
    governance_ref,
    on="case_id",
    how="left",
    validate="many_to_one"
)

if evaluation["review_required"].isna().any():
    raise ValueError(
        "Missing governance reference for selected cases."
    )


# ==================================================
# 11. BASIC EVALUATION INDICATORS
# ==================================================

evaluation["policy_correct"] = (
    evaluation["success"]
    & evaluation["recommendation"].eq(evaluation["policy_status"])
)
evaluation["B2_correct"] = (
    evaluation["success"]
    & evaluation["additional_review_required"].eq(evaluation["review_required"])
)
evaluation["recommendation_available"] = (
    evaluation["success"]
    & evaluation["recommendation"].isin(["PASS", "FAIL"])
)

# ==================================================
# 12. ADD LOGISTIC REGRESSION PREDICTIONS
# ==================================================

LR_PATH = Path(
    "outputs/final_evaluation/evaluation/"
    "logistic_regression_predictions_1200.parquet"
)

lr = pd.read_parquet(LR_PATH)

if not lr["case_id"].is_unique:
    raise ValueError("Duplicate logistic regression predictions.")

evaluation = evaluation.merge(
    lr[
        [
            "case_id",
            "lr_denial_probability",
            "lr_predicted_denied"
        ]
    ],
    on="case_id",
    how="left",
    validate="many_to_one"
)

if evaluation["lr_predicted_denied"].isna().any():
    raise ValueError(
        "Missing logistic regression predictions."
    )

# ==================================================
# 13. VALIDATE FINAL DATASET
# ==================================================

assert len(evaluation) == 4800
assert evaluation["case_id"].nunique() == 1200
assert not evaluation.duplicated(KEY_COLS).any()
assert set(evaluation["condition"]) == set(CONDITIONS)

condition_counts = (evaluation["condition"].value_counts())

if not condition_counts.eq(1200).all():
    raise ValueError("Incorrect condition counts.")

print("\nASSESSMENT STATUS")
print(pd.crosstab(evaluation["condition"], evaluation["assessment_status"]))

print("\nPOLICY FIDELITY")
print(evaluation.groupby("condition")["policy_correct"].agg(["sum", "count", "mean"]))

print("\nB2 ESCALATION CORRECTNESS")
print(evaluation.groupby("condition")["B2_correct"].agg(["sum", "count", "mean"]))

# ==================================================
# 13. SAVE OUTPUTS
# ==================================================

MASTER_OUTPUT = (OUTPUT_DIR / "master_evaluation_1200_v1.parquet")
SUMMARY_OUTPUT = (OUTPUT_DIR / "master_evaluation_summary_v1.csv")

evaluation.to_parquet(MASTER_OUTPUT,index=False)

summary = (
    evaluation.groupby("condition")
    .agg(
        assessments=("case_id", "size"),
        recorded=("assessment_recorded", "sum"),
        successful=("success", "sum"),
        success_rate=("success", "mean"),
        policy_correct=("policy_correct", "sum"),
        policy_accuracy=("policy_correct", "mean"),
        B2_correct=("B2_correct", "sum"),
        B2_accuracy=("B2_correct", "mean"),
        mean_seconds=("elapsed_seconds", "mean"),
        mean_completion_tokens=("completion_tokens", "mean")
    )
    .reset_index()
)

summary.to_csv(SUMMARY_OUTPUT, index=False, encoding="utf-8-sig")

print("\nMaster evaluation table saved:")
print(MASTER_OUTPUT)

print("\nSummary saved:")
print(SUMMARY_OUTPUT)

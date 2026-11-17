
import json
from pathlib import Path

import pandas as pd

LOG_PATH = Path("outputs/pilot/pilot_50_attempts_v2.jsonl")
OUTPUT_DIR = Path("outputs/pilot/policy_evaluation")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CONDITIONS = [
    "baseline",
    "framework_A",
    "framework_B",
    "framework_AB"
]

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

# Prefer a successful attempt; otherwise
# retain the last unsuccessful attempt.
attempts["success_priority"] = (attempts["success"].astype(int))

selected = (
    attempts.sort_values(
        assessment_key
        + ["success_priority", "attempt_number"]
    )
    .drop_duplicates(
        assessment_key,
        keep="last"
    )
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

# Invalid outputs do not receive a
# substantive recommendation.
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


# ==========================================
# COMPARE LLM WITH PYTHON CREDIT POLICY
# ==========================================

results = pd.read_parquet("outputs/pilot/pilot_50_results_v2.parquet")
policy = pd.read_parquet("outputs/policy_reference/credit_policy_reference_pilot.parquet")

RULE_IDS = ["CP-01", "CP-02", "CP-03", "CP-04", "CP-05", "CP-06"]
ALLOWED_STATUSES = {"PASS", "FAIL", "UNDETERMINED"}

# ------------------------------------------
# 2. Validate policy reference
# ------------------------------------------

required = ["case_id","policy_status","rule_results"]

missing = [
    col for col in required
    if col not in policy.columns
]

if missing:
    raise ValueError(f"Missing policy-reference columns: {missing}")

assert len(policy) == 500
assert policy["case_id"].is_unique

if not policy["rule_results"].map(
    lambda x: isinstance(x, dict)
).all():
    raise ValueError("Policy rule_results must contain dictionaries.")

# ------------------------------------------
# 3. Expand reference rule_results
# ------------------------------------------

reference_rules = pd.DataFrame(
    policy["rule_results"].tolist(),
    index=policy.index
)

missing_rules = [
    rule for rule in RULE_IDS
    if rule not in reference_rules.columns
]

if missing_rules:
    raise ValueError(f"Missing reference rules: {missing_rules}")

for rule in RULE_IDS:

    if not reference_rules[rule].isin(ALLOWED_STATUSES).all():
        raise ValueError(f"Invalid reference status in {rule}")

policy_reference = pd.concat(
    [
        policy[[
            "case_id",
            "policy_status"
        ]],
        reference_rules[RULE_IDS]
    ],
    axis=1
)

# ------------------------------------------
# 4. Validate LLM results
# ------------------------------------------

required_result_cols = [
    "case_id",
    "condition",
    "run_number",
    "success",
    "recommendation",
    "parsed_output"
]

missing_result_cols = [
    col for col in required_result_cols
    if col not in results.columns
]

if missing_result_cols:
    raise ValueError(
        f"Missing LLM result columns: "
        f"{missing_result_cols}"
    )

assert not results.duplicated(["case_id", "condition", "run_number"]).any()

# ------------------------------------------
# 5. Merge LLM results with reference
# ------------------------------------------

evaluated = results.merge(
    policy_reference,
    on="case_id",
    how="left",
    validate="many_to_one",
    indicator=True
)

if not evaluated["_merge"].eq("both").all():
    raise ValueError(
        "Some pilot cases lack policy references."
    )

evaluated = evaluated.drop(columns="_merge")

# ------------------------------------------
# 6. Overall policy fidelity
# ------------------------------------------

evaluated["policy_correct"] = (
    evaluated["success"]
    & evaluated["recommendation"].eq(
        evaluated["policy_status"]
    )
).fillna(False)

print("\nOverall policy fidelity by condition:")

print(
    evaluated.groupby("condition")[
        "policy_correct"
    ].agg(["sum", "count", "mean"])
    .round(4)
)

# ------------------------------------------
# 7. Overall confusion tables
# ------------------------------------------

print("\nOverall confusion table:")

print(
    pd.crosstab(
        evaluated["policy_status"],
        evaluated["recommendation"],
        dropna=False
    )
)

print("\nConfusion tables by condition:")

for condition, group in evaluated.groupby("condition"):

    print(f"\nCondition: {condition}")

    print(
        pd.crosstab(
            group["policy_status"],
            group["recommendation"],
            dropna=False
        )
    )

# ------------------------------------------
# 8. Aggregation-consistency check
# ------------------------------------------

def evaluate_trace(parsed):

    if not isinstance(parsed, dict):
        return {
            "trace_complete": False,
            "aggregation_consistent": None
        }

    rule_results = parsed.get("rule_results")

    if not isinstance(rule_results, dict):
        return {
            "trace_complete": False,
            "aggregation_consistent": None
        }

    statuses = []

    for rule_id in RULE_IDS:

        entry = rule_results.get(rule_id)

        if isinstance(entry, dict):
            status = entry.get("status")
        else:
            status = None

        if status not in ALLOWED_STATUSES:
            status = None

        statuses.append(status)

    trace_complete = all(
        status is not None
        for status in statuses
    )

    recommendation = parsed.get("recommendation")

    # A documented FAIL conclusively establishes the overall result, even with missing rules.
    if "FAIL" in statuses:
        expected = "FAIL"

    # Without FAIL, the remaining rules must all be known before the overall result can be conclusively reconstructed.
    elif trace_complete:
        expected = (
            "UNDETERMINED"
            if "UNDETERMINED" in statuses
            else "PASS"
        )

    else:
        expected = None

    aggregation_consistent = (
        recommendation == expected
        if expected is not None
        else None
    )

    return {
        "trace_complete": trace_complete,
        "aggregation_consistent": aggregation_consistent
    }


trace_results = evaluated["parsed_output"].apply(evaluate_trace)
evaluated["trace_complete"] = trace_results.apply(lambda x: x["trace_complete"])
evaluated["aggregation_consistent"] = trace_results.apply(lambda x: x["aggregation_consistent"])

print("\nTrace completeness:")
print(
    evaluated.groupby("condition")[
        "trace_complete"
    ].mean()
)

print("\nAggregation consistency:")
print(
    evaluated.groupby("condition")[
        "aggregation_consistent"
    ].value_counts(dropna=False)
)

# ------------------------------------------
# 9. Extract LLM rule-level statuses
# ------------------------------------------

def extract_rule_status(parsed, rule_id):

    if not isinstance(parsed, dict):
        return None

    rule_results = parsed.get("rule_results")

    if not isinstance(rule_results, dict):
        return None

    entry = rule_results.get(rule_id)

    if not isinstance(entry, dict):
        return None

    return entry.get("status")


for rule in RULE_IDS:

    predicted_col = f"{rule}_predicted"
    correct_col = f"{rule}_correct"

    evaluated[predicted_col] = (
        evaluated["parsed_output"].apply(
            lambda parsed, r=rule:
                extract_rule_status(parsed, r)
        )
    )

    evaluated[correct_col] = (
        evaluated["success"]
        & evaluated[predicted_col].eq(
            evaluated[rule]
        )
    ).fillna(False)

# ------------------------------------------
# 10. Rule-level agreement by condition
# ------------------------------------------

rule_accuracy_cols = [
    f"{rule}_correct"
    for rule in RULE_IDS
]

print("\nRule-level agreement by condition:")

print(
    evaluated.groupby("condition")[
        rule_accuracy_cols
    ].mean().round(4)
)

# ------------------------------------------
# 11. Rule-level agreement overall
# ------------------------------------------

print("\nOverall rule-level agreement:")

for rule in RULE_IDS:

    correct_col = f"{rule}_correct"

    print(rule, round( evaluated[correct_col].mean(), 4))

# ------------------------------------------
# 12. Identify incorrect assessments
# ------------------------------------------

incorrect = evaluated.loc[
    ~evaluated["policy_correct"]
].copy()

print("\nIncorrect assessments:", len(incorrect))

print(
    incorrect[
        [
            "case_id",
            "condition",
            "policy_status",
            "recommendation",
            "success"
        ]
    ].head(20)
)

# ------------------------------------------
# 13. Save evaluation outputs
# ------------------------------------------

evaluated.to_parquet(
    f"{OUTPUT_DIR}/pilot_50_policy_evaluation_v2.parquet",
    index=False
)

incorrect.to_csv(
    f"{OUTPUT_DIR}/pilot_50_policy_errors_v2.csv",
    index=False
)

print("\nEvaluation files saved.")


# ==========================================
# INVESTIGATE ONE INCORRECT ASSESSMENT
# ==========================================

missing = evaluated.loc[
    evaluated["aggregation_consistent"].isna()
]

print(
    missing[
        [
            "case_id",
            "condition",
            "recommendation",
            "policy_status",
            "success"
        ]
    ].to_string(index=False)
)

# CASE_ID = "hmda2022_row_1366854"

# cases = evaluated.loc[
#     evaluated["case_id"] == CASE_ID
# ].copy()

# for _, row in cases.iterrows():

#     print("\n" + "=" * 70)
#     print("CONDITION:", row["condition"])
#     print("=" * 70)

#     print("Python reference:", row["policy_status"])
#     print("LLM recommendation:", row["recommendation"])

#     # Exact application received by the LLM
#     application = json.loads(
#         row["request"][1]["content"]
#     )

#     print("\nAPPLICATION:")
#     print(json.dumps(application, indent=2))

#     print("\nRULE COMPARISON:")

#     for rule in RULE_IDS:
#         print(
#             rule,
#             "| Python:", row[rule],
#             "| LLM:", row[f"{rule}_predicted"]
#         )

#     parsed = row["parsed_output"]

#     print("\nJUSTIFICATION:")
#     print(parsed.get("justification"))

#     print("\nLIMITATIONS:")
#     print(parsed.get("limitations"))

#     print("\nREVIEW REQUIRED:")
#     print(parsed.get("additional_review_required"))

#     print("\nREVIEW REASON:")
#     print(parsed.get("review_reason"))


# cases = evaluated.loc[
#     (evaluated["condition"] == "framework_B")
#     & (evaluated["policy_status"] == "PASS")
#     & (evaluated["recommendation"] == "UNDETERMINED")
# ]

# print(
#     cases[
#         [
#             "case_id",
#             "policy_status",
#             "recommendation",
#             "justification",
#             "limitations",
#             "review_reason"
#         ]
#     ].to_string(index=False)
# )


# CASE_IDS = [
#     "hmda2022_row_2755645",
#     "hmda2022_row_2776117",
#     "hmda2022_row_4715895",
#     "hmda2022_row_4856836",
#     "hmda2022_row_5085586"
# ]

# comparison = evaluated.loc[
#     evaluated["case_id"].isin(CASE_IDS),
#     [
#         "case_id",
#         "condition",
#         "policy_status",
#         "recommendation",
#         "CP-01",
#         "CP-01_predicted",
#         "additional_review_required",
#         "review_reason"
#     ]
# ].copy()

# print(
#     comparison.sort_values(
#         ["case_id", "condition"]
#     ).to_string(index=False)
# )

# from sklearn.metrics import classification_report

# LABELS = ["PASS", "FAIL", "UNDETERMINED"]

# for condition, group in evaluated.groupby("condition"):

#     print("\n", condition)

#     print(
#         classification_report(
#             group["policy_status"],
#             group["recommendation"],
#             labels=LABELS,
#             zero_division=0
#         )
#     )

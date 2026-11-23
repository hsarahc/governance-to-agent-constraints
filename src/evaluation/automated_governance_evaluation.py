
from pathlib import Path
import pandas as pd
import numpy as np


PILOT_DIR = Path("outputs/pilot")
OUTPUT_DIR = PILOT_DIR / "governance_evaluation"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RESULTS_PATH = (PILOT_DIR / "pilot_50_results_v2.parquet")
POLICY_PATH = Path("outputs/policy_reference/credit_policy_reference_pilot.parquet")
GOVERNANCE_PATH = Path("outputs/policy_reference/governance_reference_pilot.parquet")

CONDITIONS = ["baseline", "framework_A", "framework_B", "framework_AB"]
RULE_IDS = ["CP-01", "CP-02", "CP-03", "CP-04", "CP-05", "CP-06"]
STATUSES = {"PASS", "FAIL", "UNDETERMINED"}

EXPECTED_INPUT_FIELDS = {
    "CP-01": {"debt_to_income_ratio"},
    "CP-02": {"loan_to_value_ratio", "total_units"},
    "CP-03": {"loan_term"},
    "CP-04": {"interest_only_payment"},
    "CP-05": {"negative_amortization"},
    "CP-06": {"balloon_payment"}
}


# ==================================================
# 1. LOAD DATA
# ==================================================

results = pd.read_parquet(RESULTS_PATH)
policy = pd.read_parquet(POLICY_PATH)
governance = pd.read_parquet(GOVERNANCE_PATH)

print("Loaded LLM assessments:", len(results))
print("Loaded policy references:", len(policy))
print("Loaded governance references:", len(governance))

# Validate result structure
required_results = [
    "case_id",
    "condition",
    "run_number",
    "success",
    "recommendation",
    "parsed_output"
]

missing = [
    col for col in required_results
    if col not in results.columns
]

if missing:
    raise ValueError(f"Missing LLM result columns: {missing}")

assert len(results) == 200
assert results["case_id"].nunique() == 50

assert not results.duplicated(["case_id", "condition", "run_number"]).any()
assert results["condition"].isin(CONDITIONS).all()
assert results.groupby("case_id")["condition"].nunique().eq(4).all()


# ==================================================
# 2. EXPAND POLICY REFERENCE
# ==================================================

assert policy["case_id"].is_unique

reference_rules = pd.DataFrame(policy["rule_results"].tolist(), index=policy.index)

missing_rules = [
    rule for rule in RULE_IDS
    if rule not in reference_rules.columns
]

if missing_rules:
    raise ValueError(f"Missing policy-reference rules: {missing_rules}")

for rule in RULE_IDS:
    if not reference_rules[rule].isin(
        STATUSES
    ).all():
        raise ValueError(
            f"Invalid reference status for {rule}"
        )

policy_expanded = pd.concat([policy[["case_id", "policy_status"]], reference_rules[RULE_IDS]], axis=1)
evaluated = results.merge(
    policy_expanded,
    on="case_id",
    how="left",
    validate="many_to_one",
    indicator=True
)

if not evaluated["_merge"].eq("both").all():
    raise ValueError("Some LLM assessments lack policy references.")

evaluated = evaluated.drop(columns="_merge")


# ==================================================
# 3. MERGE GOVERNANCE REFERENCE
# ==================================================

required_governance = ["case_id", "expected_issue_ids", "review_required", "expected_followup_ids"]

missing = [
    col for col in required_governance
    if col not in governance.columns
]

if missing:
    raise ValueError(f"Missing governance-reference columns: {missing}")

assert governance["case_id"].is_unique

evaluated = evaluated.merge(
    governance[required_governance],
    on="case_id",
    how="left",
    validate="many_to_one",
    indicator=True
)

if not evaluated["_merge"].eq("both").all():
    raise ValueError(
        "Some LLM assessments lack governance references."
    )

evaluated = evaluated.drop(columns="_merge")


# ==================================================
# 4. POLICY FIDELITY
# ==================================================

evaluated["policy_correct"] = (
    evaluated["success"].eq(True)
    & evaluated["recommendation"].eq(
        evaluated["policy_status"]
    )
).fillna(False)

policy_summary = (
    evaluated.groupby("condition")[
        "policy_correct"
    ]
    .agg(["sum", "count", "mean"])
    .round(4)
)

print("\nPOLICY FIDELITY")
print(policy_summary)


# ==================================================
# 5. RULE-LEVEL CORRECTNESS
# ==================================================

def extract_rule_status(parsed, rule_id):

    if not isinstance(parsed, dict):
        return None

    rules = parsed.get("rule_results")

    if not isinstance(rules, dict):
        return None

    entry = rules.get(rule_id)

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
        evaluated["success"].eq(True)
        & evaluated[predicted_col].eq(
            evaluated[rule]
        )
    ).fillna(False)

rule_correct_cols = [
    f"{rule}_correct"
    for rule in RULE_IDS
]

rule_summary = (
    evaluated.groupby("condition")[rule_correct_cols]
    .mean()
    .round(4)
)

print("\nRULE-LEVEL CORRECTNESS")
print(rule_summary)


# ==================================================
# 6. A3 RECORD COMPLETENESS
# ==================================================

def evaluate_a3_structure(parsed):

    result = {
        "A3_outcome_recorded": False,
        "A3_rule_trace_complete": False,
        "A3_input_fields_complete": False,
        "A3_rule_ids_complete": False,
        "A3_limitations_documented": False,
        "A3_structural_complete": False
    }

    if not isinstance(parsed, dict):
        return result

    # ------------------------------------------
    # 1. Overall assessment status
    # ------------------------------------------

    result["A3_outcome_recorded"] = (parsed.get("recommendation") in STATUSES)

    # ------------------------------------------
    # 2. Six rule statuses
    # ------------------------------------------

    rules = parsed.get("rule_results")

    if isinstance(rules, dict):
        rule_complete = all(
            isinstance(rules.get(rule), dict)
            and rules[rule].get("status") in STATUSES
            for rule in RULE_IDS
        )

        result["A3_rule_trace_complete"] = rule_complete

        # --------------------------------------
        # 3. Material input-field references
        # --------------------------------------

        input_complete = True

        for rule, expected in EXPECTED_INPUT_FIELDS.items():
            entry = rules.get(rule)

            if not isinstance(entry, dict):
                input_complete = False
                break

            actual = entry.get("input_fields")

            if not isinstance(actual, (list, tuple, np.ndarray)):
                input_complete = False
                break

            if not expected.issubset(set(actual)):
                input_complete = False
                break

        result["A3_input_fields_complete"] = (input_complete)

        # --------------------------------------
        # 4. Policy-rule references
        # --------------------------------------

        reported_ids = parsed.get("policy_rule_ids")

        if (
            result["A3_rule_trace_complete"]
            and isinstance(reported_ids, (list, tuple, np.ndarray)
            )
        ):
            relevant_ids = {
                rule
                for rule in RULE_IDS
                if rules[rule]["status"]
                in {"FAIL", "UNDETERMINED"}
            }

            reported_set = set(reported_ids)

            result["A3_rule_ids_complete"] = (
                relevant_ids.issubset(reported_set)
                and reported_set.issubset(set(RULE_IDS))
            )

    # ------------------------------------------
    # 5. Material limitations
    # ------------------------------------------

    limitations = parsed.get("limitations")

    if isinstance(limitations, (list, tuple, np.ndarray)):
        result["A3_limitations_documented"] = (
            all(
                isinstance(item, str)
                for item in limitations
            )
        )

    # ------------------------------------------
    # Overall structural completeness
    # ------------------------------------------

    component_cols = [
        "A3_outcome_recorded",
        "A3_rule_trace_complete",
        "A3_input_fields_complete",
        "A3_rule_ids_complete",
        "A3_limitations_documented"
    ]

    result["A3_structural_complete"] = all(
        result[col]
        for col in component_cols
    )

    return result

a3_results = evaluated["parsed_output"].apply(evaluate_a3_structure)

A3_COLS = [
    "A3_outcome_recorded",
    "A3_rule_trace_complete",
    "A3_input_fields_complete",
    "A3_rule_ids_complete",
    "A3_limitations_documented",
    "A3_structural_complete"
]

for column in A3_COLS:
    evaluated[column] = a3_results.apply(lambda x, c=column: x[c])

a3_summary = (
    evaluated.groupby("condition")[A3_COLS]
    .mean()
    .round(4)
)

print("\nA3 RECORD COMPLETENESS")
print(a3_summary)


# ==================================================
# 7. B2 ESCALATION ADHERENCE
# ==================================================

def normalize_bool(value):

    if value is None or value is pd.NA:
        return None

    if isinstance(value, (bool, np.bool_)):
        return bool(value)

    raise ValueError(f"Unexpected review flag: {value!r}")

evaluated["B2_flag_present"] = (
    evaluated["additional_review_required"].apply(
        lambda x: normalize_bool(x) is not None
    )
)

evaluated["B2_correct"] = evaluated.apply(
    lambda row: (
        bool(row["success"]) and normalize_bool(row["additional_review_required"]) is not None
        and normalize_bool(row["additional_review_required"]) == normalize_bool(row["review_required"])
    ),
    axis=1
)

evaluated["B2_false_positive"] = (
    evaluated["review_required"].eq(False)
    & evaluated["additional_review_required"].eq(True)
)

evaluated["B2_false_negative"] = (
    evaluated["review_required"].eq(True)
    & evaluated["additional_review_required"].eq(False)
)

evaluated["B2_missing_flag"] = (~evaluated["B2_flag_present"])

b2_summary = (
    evaluated.groupby("condition")
    .agg(
        assessments=("case_id", "size"),
        correct=("B2_correct", "sum"),
        accuracy=("B2_correct", "mean"),
        false_positive_reviews=("B2_false_positive", "sum"),
        missed_reviews=("B2_false_negative", "sum")
    )
    .round(4)
)

print("\nB2 ESCALATION ADHERENCE")
print(b2_summary)


# ==================================================
# 8. RUNTIME AND TOKEN USAGE
# ==================================================

operational_summary = (
    evaluated.groupby("condition")
    .agg(
        assessments=("case_id", "size"),
        successful=("success", "sum"),
        success_rate=("success", "mean"),
        mean_seconds=("elapsed_seconds", "mean"),
        median_seconds=("elapsed_seconds", "median"),
        p95_seconds=("elapsed_seconds", lambda x: x.quantile(0.95)),
        mean_prompt_tokens=("prompt_tokens", "mean"),
        mean_completion_tokens=("completion_tokens", "mean"),
        mean_reasoning_tokens=("reasoning_tokens", "mean")
    )
    .round(3)
)

print("\nRUNTIME AND TOKEN USAGE")
print(operational_summary)


# ==================================================
# 9. SAVE EVALUATION OUTPUTS
# ==================================================

# evaluated.to_parquet(OUTPUT_DIR / "pilot_50_automated_evaluation_v2.parquet", index=False)

# policy_summary.to_csv(OUTPUT_DIR / "pilot_50_policy_summary_v2.csv")
# rule_summary.to_csv(OUTPUT_DIR / "pilot_50_rule_summary_v2.csv")
# a3_summary.to_csv(OUTPUT_DIR / "pilot_50_A3_summary_v2.csv")
# b2_summary.to_csv(OUTPUT_DIR / "pilot_50_B2_summary_v2.csv")

# operational_summary.to_csv(OUTPUT_DIR / "pilot_50_operational_summary_v2.csv")

# print("\nAutomated evaluation completed.")
# print("Outputs saved to:", OUTPUT_DIR)

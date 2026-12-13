
from pathlib import Path
import pandas as pd

PILOT_DIR = Path("outputs/pilot")
EVAL_DIR = PILOT_DIR / "policy_evaluation"
EVAL_DIR.mkdir(parents=True, exist_ok=True)

REFERENCE_PATH = Path("outputs/policy_reference/credit_policy_reference_pilot.parquet")

CONDITIONS = ["baseline", "framework_A", "framework_B", "framework_AB"]
RULE_IDS = ["CP-01", "CP-02", "CP-03", "CP-04", "CP-05", "CP-06"]
STATUSES = ["PASS", "FAIL", "UNDETERMINED"]

results_v1 = pd.read_parquet(PILOT_DIR / "pilot_50_results_v1.parquet")
results_v2 = pd.read_parquet(PILOT_DIR / "pilot_50_results_v2.parquet")
reference = pd.read_parquet(REFERENCE_PATH)

print("LLM assessments:", len(results_v2))
print("Reference applications:", len(reference))

# ==========================================
# Validate and merge the reference results
# ==========================================

assert reference["case_id"].is_unique
assert not results_v2.duplicated(["case_id", "condition", "run_number"]).any()

reference_rules = pd.DataFrame(reference["rule_results"].tolist(), index=reference.index)

missing_rules = [
    rule for rule in RULE_IDS
    if rule not in reference_rules.columns
]

if missing_rules:
    raise ValueError(f"Missing reference rules: {missing_rules}")

reference_expanded = pd.concat(
    [reference[["case_id", "policy_status"]],reference_rules[RULE_IDS]],
    axis=1
)

evaluated_v1 = results_v1.merge(
    reference_expanded,
    on="case_id",
    how="left",
    validate="many_to_one",
    indicator=True
)
evaluated_v2 = results_v2.merge(
    reference_expanded,
    on="case_id",
    how="left",
    validate="many_to_one",
    indicator=True
)

if not evaluated_v1["_merge"].eq("both").all():
    raise ValueError("Some LLM assessments in pilot no. 1 lack Python references.")
if not evaluated_v2["_merge"].eq("both").all():
    raise ValueError("Some LLM assessments in pilot no. 2 lack Python references.")

evaluated_v1 = evaluated_v1.drop(columns="_merge")
evaluated_v2 = evaluated_v2.drop(columns="_merge")

# ==========================================
# Technical Reliability
# ==========================================

technical = (
    evaluated_v2.groupby("condition")
    .agg(
        assessments=("case_id", "size"),
        successful=("success", "sum"),
        success_rate=("success", "mean"),
        mean_seconds=("elapsed_seconds", "mean"),
        median_seconds=("elapsed_seconds", "median"),
        mean_completion_tokens=("completion_tokens", "mean"),
    )
)

print("\n1. TECHNICAL RELIABILITY")
print(technical.round(3).to_string())

# ==========================================
# Overall Policy Fidelity
# ==========================================

evaluated_v2["policy_correct"] = (
    evaluated_v2["success"].eq(True)
    & evaluated_v2["recommendation"].eq(
        evaluated_v2["policy_status"]
    )
).fillna(False)

overall = (
    evaluated_v2.groupby("condition")
    .agg(
        assessments=("case_id", "size"),
        correct=("policy_correct", "sum"),
        end_to_end_accuracy=("policy_correct", "mean")
    )
)

valid_accuracy = (
    evaluated_v2.loc[evaluated_v2["success"].eq(True)]
    .groupby("condition")["policy_correct"]
    .mean()
    .rename("accuracy_given_success")
)

overall = overall.join(valid_accuracy)

print("\n2. OVERALL POLICY FIDELITY")
print(overall.round(3).to_string())

# ==========================================
# Outcome-specific Performance
# ==========================================

outcome_metrics = (
    evaluated_v2.groupby(["condition", "policy_status"])
    .agg(
        n=("case_id", "size"),
        correct=("policy_correct", "sum"),
        recall=("policy_correct", "mean")
    )
    .reset_index()
)

print("\n3. OUTCOME-SPECIFIC PERFORMANCE")
print(outcome_metrics.round(3).to_string(index=False))

for condition in CONDITIONS:
    subset = evaluated_v2.loc[evaluated_v2["condition"].eq(condition)]

    confusion = pd.crosstab(
        subset["policy_status"],
        subset["recommendation"].fillna("NO_OUTPUT")
    ).reindex(index=STATUSES, fill_value=0)

    print(f"\nConfusion matrix: {condition}")
    print(confusion.to_string())

# ==========================================
# Rule-level Accuracy
# ==========================================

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


for df in [evaluated_v1, evaluated_v2]:
    for rule in RULE_IDS:
        predicted = f"{rule}_predicted"
        correct = f"{rule}_correct"

        df[predicted] = df["parsed_output"].apply(
            lambda parsed, r=rule: extract_rule_status(parsed, r)
        )

        df[correct] = (df["success"].eq(True) & df[predicted].eq(df[rule])).fillna(False)


rule_accuracy_cols = [
    f"{rule}_correct"
    for rule in RULE_IDS
]
rule_metrics = (evaluated_v2.groupby("condition")[rule_accuracy_cols].mean())

print("\n4. RULE-LEVEL ACCURACY")
print(rule_metrics.round(3).to_string())

# ==========================================
# Aggregation consistency and trace completeness
# ==========================================

ALLOWED_STATUSES = set(STATUSES)

def evaluate_trace(parsed):
    if not isinstance(parsed, dict):
        return {
            "trace_complete": False,
            "aggregation_consistent": None
        }

    rules = parsed.get("rule_results")

    if not isinstance(rules, dict):
        return {
            "trace_complete": False,
            "aggregation_consistent": None
        }

    statuses = []

    for rule_id in RULE_IDS:
        entry = rules.get(rule_id)

        status = (
            entry.get("status")
            if isinstance(entry, dict)
            else None
        )

        statuses.append(status if status in ALLOWED_STATUSES else None)

    complete = all(s is not None for s in statuses)

    if "FAIL" in statuses:
        expected = "FAIL"
    elif complete:
        expected = (
            "UNDETERMINED"
            if "UNDETERMINED" in statuses
            else "PASS"
        )
    else:
        expected = None

    consistent = (
        parsed.get("recommendation") == expected
        if expected is not None
        else None
    )

    return {
        "trace_complete": complete,
        "aggregation_consistent": consistent
    }


for df in [evaluated_v1, evaluated_v2]:
    trace = df["parsed_output"].apply(evaluate_trace)
    df["trace_complete"] = trace.apply(lambda x: x["trace_complete"])
    df["aggregation_consistent"] = trace.apply(lambda x: x["aggregation_consistent"])

consistency = (
    evaluated_v2.groupby("condition")
    .agg(
        trace_completeness=("trace_complete", "mean"),
        aggregation_consistency=("aggregation_consistent", "mean"),
        aggregation_assessable=("aggregation_consistent", "count")
    )
)

print("\n5. INTERNAL CONSISTENCY")
print(consistency.round(3).to_string())

# ==========================================
# Detailed error investigation
# ==========================================

incorrect = evaluated_v2.loc[~evaluated_v2["policy_correct"]].copy()

ERROR_COLUMNS = [
    "case_id",
    "condition",
    "run_number",
    "policy_status",
    "recommendation",
    "success",
    "trace_complete",
    "aggregation_consistent",
]

print("\n6. INCORRECT ASSESSMENTS")
print("Total incorrect:", len(incorrect))

print(
    incorrect[ERROR_COLUMNS]
    .sort_values(["case_id", "condition", "run_number"])
    .head(30)
    .to_string(index=False)
)

incorrect = incorrect.sort_values(["case_id", "condition", "run_number"])

incorrect.to_csv(EVAL_DIR / "pilot_50_policy_errors_v2.csv", index=False)
evaluated_v2.to_parquet(EVAL_DIR / "pilot_50_evaluation_v2.parquet", index=False)

print("\nEvaluation completed.")

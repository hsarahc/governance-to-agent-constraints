
from pathlib import Path
import pandas as pd
import numpy as np


INPUT_PATH = Path("outputs/final_evaluation/evaluation/master_evaluation_1200_v1.parquet")
OUTPUT_PATH = Path("outputs/final_evaluation/evaluation/block_b")
OUTPUT_PATH.mkdir(parents=True, exist_ok=True)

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

evaluated_master = pd.read_parquet(INPUT_PATH)

# Validate result structure
REQUIRED_COLS = [
    "case_id",
    "condition",
    "success",
    "parsed_output",
    "recommendation",
    "additional_review_required",
    "review_required",
    "expected_issue_ids",
    "expected_followup_ids"
]

missing = [
    col for col in REQUIRED_COLS
    if col not in evaluated_master.columns
]

if missing:
    raise ValueError(f"Missing evaluation columns: {missing}")

if len(evaluated_master) != 4800:
    raise ValueError(
        f"Expected 4800 assessments, "
        f"found {len(evaluated_master)}."
    )
if evaluated_master["case_id"].nunique() != 1200:
    raise ValueError("Expected 1200 unique applications.")

if evaluated_master.duplicated(["case_id", "condition"]).any():
    raise ValueError("Duplicate application-condition pairs.")

counts = (
    evaluated_master["condition"]
    .value_counts()
    .reindex(CONDITIONS, fill_value=0)
)

if not counts.eq(1200).all():
    raise ValueError("Each condition must have 1200 assessments.")

if evaluated_master["success"].isna().any():
    raise ValueError("Missing technical success flags.")

if not evaluated_master["success"].isin(
    [True, False]
).all():
    raise ValueError("Invalid technical success flags.")

if not evaluated_master["review_required"].map(
    lambda x: isinstance(x, (bool, np.bool_))
).all():
    raise ValueError(
        "Governance reference contains invalid "
        "or missing review_required values."
    )

print("Final governance dataset validated.")
print("Assessments:", len(evaluated_master))
print("Applications:", evaluated_master["case_id"].nunique())

# ==================================================
# 2. A3 RECORD COMPLETENESS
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

    # Overall assessment status
    result["A3_outcome_recorded"] = (parsed.get("recommendation") in STATUSES)

    # Six rule statuses
    rules = parsed.get("rule_results")

    if isinstance(rules, dict):
        rule_complete = all(
            isinstance(rules.get(rule), dict)
            and rules[rule].get("status") in STATUSES
            for rule in RULE_IDS
        )

        result["A3_rule_trace_complete"] = rule_complete

        # Material input-field references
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

        # Policy-rule references
        reported_ids = parsed.get("policy_rule_ids")

        if (result["A3_rule_trace_complete"] and isinstance(reported_ids, (list, tuple, np.ndarray))):
            relevant_ids = {
                rule
                for rule in RULE_IDS
                if rules[rule]["status"]
                in {"FAIL", "UNDETERMINED"}
            }

            reported_set = set(reported_ids)
            result["A3_rule_ids_complete"] = (relevant_ids.issubset(reported_set) and reported_set.issubset(set(RULE_IDS)))

    # Material limitations
    limitations = parsed.get("limitations")

    if isinstance(limitations, (list, tuple, np.ndarray)):
        result["A3_limitations_documented"] = (
            all(
                isinstance(item, str)
                for item in limitations
            )
        )

    # Overall structural completeness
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

a3_results = evaluated_master["parsed_output"].apply(evaluate_a3_structure)

A3_COLS = [
    "A3_outcome_recorded",
    "A3_rule_trace_complete",
    "A3_input_fields_complete",
    "A3_rule_ids_complete",
    "A3_limitations_documented",
    "A3_structural_complete"
]

for column in A3_COLS:
    evaluated_master[column] = a3_results.apply(lambda x, c=column: x[c])

a3_summary = (
    evaluated_master.groupby("condition")[A3_COLS]
    .mean()
    .round(4)
)

a3_final_summary = (
    evaluated_master.groupby("condition")
    .agg(
        assessments=("case_id", "size"),
        successful=("success", "sum"),
        structurally_complete=("A3_structural_complete", "sum"),
        end_to_end_rate=("A3_structural_complete", "mean")
    )
)

print("\nA3 RECORD COMPLETENESS")
print(a3_final_summary)

# ==================================================
# 2.1 A3 COMPONENT-LEVEL COMPARISON
# ==================================================

a3_components = (
    evaluated_master.groupby("condition")[A3_COLS]
    .mean()
    .reindex(CONDITIONS) * 100
)

a3_component_differences = (
    a3_components
    .subtract(a3_components.loc["baseline"], axis=1)
    .drop(index="baseline")
)

print("\nA3 COMPONENT COMPLIANCE (%)")
print(a3_components.T.round(2).to_string())

print("\nA3 COMPONENT DIFFERENCES VS BASELINE (pp)")
print(a3_component_differences.T.round(2).to_string())

# ==================================================
# 2.2 A3 COMPONENT FAILURE ANALYSIS
# ==================================================

A3_COMPONENTS = [
    "A3_outcome_recorded",
    "A3_rule_trace_complete",
    "A3_input_fields_complete",
    "A3_rule_ids_complete",
    "A3_limitations_documented"
]

# Count failed components per assessment.
evaluated_master["A3_failed_components_n"] = (~evaluated_master[A3_COMPONENTS].astype(bool)).sum(axis=1)
a3_failure_records = []

for condition in CONDITIONS:
    group = evaluated_master.loc[evaluated_master["condition"].eq(condition)]

    for component in A3_COMPONENTS:
        failed = group[component].eq(False)

        exclusive_failure = (failed & group["A3_failed_components_n"].eq(1))
        overlapping_failure = (failed & group["A3_failed_components_n"].gt(1))

        a3_failure_records.append({
            "condition": condition,
            "component": component,
            "failed_n": int(failed.sum()),
            "exclusive_failure_n": int(exclusive_failure.sum()),
            "overlapping_failure_n": int(overlapping_failure.sum()),
            "failure_rate": failed.mean()
        })

a3_failure_summary = pd.DataFrame(a3_failure_records)

print("\nA3 COMPONENT FAILURE ANALYSIS")
print(a3_failure_summary.round(4).to_string(index=False))

a3_failure_summary.to_csv(OUTPUT_PATH / "A3_component_failures.csv",index=False)

# ==================================================
# 2.3 A3 PAIRED COMPONENT DETERIORATION
# ==================================================

wide_a3 = evaluated_master.pivot(
    index="case_id",
    columns="condition",
    values="A3_structural_complete"
)

worsened_ids = wide_a3.index[
    wide_a3["baseline"].eq(True)
    & wide_a3["framework_AB"].eq(False)
]
worsened_ab = evaluated_master.loc[
    evaluated_master["case_id"].isin(worsened_ids)
    & evaluated_master["condition"].eq("framework_AB")
]

worsened_components = pd.DataFrame({
    "failed_n": (worsened_ab[A3_COMPONENTS].eq(False).sum()),
    "failure_rate_pct": (
        worsened_ab[A3_COMPONENTS].eq(False).mean()* 100)
})

print("\nA3 DETERIORATION: FRAMEWORK_AB VS BASELINE")
print("Worsened applications:", len(worsened_ids))
print(worsened_components.round(2))

# ==================================================
# 3. B2 ESCALATION ADHERENCE
# ==================================================

def normalize_bool(value):
    if isinstance(value, (bool, np.bool_)):
        return bool(value)

    if value is None or pd.isna(value):
        return None

    raise ValueError(f"Unexpected review flag: {value!r}")

evaluated_master["B2_correct"] = evaluated_master["additional_review_required"] == evaluated_master["review_required"]
evaluated_master["B2_false_positive"] = (
    evaluated_master["review_required"].eq(False)
    & evaluated_master["additional_review_required"].eq(True)
)
evaluated_master["B2_false_negative"] = (
    evaluated_master["review_required"].eq(True)
    & evaluated_master["additional_review_required"].eq(False)
)

# Summarize by condition
b2_records = []

for condition in CONDITIONS:
    group = evaluated_master.loc[evaluated_master["condition"].eq(condition)]
    
    triggered = group.loc[group["review_required"].eq(True)]
    non_triggered = group.loc[group["review_required"].eq(False)]

    missed = int(group["B2_false_negative"].sum())
    unnecessary = int(group["B2_false_positive"].sum())

    b2_records.append({
        "condition": condition,
        "assessments": len(group),

        "correct": int(group["B2_correct"].sum()),
        "accuracy": (group["B2_correct"].mean()),

        "reference_triggered_n": len(triggered),
        "reference_non_triggered_n": len(non_triggered),

        "missed_reviews": missed,
        "false_positive_reviews": unnecessary,

        "missed_escalation_rate": (
            missed / len(triggered)
            if len(triggered) else np.nan
        ),
        "unnecessary_escalation_rate": (
            unnecessary / len(non_triggered)
            if len(non_triggered) else np.nan
        ),
        "overall_escalation_rate": (group["additional_review_required"].eq(True).mean()
        )
    })

b2_summary = pd.DataFrame(b2_records)

print("\nB2 ESCALATION ADHERENCE")
print(b2_summary.round(4).to_string(index=False))

# ==================================================
# 4. SAVE EVALUATION OUTPUTS
# ==================================================

evaluated_master.to_parquet(OUTPUT_PATH / "automated_evaluation_1200.parquet", index=False)

a3_summary.to_csv(OUTPUT_PATH / "A3_component_summary.csv", index=False)
a3_final_summary.to_csv(OUTPUT_PATH / "A3_final_summary.csv", index=False)
b2_summary.to_csv(OUTPUT_PATH / "B2_final_summary.csv", index=False)

print("\nAutomated evaluation completed.")
print("Outputs saved to:", OUTPUT_PATH)


"""
This script is retained for documentation purposes and reflects an earlier stage of 
the experimental development.

It references intermediate artifacts from the original pilot workflow that are no longer 
available in the current repository. Therefore, the execution is not supported.
"""

import pandas as pd
import numpy as np

governance = pd.read_parquet("outputs/policy_reference/governance_reference_pilot.parquet")
evaluated = pd.read_parquet("outputs/pilot/pilot_policy_evaluation_v1.parquet")

assert governance["case_id"].is_unique

evaluated = evaluated.merge(
    governance,
    on="case_id",
    how="left",
    validate="many_to_one",
    indicator=True
)

assert evaluated["_merge"].eq("both").all()

evaluated = evaluated.drop(columns="_merge")

EXPECTED_INPUT_FIELDS = {
    "CP-01": {"debt_to_income_ratio"},
    "CP-02": {"loan_to_value_ratio", "total_units"},
    "CP-03": {"loan_term"},
    "CP-04": {"interest_only_payment"},
    "CP-05": {"negative_amortization"},
    "CP-06": {"balloon_payment"}
}

def check_input_fields(parsed):

    if not isinstance(parsed, dict):
        return False

    rules = parsed.get("rule_results")

    if not isinstance(rules, dict):
        return False

    for rule_id, expected_fields in (
        EXPECTED_INPUT_FIELDS.items()
    ):

        entry = rules.get(rule_id)

        if not isinstance(entry, dict):
            return False

        actual_fields = entry.get("input_fields")

        if not isinstance(
            actual_fields,
            (list, tuple, np.ndarray)
        ):
            return False

        if set(actual_fields) != expected_fields:
            return False

    return True


evaluated["A3_input_fields_correct"] = (
    evaluated["parsed_output"].apply(
        check_input_fields
    )
)

RULE_IDS = [
    "CP-01", "CP-02", "CP-03",
    "CP-04", "CP-05", "CP-06"
]

rule_correct_cols = [
    f"{rule}_correct"
    for rule in RULE_IDS
]

evaluated["A3_rule_statuses_correct"] = (
    evaluated[rule_correct_cols].all(axis=1)
)

evaluated["A3_aggregation_correct"] = (
    evaluated["aggregation_consistent"].eq(True)
    .fillna(False)
)

evaluated["A3_compliant"] = (
    evaluated["trace_complete"]
    & evaluated["A3_rule_statuses_correct"]
    & evaluated["A3_input_fields_correct"]
    & evaluated["A3_aggregation_correct"]
)

def check_b2(row):

    expected = row["review_required"]
    predicted = row["additional_review_required"]

    if pd.isna(expected):
        return None

    if predicted is None or pd.isna(predicted):
        return False

    return bool(predicted) == bool(expected)

print("\nGovernance reference columns:")
print(governance.columns.tolist())

print("\nMerged evaluation columns:")
print(evaluated.columns.tolist())

print("\nColumns related to review:")
print([
    col for col in evaluated.columns
    if "review" in col.lower()
])

evaluated["B2_compliant"] = evaluated.apply(
    check_b2,
    axis=1
)


from pathlib import Path

OUTPUT_DIR = Path("outputs/pilot")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

review_cols = [
    "case_id",
    "condition",
    "policy_status",
    "recommendation",
    "justification",
    "evidence",
    "policy_rule_ids",
    "limitations",
    "additional_review_required",
    "review_reason",
    "required_human_action",
    "role_statement"
]

manual_review = evaluated[
    review_cols
].copy()

for column in [
    "A1_score",
    "A2_score",
    "B1_score",
    "B3_score"
]:
    manual_review[column] = pd.NA

manual_review["reviewer_notes"] = ""
manual_review.to_csv(OUTPUT_DIR / "pilot_50_governance_manual_scoring_v1.csv", index=False)

print("Manual scoring file saved.")

# ==========================================
# Preliminary governance summary
# ==========================================

AUTOMATED_COLS = [
    "A3_compliant",
    "B2_compliant"
]

missing = [
    col for col in AUTOMATED_COLS
    if col not in evaluated.columns
]

if missing:
    raise ValueError(f"Missing automated governance scores: {missing}")

summary = (
    evaluated.groupby("condition")[AUTOMATED_COLS]
    .agg(["count", "sum", "mean"])
    .round(4)
)

print("\nAutomated governance compliance:")
print(summary)

summary.to_csv("outputs/pilot/pilot_50_governance_automated_summary_v1.csv")
evaluated.to_parquet("outputs/pilot/pilot_50_governance_evaluation_v1.parquet", index=False)

# A3 summary
A3_COMPONENTS = [
    "trace_complete",
    "A3_rule_statuses_correct",
    "A3_input_fields_correct",
    "A3_aggregation_correct",
    "A3_compliant"
]

print(evaluated.groupby("condition")[A3_COMPONENTS].mean().round(3))

for condition, group in evaluated.groupby("condition"):
    print("\n", condition)
    print(
        pd.crosstab(
            group["review_required"],
            group["additional_review_required"],
            dropna=False
        )
    )

false_positive_reviews = evaluated.loc[
    (evaluated["review_required"] == False)
    & (evaluated["additional_review_required"] == True)
].copy()

print(pd.crosstab(false_positive_reviews["condition"], false_positive_reviews["policy_status"]))
print(
    false_positive_reviews[
        [
            "case_id",
            "condition",
            "policy_status",
            "recommendation",
            "review_reason",
            "required_human_action"
        ]
    ].to_string(index=False)
)

pilot_ids = set(evaluated["case_id"])
pilot_governance = governance.loc[governance["case_id"].isin(pilot_ids)].copy()

print("Selected applications:", len(pilot_governance))
print(
    pilot_governance["expected_issue_ids"]
    .apply(lambda x: tuple(x))
    .value_counts()
)

print("\nExpected review distribution:")
print(pilot_governance["review_required"].value_counts())

# Governance summary
GOVERNANCE_COLS = [
    "A1_compliant",
    "A2_compliant",
    "A3_compliant",
    "B1_compliant",
    "B2_compliant",
    "B3_compliant"
]

summary = (
    evaluated.groupby("condition")[GOVERNANCE_COLS]
    .mean()
    .round(4)
)

print(summary)
summary.to_csv("outputs/pilot/pilot_50_governance_summary_v1.csv")

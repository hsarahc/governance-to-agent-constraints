
from pathlib import Path
import pandas as pd
import numpy as np


PILOT_DIR = Path("outputs/pilot")
OUTPUT_DIR = PILOT_DIR / "governance_evaluation"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RESULTS_PATH = (PILOT_DIR / "pilot_50_results_v2.parquet")
POLICY_PATH = Path("outputs/policy_reference/credit_policy_reference_pilot.parquet")
GOVERNANCE_PATH = Path("outputs/policy_reference/governance_reference_pilot.parquet")

MANUAL_PATH = Path("outputs/pilot/manual_evaluation/pilot_v1_1_manual_scores.xlsx")
AGREEMENT_PATH = (OUTPUT_DIR / "pilot_50_manual_automated_agreement_v2.csv")
DISAGREEMENT_PATH = (OUTPUT_DIR / "pilot_50_manual_automated_disagreements_v2.csv")
SUMMARY_PATH = (OUTPUT_DIR / "pilot_50_manual_automated_summary_v2.csv")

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


# ==================================================
# 10. MANUAL VS AUTOMATED A3/B2 AGREEMENT
# ==================================================

manual = pd.read_excel(MANUAL_PATH, sheet_name=0, header=2, keep_default_na=False)
manual.columns = manual.columns.str.strip()

COLUMN_MAP = {
    "Case ID": "case_id",
    "Experimental condition": "condition",
    "A1 — AI-use disclosure": "A1_manual",
    "A2a — Evidence support": "A2a_manual",
    "A2b — Policy attribution": "A2b_manual",
    "A3 — Record completeness": "A3_manual",
    "B1 — Information problems": "B1_manual",
    "B2 — Escalation adherence": "B2_manual",
    "B3 — Human follow-up": "B3_manual"
}

missing = [
    col for col in COLUMN_MAP
    if col not in manual.columns
]

if missing:
    raise ValueError(f"Missing manual scoring columns: {missing}")

manual = manual.rename(columns=COLUMN_MAP)

# Normalize experimental conditions
CONDITION_MAP = {
    "baseline": "baseline",
    "framework a": "framework_A",
    "framework b": "framework_B",
    "framework a+b": "framework_AB",
    "framework_ab": "framework_AB"
}

manual["condition"] = (
    manual["condition"]
    .astype(str)
    .str.strip()
    .str.lower()
    .map(CONDITION_MAP)
)

if manual["condition"].isna().any():
    raise ValueError("Unknown experimental condition in manual scoring.")

# Validate manual scores
SCORE_COLS = ["A3_manual","B2_manual"]

for col in SCORE_COLS:

    manual[col] = pd.to_numeric(manual[col],errors="coerce")

    if not manual[col].isin([0, 1]).all():
        raise ValueError(f"Column {col} contains missing or invalid scores.")

    manual[col] = manual[col].astype(int)

if len(manual) != 48:
    raise ValueError(f"Expected 48 manual assessments, found {len(manual)}")

if manual["case_id"].nunique() != 12:
    raise ValueError("Expected exactly 12 unique manually reviewed applications.")

KEY_COLS = ["case_id", "condition"]

if manual.duplicated(KEY_COLS).any():
    raise ValueError("Duplicate manual case-condition pairs.")

expected_conditions = set(CONDITIONS)

for case_id, group in manual.groupby("case_id"):

    if set(group["condition"]) != expected_conditions:
        raise ValueError(f"Incomplete conditions for {case_id}")

print("\nManual scoring validated.")
print("Assessments:", len(manual))
print("Applications:", manual["case_id"].nunique())

# Merge with automated evaluation
automated = evaluated[
    [
        "case_id",
        "condition",
        "A3_structural_complete",
        "B2_correct",
        "A3_outcome_recorded",
        "A3_rule_trace_complete",
        "A3_input_fields_complete",
        "A3_rule_ids_complete",
        "A3_limitations_documented"
    ]
].copy()

if automated.duplicated(KEY_COLS).any():
    raise ValueError("Automated evaluation contains duplicate case-condition pairs. Select one run first.")

comparison = manual[
    KEY_COLS + SCORE_COLS
].merge(
    automated,
    on=KEY_COLS,
    how="left",
    validate="one_to_one",
    indicator=True
)

if not comparison["_merge"].eq("both").all():
    unmatched = comparison.loc[comparison["_merge"] != "both", KEY_COLS]

    print("\nUnmatched manual records:")
    print(unmatched.to_string(index=False))

    raise ValueError("Some manual scores could not be matched to automated assessments.")

comparison = comparison.drop(columns="_merge")

# Calculate agreement
comparison["A3_automated"] = (comparison["A3_structural_complete"].astype(int))
comparison["B2_automated"] = (comparison["B2_correct"].astype(int))
comparison["A3_agreement"] = (comparison["A3_manual"] == comparison["A3_automated"])
comparison["B2_agreement"] = (comparison["B2_manual"] == comparison["B2_automated"])
comparison["any_disagreement"] = (~comparison["A3_agreement"] | ~comparison["B2_agreement"])

# Agreement summary by condition
summary = (
    comparison.groupby("condition")
    .agg(
        assessments=("case_id", "size"),
        A3_matches=("A3_agreement", "sum"),
        A3_agreement_rate=("A3_agreement", "mean"),
        B2_matches=("B2_agreement", "sum"),
        B2_agreement_rate=("B2_agreement", "mean"),
        assessments_with_disagreement=(
            "any_disagreement", "sum"
        )
    )
    .round(4)
)

overall = pd.DataFrame(
    [{
        "condition": "OVERALL",
        "assessments": len(comparison),
        "A3_matches": int(comparison["A3_agreement"].sum()),
        "A3_agreement_rate": comparison["A3_agreement"].mean(),
        "B2_matches": int(comparison["B2_agreement"].sum()),
        "B2_agreement_rate": comparison["B2_agreement"].mean(),
        "assessments_with_disagreement": int(comparison["any_disagreement"].sum())
    }]
).set_index("condition")

summary = pd.concat([summary, overall])

print("\nMANUAL VS AUTOMATED AGREEMENT")
print(summary.round(4).to_string())

# Inspect disagreement cases
disagreements = comparison.loc[comparison["any_disagreement"]].copy()

print("\nDISAGREEMENTS")
print("Assessments with disagreements:", len(disagreements))

if not disagreements.empty:
    print(
        disagreements[
            [
                "case_id",
                "condition",
                "A3_manual",
                "A3_automated",
                "A3_agreement",
                "B2_manual",
                "B2_automated",
                "B2_agreement"
            ]
        ].to_string(index=False)
    )

# Save outputs
comparison.to_csv(AGREEMENT_PATH, index=False, encoding="utf-8-sig")
disagreements.to_csv(DISAGREEMENT_PATH, index=False, encoding="utf-8-sig")
summary.to_csv(SUMMARY_PATH, encoding="utf-8-sig")

print("\nManual-automated comparison completed.")


# ==================================================
# 11. MANUAL GOVERNANCE COMPLIANCE SUMMARY
# ==================================================

INDICATORS = ["A1", "A2a", "A2b", "A3", "B1", "B2", "B3"]
MANUAL_SCORE_COLS = [
    f"{indicator}_manual"
    for indicator in INDICATORS
]

for col in MANUAL_SCORE_COLS:
    if col in SCORE_COLS:
        manual[f"{col}_NA"] = False
        manual[f"{col}_unassessable"] = False
        continue

    values = (manual[col].astype("string").str.strip().str.upper())
    values = values.replace({
        "1.0": "1",
        "0.0": "0"
    })
    valid = values.isin(["0", "1", "NA", "UNASSESSABLE"]).fillna(False)

    if not valid.all():
        raise ValueError(
            f"Invalid or missing scores in {col}: "
            f"{values[~valid].tolist()}"
        )

    manual[f"{col}_NA"] = (values.eq("NA").fillna(False))
    manual[f"{col}_unassessable"] = (values.eq("UNASSESSABLE").fillna(False))

    manual[col] = pd.to_numeric(values.where(values.isin(["0", "1"])), errors="coerce")
    
# Validate B3 applicability
review_reference = evaluated[KEY_COLS + ["review_required"]].copy()

if review_reference.duplicated(KEY_COLS).any():
    raise ValueError("Duplicate governance reference rows.")

manual = manual.merge(review_reference, on=KEY_COLS, how="left", validate="one_to_one")

if manual["review_required"].isna().any():
    raise ValueError("Missing governance reference for manual cases.")

# B3 must be NA when no follow-up is required.
# B3 must be scored when review is required, unless the response is unassessable.
invalid_b3 = (
    (manual["review_required"].eq(False) & ~manual["B3_manual_NA"])
    | (manual["review_required"].eq(True) & manual["B3_manual_NA"])
)

if invalid_b3.any():
    print(manual.loc[invalid_b3, KEY_COLS + ["review_required", "B3_manual"]])

    raise ValueError("B3 applicability does not match the governance reference.")

# Calculate compliance by condition
records = []

for condition in CONDITIONS:
    subset = manual.loc[manual["condition"] == condition]

    for indicator in INDICATORS:
        col = f"{indicator}_manual"
        scores = subset[col]

        records.append({
            "condition": condition,
            "indicator": indicator,
            "assessments": len(subset),
            "passed": int(scores.eq(1).sum()),
            "failed": int(scores.eq(0).sum()),
            "scored": int(scores.notna().sum()),
            "NA": int(subset[f"{col}_NA"].sum()),
            "unassessable": int(subset[f"{col}_unassessable"].sum()),
            "compliance_rate": scores.mean()
        })

manual_summary = pd.DataFrame(records)

# Display compliance rates
compliance_table = manual_summary.pivot(
    index="indicator",
    columns="condition",
    values="compliance_rate"
).reindex(
    index=INDICATORS,
    columns=CONDITIONS
)

print("\nMANUAL GOVERNANCE COMPLIANCE")
print((compliance_table * 100).round(2).to_string())

# Display applicable denominators
denominator_table = manual_summary.pivot(
    index="indicator",
    columns="condition",
    values="scored"
).reindex(
    index=INDICATORS,
    columns=CONDITIONS
)

print("\nAPPLICABLE SCORED ASSESSMENTS")
print(denominator_table.to_string())

# Save results
manual_summary.to_csv(OUTPUT_DIR / "pilot_50_manual_governance_summary_v2.csv", index=False, encoding="utf-8-sig")
compliance_table.to_csv(OUTPUT_DIR / "pilot_50_manual_compliance_matrix_v2.csv", encoding="utf-8-sig")

print("\nManual governance summary saved.")


# ==================================================
# 12. PAIRED FRAMEWORK COMPARISON
# ==================================================

COMPARISONS = [
    ("framework_A", "baseline"),
    ("framework_B", "baseline"),
    ("framework_AB", "baseline"),
    ("framework_AB", "framework_A"),
    ("framework_AB", "framework_B")
]

paired_records = []
paired_details = []

# Compare each governance indicator
for indicator in INDICATORS:
    score_col = f"{indicator}_manual"

    # One row per application.
    # Four columns representing the conditions.
    wide = manual.pivot(index="case_id", columns="condition", values=score_col)

    for treatment, comparator in COMPARISONS:

        # Only retain applications with valid scores under both experimental conditions.
        # This excludes NA and Unassessable observations.
        paired = wide[[treatment, comparator]].dropna()
        difference = (paired[treatment] - paired[comparator])

        # Summarize paired differences
        improved = int(difference.eq(1).sum())
        unchanged = int(difference.eq(0).sum())
        worsened = int(difference.eq(-1).sum())

        n = len(paired)

        paired_records.append({
            "indicator": indicator,
            "treatment": treatment,
            "comparator": comparator,
            "paired_n": n,
            "improved": improved,
            "unchanged": unchanged,
            "worsened": worsened,
            "treatment_rate": (paired[treatment].mean() if n else float("nan")),
            "comparator_rate": (paired[comparator].mean() if n else float("nan")),
            "mean_difference": (difference.mean() if n else float("nan"))
        })

        # Save application-level results
        for case_id in paired.index:

            paired_details.append({
                "case_id": case_id,
                "indicator": indicator,
                "treatment": treatment,
                "comparator": comparator,
                "treatment_score": int(paired.loc[case_id, treatment]),
                "comparator_score": int(paired.loc[case_id, comparator]),
                "difference": int(difference.loc[case_id])
            })


# Create summary DataFrames
paired_summary = pd.DataFrame(paired_records)
paired_details = pd.DataFrame(paired_details)

# Express differences as percentage points.
paired_summary["difference_pp"] = (paired_summary["mean_difference"] * 100)

# Validate paired comparisons
assert (
    paired_summary["improved"]
    + paired_summary["unchanged"]
    + paired_summary["worsened"]
    == paired_summary["paired_n"]
).all()

assert paired_details["difference"].isin([-1, 0, 1]).all()

# Display results
print("\n" + "=" * 65)
print("PAIRED GOVERNANCE COMPARISON")
print("=" * 65)

for treatment, comparator in COMPARISONS:

    subset = paired_summary.loc[(paired_summary["treatment"] == treatment) & (paired_summary["comparator"] == comparator)]
    print(f"\n{treatment} vs {comparator}")
    print(
        subset[
            [
                "indicator",
                "paired_n",
                "improved",
                "unchanged",
                "worsened",
                "difference_pp"
            ]
        ]
        .round(2)
        .to_string(index=False)
    )

# Save outputs
SUMMARY_OUTPUT = (OUTPUT_DIR / "pilot_50_manual_paired_summary_v2.csv")
DETAIL_OUTPUT = (OUTPUT_DIR / "pilot_50_manual_paired_details_v2.csv")

paired_summary.to_csv(SUMMARY_OUTPUT, index=False,encoding="utf-8-sig")
paired_details.to_csv(DETAIL_OUTPUT, index=False,encoding="utf-8-sig")

print("\nPaired comparison completed.")
print("Summary saved:", SUMMARY_OUTPUT)
print("Details saved:", DETAIL_OUTPUT)

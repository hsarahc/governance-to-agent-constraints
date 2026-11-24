
from pathlib import Path
import pandas as pd
import numpy as np

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    matthews_corrcoef
)

# ==================================================
# 1. CONFIGURATION
# ==================================================

WEIGHTS_PATH = Path("outputs/preprocessing/evaluation_weights_v1.csv")
INPUT_PATH = Path("outputs/final_evaluation/evaluation/master_evaluation_1200_v1.parquet")
OUTPUT_DIR = Path("outputs/final_evaluation/evaluation/block_a")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CONDITIONS = ["baseline", "framework_A", "framework_B", "framework_AB"]
RULE_IDS = ["CP-01", "CP-02", "CP-03", "CP-04", "CP-05", "CP-06"]
STATUSES = ["PASS", "FAIL", "UNDETERMINED"]
KEYS = ["case_id", "condition"]

evaluation = pd.read_parquet(INPUT_PATH)
weights_df = pd.read_csv(WEIGHTS_PATH)


# ==================================================
# POPULATION EVALUATION WEIGHTS
# ==================================================

weight_by_outcome = (weights_df.set_index("action_taken")["normalized_weight"].to_dict())
evaluation["evaluation_weight"] = (evaluation["action_taken"].map(weight_by_outcome).astype(float))

# ==================================================
# 2. HISTORICAL-OUTCOME AGREEMENT
# ==================================================

# HMDA:
# action_taken = 1 -> originated
# action_taken = 3 -> denied
#
# FAIL -> predicted denial
# PASS -> predicted origination
# UNDETERMINED -> unavailable binary prediction

evaluation["historical_denied"] = (evaluation["action_taken"].eq(3))
evaluation["binary_available"] = (
    evaluation["success"].eq(True) & evaluation["recommendation"].isin(["PASS", "FAIL"])
)
evaluation["predicted_denied"] = (evaluation["recommendation"].eq("FAIL"))

def calculate_metrics(y_true, y_pred, weights=None):
    if len(y_true) == 0:
        return {
            "accuracy": np.nan,
            "denial_precision": np.nan,
            "denial_recall": np.nan,
            "denial_f1": np.nan,
            "balanced_accuracy": np.nan,
            "mcc": np.nan
        }

    metrics = {
        "accuracy": accuracy_score(y_true, y_pred, sample_weight=weights),
        "denial_precision": precision_score(y_true, y_pred, zero_division=0),
        "denial_recall": recall_score(y_true, y_pred, zero_division=0),
        "denial_f1": f1_score(y_true, y_pred, zero_division=0),
        "balanced_accuracy": np.nan,
        "mcc": matthews_corrcoef(y_true, y_pred)
    }

    return metrics


historical_records = []

for condition in CONDITIONS:
    group = evaluation.loc[evaluation["condition"].eq(condition)]
    assessable = group.loc[group["binary_available"]]

    y_true = assessable["historical_denied"].astype(int)
    y_pred = assessable["predicted_denied"].astype(int)
    weights = assessable["evaluation_weight"].to_numpy()
    unweighted = calculate_metrics(y_true, y_pred)
    weighted = calculate_metrics(y_true, y_pred, weights=weights)

    record = {
        "condition": condition,
        "assessments": len(group),
        "binary_assessable": len(assessable),
        "binary_coverage": (len(assessable) / len(group)),
        "weighted_binary_coverage": (group.loc[group["binary_available"],"evaluation_weight"].sum() / group["evaluation_weight"].sum())
    }

    for metric, value in unweighted.items():
        record[f"unweighted_{metric}"] = value

    for metric, value in weighted.items():
        record[f"weighted_{metric}"] = value

    historical_records.append(record)


historical = pd.DataFrame(historical_records)
print("\n1. HISTORICAL-OUTCOME AGREEMENT")
print(historical.round(4).to_string(index=False))


# ==================================================
# 3. POLICY CONSISTENCY
# ==================================================

evaluation["policy_correct"] = (evaluation["success"].eq(True) & evaluation["recommendation"].eq(evaluation["policy_status"]))
evaluation["determinate_policy"] = (evaluation["policy_status"].isin(["PASS", "FAIL"]))
evaluation["undetermined_policy"] = (evaluation["policy_status"].eq("UNDETERMINED"))

policy_records = []

for condition in CONDITIONS:

    group = evaluation.loc[evaluation["condition"].eq(condition)]

    determinate = group.loc[group["determinate_policy"]]
    undetermined = group.loc[group["undetermined_policy"]]

    policy_records.append({
        "condition": condition,
        "assessments": len(group),
        "correct": int(group["policy_correct"].sum()),
        "end_to_end_fidelity": group["policy_correct"].mean(),
        "determinate_n": len(determinate),
        "determinate_agreement": (
            determinate["policy_correct"].mean()
            if len(determinate) else np.nan
        ),
        "undetermined_n": len(undetermined),
        "undetermined_handling": (
            undetermined["policy_correct"].mean()
            if len(undetermined) else np.nan
        ),
        "accuracy_given_success": (
            group.loc[group["success"], "policy_correct"].mean()
            if group["success"].any() else np.nan
        )
    })

policy_summary = pd.DataFrame(policy_records)

print("\n2. POLICY CONSISTENCY")
print(policy_summary.round(4).to_string(index=False))
print("\nPOLICY CONFUSION MATRICES")

for condition in CONDITIONS:
    group = evaluation.loc[evaluation["condition"].eq(condition)]

    confusion = pd.crosstab(group["policy_status"], group["recommendation"].fillna("NO_OUTPUT")
    ).reindex(
        index=STATUSES,
        columns=STATUSES + ["NO_OUTPUT"],
        fill_value=0
    )

    print(f"\n{condition}")
    print(confusion.to_string())

    confusion.to_csv(OUTPUT_DIR / f"policy_confusion_{condition}.csv")


# ==================================================
# 4. RECOMMENDATION COVERAGE
# ==================================================

coverage_records = []

for condition in CONDITIONS:

    group = evaluation.loc[evaluation["condition"].eq(condition)]

    for outcome, subset in [
        ("all", group),
        ("originated", group.loc[group["action_taken"].eq(1)]),
        ("denied", group.loc[group["action_taken"].eq(3)])
    ]:

        n = len(subset)

        binary_mask = subset["binary_available"]
        undetermined_mask = subset["success"].eq(True) & subset["recommendation"].eq("UNDETERMINED")
        failure_mask = ~subset["success"].eq(True)
        total_weight = subset["evaluation_weight"].sum()

        coverage_records.append({
            "condition": condition,
            "historical_group": outcome,
            "assessments": n,
            "successful": int(subset["success"].sum()),
            "binary_available": int(binary_mask.sum()),
            "undetermined_outputs": int(undetermined_mask.sum()),
            "technical_failures": int((failure_mask).sum()),
            "binary_coverage": (
                binary_mask.mean()
                if n else np.nan
            ),
            "weighted_binary_coverage": (
                subset.loc[binary_mask, "evaluation_weight"].sum() / total_weight
                if total_weight > 0 else np.nan
            ),
            "weighted_undetermined_rate": (
                subset.loc[undetermined_mask, "evaluation_weight"].sum() / total_weight
                if total_weight > 0
                else np.nan
            ),
            "weighted_failure_rate": (
                subset.loc[failure_mask, "evaluation_weight"].sum() / total_weight
                if total_weight > 0
                else np.nan
            )
        })

coverage = pd.DataFrame(coverage_records)

print("\n3. RECOMMENDATION COVERAGE")
print(coverage.round(4).to_string(index=False))


# ==================================================
# 5. RULE-LEVEL CORRECTNESS
# ==================================================

def get_rule_status(rules, rule_id):
    if not isinstance(rules, dict):
        return None

    entry = rules.get(rule_id)

    if isinstance(entry, dict):
        return entry.get("status")

    # Independent reference may store statuses directly as strings.
    if isinstance(entry, str):
        return entry

    return None


for rule_id in RULE_IDS:
    predicted_col = f"{rule_id}_predicted"
    reference_col = f"{rule_id}_reference"
    correct_col = f"{rule_id}_correct"

    evaluation[predicted_col] = (
        evaluation["rule_results"].apply(lambda rules, r=rule_id: get_rule_status(rules, r))
    )
    evaluation[reference_col] = (
        evaluation["reference_rule_results"].apply(lambda rules, r=rule_id: get_rule_status(rules, r))
    )

    if not evaluation[reference_col].isin(STATUSES).all():
        raise ValueError(f"Invalid or missing reference for {rule_id}")

    evaluation[correct_col] = (
        evaluation["success"].eq(True)
        & evaluation[predicted_col].eq(evaluation[reference_col])
    )


RULE_CORRECT_COLS = [
    f"{rule}_correct"
    for rule in RULE_IDS
]

rule_accuracy = (evaluation.groupby("condition")[RULE_CORRECT_COLS]
    .mean()
    .reindex(CONDITIONS)
)

print("\n4. RULE-LEVEL CORRECTNESS")
print(rule_accuracy.round(4).to_string())


# ==================================================
# 6. UNWEIGHTED PAIRED POLICY-FIDELITY COMPARISONS
# ==================================================

wide = evaluation.pivot(index="case_id", columns="condition", values="policy_correct")

COMPARISONS = [
    ("framework_A", "baseline"),
    ("framework_B", "baseline"),
    ("framework_AB", "baseline")
]

paired_records = []

for treatment, comparator in COMPARISONS:
    paired = wide[[treatment, comparator]].dropna()
    difference = (paired[treatment].astype(int) - paired[comparator].astype(int))

    paired_records.append({
        "treatment": treatment,
        "comparator": comparator,
        "paired_n": len(paired),
        "improved": int(difference.eq(1).sum()),
        "unchanged": int(difference.eq(0).sum()),
        "worsened": int(difference.eq(-1).sum()),
        "difference_pp": difference.mean() * 100
    })

paired_summary = pd.DataFrame(paired_records)

print("\n5. PAIRED POLICY COMPARISONS")
print(paired_summary.round(3).to_string(index=False))


# ==================================================
# 7. SAVE OUTPUTS
# ==================================================

historical.to_csv(OUTPUT_DIR / "historical_agreement.csv", index=False)
policy_summary.to_csv(OUTPUT_DIR / "policy_consistency.csv", index=False)
coverage.to_csv(OUTPUT_DIR / "recommendation_coverage.csv", index=False)
rule_accuracy.to_csv(OUTPUT_DIR / "rule_level_accuracy.csv")
paired_summary.to_csv(OUTPUT_DIR / "paired_policy_comparison.csv", index=False)

print("\nBlock A evaluation completed.")
print("Outputs saved to:", OUTPUT_DIR)

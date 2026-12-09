
from pathlib import Path
import pandas as pd
import numpy as np

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score,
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

# Population evaluation weights
weight_by_outcome = (weights_df.set_index("action_taken")["normalized_weight"].to_dict())
evaluation["evaluation_weight"] = (evaluation["action_taken"].map(weight_by_outcome).astype(float))

# ==================================================
# 2.1 HISTORICAL-OUTCOME AGREEMENT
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

    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)

    if weights is not None:
        weights = np.asarray(weights, dtype=float)

        if len(weights) != len(y_true):
            raise ValueError("Weight length mismatch.")

        if not np.isfinite(weights).all():
            raise ValueError("Non-finite sample weights.")

        if (weights <= 0).any():
            raise ValueError("Weights must be positive.")

    metrics = {
        "accuracy": accuracy_score(y_true, y_pred, sample_weight=weights),
        "denial_precision": precision_score(y_true, y_pred, sample_weight=weights, zero_division=0),
        "denial_recall": recall_score(y_true, y_pred, sample_weight=weights, zero_division=0),
        "denial_f1": f1_score(y_true, y_pred, sample_weight=weights, zero_division=0),
        "balanced_accuracy": np.nan,
        "mcc": matthews_corrcoef(y_true, y_pred, sample_weight=weights)
    }

    if len(np.unique(y_true)) == 2:
        metrics["balanced_accuracy"] = (balanced_accuracy_score(y_true, y_pred, sample_weight=weights))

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
# 2.2 LOGISTIC REGRESSION HISTORICAL AGREEMENT
# ==================================================

# One row per application.
lr_eval = (
    evaluation[["case_id", "action_taken", "lr_predicted_denied", "evaluation_weight"]]
    .drop_duplicates("case_id")
    .copy()
)

y_true = (lr_eval["action_taken"].eq(3).astype(int))
y_pred = (lr_eval["lr_predicted_denied"].astype(int))
weights = (lr_eval["evaluation_weight"].to_numpy())

lr_unweighted = calculate_metrics(y_true, y_pred)
lr_weighted = calculate_metrics(y_true, y_pred, weights=weights)

lr_record = {
    "condition": "logistic_regression",
    "assessments": len(lr_eval),
    "binary_assessable": len(lr_eval),
    "binary_coverage": 1.0,
    "weighted_binary_coverage": 1.0
}

for metric, value in lr_unweighted.items():
    lr_record[f"unweighted_{metric}"] = value

for metric, value in lr_weighted.items():
    lr_record[f"weighted_{metric}"] = value

historical = pd.concat([historical, pd.DataFrame([lr_record])], ignore_index=True)

print("\nHISTORICAL AGREEMENT INCLUDING LOGISTIC REGRESSION")
print(historical.round(4).to_string(index=False))

# ==================================================
# 2.3 END-TO-END HISTORICAL AGREEMENT
# ==================================================

# A correct binary recommendation receives 1.
# Incorrect recommendations, UNDETERMINED, missing outputs and technical failures receive 0.

evaluation["historical_correct_e2e"] = (
    evaluation["binary_available"]
    & evaluation["historical_denied"].eq(
        evaluation["predicted_denied"]
    )
).fillna(False)

e2e_records = []

for condition in CONDITIONS:
    group = evaluation.loc[evaluation["condition"].eq(condition)]

    scores = group["historical_correct_e2e"].astype(int)
    weights = group["evaluation_weight"].to_numpy(dtype=float)

    e2e_records.append({
        "condition": condition,
        "assessments": len(group),
        "correct_binary_recommendations": int(scores.sum()),
        "unweighted_e2e_agreement": (scores.mean()),
        "weighted_e2e_agreement": (np.average(scores, weights=weights))
    })

# Logistic regression: one prediction per application.
lr_eval = evaluation[
    [
        "case_id",
        "action_taken",
        "lr_predicted_denied",
        "evaluation_weight"
    ]
].drop_duplicates("case_id")

lr_correct = (lr_eval["lr_predicted_denied"].astype(int) == lr_eval["action_taken"].eq(3).astype(int))

e2e_records.append({
    "condition": "logistic_regression",
    "assessments": len(lr_eval),
    "correct_binary_recommendations": int(lr_correct.sum()),
    "unweighted_e2e_agreement": (lr_correct.mean()),
    "weighted_e2e_agreement": (np.average(lr_correct.astype(int), weights=lr_eval["evaluation_weight"]))
})

e2e_summary = pd.DataFrame(e2e_records)

print("\nEND-TO-END HISTORICAL AGREEMENT")
print(e2e_summary.round(4).to_string(index=False))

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

RULE_CORRECT_COLS = [f"{rule}_correct" for rule in RULE_IDS]

rule_accuracy = (evaluation.groupby("condition")[RULE_CORRECT_COLS]
    .mean()
    .reindex(CONDITIONS)
)

print("\n4. RULE-LEVEL CORRECTNESS")
print(rule_accuracy.round(4).to_string())

# ==================================================
# 6.1 UNWEIGHTED PAIRED POLICY-FIDELITY COMPARISONS
# ==================================================

wide = evaluation.pivot(index="case_id", columns="condition", values="policy_correct")

COMPARISONS = [
    ("framework_A", "baseline"),
    ("framework_B", "baseline"),
    ("framework_AB", "baseline"),
    ("framework_AB", "framework_A"),
    ("framework_AB", "framework_B")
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
# 6.2 PAIRED END-TO-END HISTORICAL COMPARISON
# ==================================================

wide_e2e = evaluation.pivot(
    index="case_id",
    columns="condition",
    values="historical_correct_e2e"
)
weights_by_case = (
    evaluation[["case_id", "evaluation_weight"]]
    .drop_duplicates("case_id")
    .set_index("case_id")["evaluation_weight"]
)
paired_e2e_records = []

for treatment, comparator in COMPARISONS:
    paired = wide_e2e[[treatment, comparator]].dropna()

    if len(paired) != 1200:
        raise ValueError("Paired comparison must contain all 1200 applications.")

    difference = (paired[treatment].astype(int) - paired[comparator].astype(int))
    weights = weights_by_case.loc[paired.index].to_numpy()

    paired_e2e_records.append({
        "treatment": treatment,
        "comparator": comparator,
        "paired_n": len(paired),
        "improved": int(difference.eq(1).sum()),
        "unchanged": int(difference.eq(0).sum()),
        "worsened": int(difference.eq(-1).sum()),
        "unweighted_difference_pp": (difference.mean() * 100),
        "weighted_difference_pp": (np.average(difference, weights=weights) * 100)
    })

paired_e2e = pd.DataFrame(paired_e2e_records)

print("\nPAIRED END-TO-END HISTORICAL COMPARISON")
print(paired_e2e.round(3).to_string(index=False))

# ==================================================
# 6.3 PAIRED, OUTCOME-STRATIFIED BOOTSTRAP
# ==================================================

N_BOOTSTRAP = 5000
BOOTSTRAP_SEED = 2026
CI_LEVEL = 0.95

rng = np.random.default_rng(BOOTSTRAP_SEED)

BOOTSTRAP_METRICS = {
    "policy_fidelity": {
        "score_col": "policy_correct",
        "weighted": False
    },
    "historical_agreement": {
        "score_col": "historical_correct_e2e",
        "weighted": True
    }
}

# Retrieve one historical outcome and weight per application.
case_info = (
    evaluation[["case_id", "action_taken", "evaluation_weight"]]
    .drop_duplicates("case_id")
    .set_index("case_id")
)

weights = case_info["evaluation_weight"].to_numpy(dtype=float)
outcomes = case_info["action_taken"].to_numpy()

# Identify sampling strata
originated_idx = np.flatnonzero(outcomes == 1)
denied_idx = np.flatnonzero(outcomes == 3)

# Generate bootstrap samples once.
# Reuse identical samples across metrics and comparisons.
bootstrap_indices = np.empty((N_BOOTSTRAP, len(case_info)), dtype=int)

# Bootstrap repetitions
for b in range(N_BOOTSTRAP):
    # Sample within historical-outcome strata, with replacement.
    sampled_originated = rng.choice(
        originated_idx,
        size=len(originated_idx),
        replace=True
    )
    sampled_denied = rng.choice(
        denied_idx,
        size=len(denied_idx),
        replace=True
    )
    bootstrap_indices[b] = np.concatenate([
        sampled_originated,
        sampled_denied
    ])

# Calculate observed differences
bootstrap_results = []

for metric, config in BOOTSTRAP_METRICS.items():
    # One row per application, four experimental condition columns.
    wide_scores = evaluation.pivot(
        index="case_id",
        columns="condition",
        values=config["score_col"]
    )
    # Align scores with application metadata.
    wide_scores = wide_scores.loc[case_info.index, CONDITIONS]

    if not wide_scores.isin([0, 1]).all().all():
        raise ValueError(f"Missing or invalid scores for {metric}.")

    scores = wide_scores.astype(int).to_numpy()


    for treatment, comparator in COMPARISONS:
        treatment_idx = CONDITIONS.index(treatment)
        comparator_idx = CONDITIONS.index(comparator)

        # Application-level paired difference:
        # +1 = treatment improved
        #  0 = unchanged
        # -1 = treatment worsened
        differences = (scores[:, treatment_idx] - scores[:, comparator_idx])

        # Calculate observed difference
        if config["weighted"]:
            observed_difference = np.average(differences, weights=weights)
        else:
            observed_difference = differences.mean()

        bootstrap_differences = np.empty(N_BOOTSTRAP, dtype=float)

        # Bootstrap repetitions
        for b in range(N_BOOTSTRAP):
            # Keep application-level pairing.
            sampled_idx = bootstrap_indices[b]

            if config["weighted"]:
                bootstrap_differences[b] = np.average(differences[sampled_idx], weights=weights[sampled_idx])
            else:
                bootstrap_differences[b] = differences[sampled_idx].mean()

        unique_estimates = len(np.unique(np.round(bootstrap_differences, 12)))
        bootstrap_se = bootstrap_differences.std(ddof=1)
        if unique_estimates == 1:
            raise ValueError(
                f"Degenerate bootstrap distribution: "
                f"{metric}, {treatment} vs {comparator}"
            )
        print(
            f"{metric} | {treatment} vs {comparator}: "
            f"{unique_estimates} unique bootstrap estimates"
        )

        # Calculate percentile interval
        alpha = 1 - CI_LEVEL
        ci_lower, ci_upper = np.quantile(bootstrap_differences, [alpha / 2, 1 - alpha / 2])

        bootstrap_results.append({
            "metric": metric,
            "weighted": config["weighted"],
            "treatment": treatment,
            "comparator": comparator,
            "paired_n": len(differences),
            "bootstrap_repetitions": N_BOOTSTRAP,
            "observed_difference_pp": observed_difference * 100,
            "ci_lower_pp": ci_lower * 100,
            "ci_upper_pp": ci_upper * 100,
            "bootstrap_se_pp": bootstrap_se * 100,
            "unique_bootstrap_estimates": unique_estimates,
            "ci_excludes_zero": bool(ci_lower > 0 or ci_upper < 0)
        })

bootstrap_summary = pd.DataFrame(bootstrap_results)

print("\nPAIRED STRATIFIED BOOTSTRAP")
print(bootstrap_summary.round(3).to_string(index=False))

# Validate bootstrap point estimates
comparison_keys = ["treatment", "comparator"]

for metric, previous, difference_col in [
    ("policy_fidelity", paired_summary, "difference_pp"),
    ("historical_agreement", paired_e2e, "weighted_difference_pp")
]:

    expected = previous.set_index(comparison_keys)[difference_col]
    observed = bootstrap_summary.loc[
        bootstrap_summary["metric"].eq(metric)
    ].set_index(comparison_keys)["observed_difference_pp"]

# ==================================================
# 7. SAVE OUTPUTS
# ==================================================

historical.to_csv(OUTPUT_DIR / "historical_agreement.csv", index=False)
e2e_summary.to_csv(OUTPUT_DIR / "end_to_end_historical_agreement.csv", index=False)
policy_summary.to_csv(OUTPUT_DIR / "policy_consistency.csv", index=False)
coverage.to_csv(OUTPUT_DIR / "recommendation_coverage.csv", index=False)
rule_accuracy.to_csv(OUTPUT_DIR / "rule_level_accuracy.csv")
paired_summary.to_csv(OUTPUT_DIR / "paired_policy_comparison.csv", index=False)
paired_e2e.to_csv(OUTPUT_DIR / "paired_end_to_end_historical.csv", index=False)

# Save policy-fidelity bootstrap results
bootstrap_summary.loc[bootstrap_summary["metric"].eq("policy_fidelity")].to_csv(
    OUTPUT_DIR / "paired_e2e_policy_bootstrap_95ci.csv",
    index=False
)
# Save weighted historical-agreement bootstrap results
bootstrap_summary.loc[bootstrap_summary["metric"].eq("historical_agreement")].to_csv(
    OUTPUT_DIR / "paired_e2e_bootstrap_95ci.csv",
    index=False
)

print("\nBlock A evaluation completed.")
print("Outputs saved to:", OUTPUT_DIR)


import pandas as pd
import json
from pathlib import Path

OUTPUT_DIR = Path("outputs/logistic_regression")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_parquet("data/processed/hmda_master_v1.parquet")

manifest = pd.read_parquet("outputs/logistic_regression/train_validation_assignments.parquet")
train_ids = manifest.loc[manifest["subset"] == "training","case_id"]
train_df = df.loc[df["case_id"].isin(train_ids)].copy()
validation_ids = manifest.loc[manifest["subset"] == "validation","case_id"]
validation_df = df.loc[df["case_id"].isin(validation_ids)].copy()


NUMERIC_FEATURES = [
    "loan_to_value_ratio",
    "loan_term"
]

CATEGORICAL_FEATURES = [
    "debt_to_income_ratio",
    "total_units",
    "interest_only_payment",
    "negative_amortization",
    "balloon_payment"
]

FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


missing_columns = [
    col for col in FEATURES
    if col not in train_df.columns
]

assert not missing_columns, (
    f"Missing predictor columns: {missing_columns}"
)

assert len(FEATURES) == len(set(FEATURES)), (
    "Duplicate predictors detected."
)


FORBIDDEN = {
    "action_taken",
    "case_id",
    "policy_status",
    "rule_results",
    "review_required",
    "expected_issue_ids",
    "expected_followup_ids",
    "derived_race",
    "derived_ethnicity",
    "derived_sex"
}

assert not set(FEATURES).intersection(FORBIDDEN), (
    "Forbidden predictor detected."
)


X_train = train_df[FEATURES].copy()
X_val = validation_df[FEATURES].copy()

# Binary target: 1 = denied, 0 = originated
y_train = (train_df["action_taken"].astype(int) == 3).astype(int)
y_val = (validation_df["action_taken"].astype(int) == 3).astype(int)


predictor_spec = {
    "version": "1.0",
    "numeric_features": NUMERIC_FEATURES,
    "categorical_features": CATEGORICAL_FEATURES,
    "all_features": FEATURES,
    "target": "historical_denied",
    "target_definition": {
        "0": "Originated",
        "1": "Denied"
    }
}

with open(
    OUTPUT_DIR / "predictor_whitelist.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(predictor_spec, f, indent=4)

print("Predictor whitelist saved.")
print("Number of predictors:", len(FEATURES))
print("Training shape:", X_train.shape)
print("Validation shape:", X_val.shape)

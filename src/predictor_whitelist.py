
import pandas as pd
import json
from pathlib import Path


OUTPUT_DIR = Path("outputs/logistic_regression")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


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

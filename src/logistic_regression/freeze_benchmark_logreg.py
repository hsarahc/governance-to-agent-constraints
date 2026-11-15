
import joblib
import numpy as np
import pandas as pd
import json
from pathlib import Path
import hashlib
from datetime import datetime, timezone

from logistic_regression.preprocessing_pipeline_logreg import prepare_numeric 


OUTPUT_DIR = Path("outputs/logistic_regression")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def sha256_file(path):
    digest = hashlib.sha256()

    with open(path, "rb") as f:
        for chunk in iter(
            lambda: f.read(1024 * 1024),
            b""
        ):
            digest.update(chunk)

    return digest.hexdigest()

df = pd.read_parquet("data/processed/hmda_master_v1.parquet")

manifest = pd.read_parquet("outputs/logistic_regression/train_validation_assignments.parquet")
train_ids = manifest.loc[manifest["subset"] == "training","case_id"]
train_df = df.loc[df["case_id"].isin(train_ids)].copy()
validation_ids = manifest.loc[manifest["subset"] == "validation","case_id"]
validation_df = df.loc[df["case_id"].isin(validation_ids)].copy()

# Load frozen predictor specification
with open(
    OUTPUT_DIR / "predictor_whitelist.json",
    "r",
    encoding="utf-8"
) as f:
    predictor_spec = json.load(f)

FEATURES = predictor_spec["all_features"]

# Load fitted model
saved_model = joblib.load(
    OUTPUT_DIR / "logistic_regression_pipeline_v1.joblib"
)

# Load saved validation predictions
saved_predictions = pd.read_parquet(
    OUTPUT_DIR / "logreg_validation_predictions_v1.parquet"
)

# Requires the validation DataFrame from Step 1
# Join by case_id to avoid relying on row order.
validation_check = saved_predictions.merge(
    validation_df[["case_id"] + FEATURES],
    on="case_id",
    how="left",
    validate="one_to_one"
)

assert len(validation_check) == len(saved_predictions)

# Reproduce probabilities
reproduced_probabilities = saved_model.predict_proba(
    validation_check[FEATURES]
)[:, 1]

assert np.allclose(
    reproduced_probabilities,
    validation_check["predicted_denial_probability"],
    rtol=1e-6,
    atol=1e-8
)

# Reproduce binary predictions
reproduced_labels = (
    reproduced_probabilities >= 0.5
).astype(int)

assert np.array_equal(
    reproduced_labels,
    validation_check["predicted_denied"].to_numpy()
)

print("Saved model reproduces validation predictions.")

benchmark_manifest = {
    "benchmark_id": "logreg_v1.0",
    "status": "frozen",
    "frozen_at_utc": datetime.now(
        timezone.utc
    ).isoformat(),

    "purpose": (
        "Historical mortgage origination/denial "
        "prediction benchmark"
    ),

    "training_partition": "development_training",
    "validation_partition": "development_validation",

    "target": {
        "0": "historically originated",
        "1": "historically denied"
    },

    "predictors": FEATURES,

    "classifier": "LogisticRegression",
    "decision_threshold": 0.5,
    "random_state": 42,

    "training_observations": 2162263,
    "validation_observations": 540566,

    "model_file": ("logistic_regression_pipeline_v1.joblib"),

    "model_sha256": sha256_file(OUTPUT_DIR / "logistic_regression_pipeline_v1.joblib"),

    "validation_predictions_file": ("logreg_validation_predictions_v1.parquet"),

    "validation_predictions_sha256": sha256_file(OUTPUT_DIR / "logreg_validation_predictions_v1.parquet")
}

# with open(
#     OUTPUT_DIR / "benchmark_manifest_v1.json",
#     "w",
#     encoding="utf-8"
# ) as f:
#     json.dump(benchmark_manifest, f, indent=4)

# print("Benchmark manifest saved.")
# print("Benchmark status: FROZEN")


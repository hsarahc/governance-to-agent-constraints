
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd

from src.logistic_regression.preprocessing_pipeline_logreg import prepare_numeric, prepare_categorical


BASE = Path("outputs/final_evaluation")
MODEL_PATH = Path("outputs/logistic_regression/logistic_regression_pipeline_v1.joblib")
MASTER_PATH = Path("data/processed/hmda_master_v1.parquet")
WHITELIST_PATH = Path("outputs/logistic_regression/predictor_whitelist.json")
WEIGHTS_PATH = Path("outputs/preprocessing/evaluation_weights_v1.csv")
OUTPUT_PATH = (BASE / "evaluation/logistic_regression_predictions_1200.parquet")

THRESHOLD = 0.5
weights_df = pd.read_csv(WEIGHTS_PATH)
weight_by_outcome = (weights_df.set_index("action_taken")["normalized_weight"].to_dict())

# ------------------------------------------
# 1. Load frozen application IDs
# ------------------------------------------

original_ids = json.loads((BASE / "final_1000_case_ids_v1.json").read_text(encoding="utf-8"))
extension_ids = json.loads((BASE / "final_extension_200_case_ids_v1.json").read_text(encoding="utf-8"))
case_ids = original_ids + extension_ids

# ------------------------------------------
# 2. Load frozen predictors
# ------------------------------------------

with WHITELIST_PATH.open("r", encoding="utf-8") as f:
    predictor_spec = json.load(f)

FEATURES = predictor_spec["all_features"]

# ------------------------------------------
# 3. Load final application data
# ------------------------------------------

df = pd.read_parquet(MASTER_PATH, columns=["case_id", "action_taken", *FEATURES])
selected = pd.DataFrame({"case_id": case_ids}).merge(
    df,
    on="case_id",
    how="left",
    validate="one_to_one",
    indicator=True
)

if not selected["_merge"].eq("both").all():
    raise ValueError("Some final applications are missing.")

selected = selected.drop(columns="_merge")

if not selected["action_taken"].isin([1, 3]).all():
    raise ValueError("Unexpected historical outcomes.")

# ------------------------------------------
# 4. Load fitted model
# ------------------------------------------

model = joblib.load(MODEL_PATH)

if not hasattr(model, "predict_proba"):
    raise ValueError("Saved model does not support predict_proba.")

classifier = model.named_steps["classifier"]

if not np.array_equal(classifier.classes_, np.array([0, 1])):
    raise ValueError("Unexpected model class encoding.")

# ------------------------------------------
# 5. Predict without fitting
# ------------------------------------------

X_final = selected[FEATURES].copy()

probabilities = model.predict_proba(X_final)[:, 1]
predictions = (probabilities >= THRESHOLD).astype(int)

# ------------------------------------------
# 6. Create prediction table
# ------------------------------------------

results = pd.DataFrame({
    "case_id": selected["case_id"],
    "action_taken": selected["action_taken"],
    "historical_denied": (selected["action_taken"].eq(3).astype(int)),
    "lr_denial_probability": probabilities,
    "lr_predicted_denied": predictions,
    "evaluation_weight": (selected["action_taken"].map(weight_by_outcome)),
    "model_version": "logreg_v1.0"
})

assert results["case_id"].is_unique
assert np.isfinite(probabilities).all()

# ------------------------------------------
# 7. Save predictions
# ------------------------------------------

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
results.to_parquet(OUTPUT_PATH, index=False)

print("Final predictions saved:", OUTPUT_PATH)
print("Applications:", len(results))

print("\nPredicted denial distribution:")
print(results["lr_predicted_denied"].value_counts())

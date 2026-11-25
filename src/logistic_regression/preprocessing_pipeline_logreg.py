
import pandas as pd
import numpy as np
import json
import joblib
import sklearn

from pathlib import Path
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder,RobustScaler,FunctionTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import recall_score, confusion_matrix


def prepare_numeric(X):
    """
    Convert numerical predictors to float.
    Missing, NA, Exempt and invalid entries become np.nan.
    """
    X = pd.DataFrame(X).copy()

    for col in X.columns:
        X[col] = pd.to_numeric(X[col], errors="coerce").astype(float)
        X[col] = X[col].replace([np.inf, -np.inf], np.nan)

    return X

def prepare_categorical(X):
    """
    Convert categorical predictors to strings.
    Preserve DTI intervals and explicit unavailable categories.
    """
    X = pd.DataFrame(X).copy()

    for col in X.columns:
        X[col] = (
            X[col]
            .astype("string")
            .str.strip()
            .fillna("MISSING")
            .replace({
                "": "MISSING",
                "NA": "MISSING",
                "nan": "MISSING"
            })
            .astype(str)
        )

    return X


def main():
    OUTPUT_DIR = Path("outputs/logistic_regression")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet("data/processed/hmda_master_v1.parquet")

    manifest = pd.read_parquet("outputs/logistic_regression/train_validation_assignments.parquet")
    train_ids = manifest.loc[manifest["subset"] == "training","case_id"]
    train_df = df.loc[df["case_id"].isin(train_ids)].copy()
    validation_ids = manifest.loc[manifest["subset"] == "validation","case_id"]
    validation_df = df.loc[df["case_id"].isin(validation_ids)].copy()

    SEED = 2026
    DECISION_THRESHOLD = 0.5

    with open(OUTPUT_DIR / "predictor_whitelist.json", "r", encoding="utf-8") as f:
        predictor_spec = json.load(f)

    NUMERIC_FEATURES = predictor_spec["numeric_features"]
    CATEGORICAL_FEATURES = predictor_spec["categorical_features"]
    FEATURES = predictor_spec["all_features"]

    numeric_pipeline = Pipeline(
        steps=[
            ("convert", FunctionTransformer(prepare_numeric, validate=False)),
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            ("scaler", RobustScaler())
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("convert", FunctionTransformer(prepare_categorical, validate=False)),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=True))
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, NUMERIC_FEATURES),
            ("categorical", categorical_pipeline, CATEGORICAL_FEATURES)
        ],
        remainder="drop",
        sparse_threshold=1.0
    )

    model = Pipeline(
        steps=[
            ("preprocessing", preprocessor),
            ("classifier", LogisticRegression(
                l1_ratio=0,
                C=1.0,
                solver="lbfgs",
                max_iter=1000,
                class_weight=None,
                random_state=SEED
            ))
        ]
    )

    X_train = train_df[FEATURES].copy()
    X_val = validation_df[FEATURES].copy()

    # Binary target: 1 = denied, 0 = originated
    y_train = (train_df["action_taken"].astype(int) == 3).astype(int)
    y_val = (validation_df["action_taken"].astype(int) == 3).astype(int)

    print("Training observations:", len(X_train))
    print("Training denial rate:", round(y_train.mean() * 100, 2), "%")


    model.fit(X_train, y_train)

    denial_probabilities = model.predict_proba(X_val)[:, 1]
    predicted_denied = (denial_probabilities >= DECISION_THRESHOLD).astype(int)

    validation_predictions = pd.DataFrame({
        "case_id": validation_df["case_id"].to_numpy(),
        "historical_denied": y_val.to_numpy(),
        "predicted_denied": predicted_denied,
        "predicted_denial_probability": denial_probabilities,
        "model_version": "logreg_v1.0"
    })

    classifier = model.named_steps["classifier"]

    print("Iterations used:", classifier.n_iter_)
    print("Maximum iterations:", classifier.max_iter)


    denial_recall = recall_score(
        y_val,
        predicted_denied,
        pos_label=1,
        zero_division=0
    )

    cm = confusion_matrix(y_val, predicted_denied,labels=[0, 1])

    print("Denial recall:", round(denial_recall, 4))
    print("\nConfusion matrix:")
    print(cm)

    coefficients = classifier.coef_[0]
    assert np.isfinite(coefficients).all()

    joblib.dump(model, OUTPUT_DIR / "logistic_regression_pipeline_v1.joblib")

    validation_predictions.to_parquet(OUTPUT_DIR / "logreg_validation_predictions_v1.parquet",index=False)

    diagnostics = {
        "model_version": "logreg_v1.0",
        "random_state": SEED,
        "decision_threshold": DECISION_THRESHOLD,
        "training_observations": int(len(X_train)),
        "validation_observations": int(len(X_val)),
        "training_denial_rate": float(y_train.mean()),
        "validation_denial_rate": float(y_val.mean()),
        "predicted_denial_rate": float(predicted_denied.mean()),
        "denial_recall": float(denial_recall),
        "solver": "lbfgs",
        "regularization": "l2",
        "C": 1.0,
        "max_iter": 1000,
        "iterations_used": classifier.n_iter_.tolist(),
        "sklearn_version": sklearn.__version__,
        "pandas_version": pd.__version__,
        "numpy_version": np.__version__
    }

    with open(
        OUTPUT_DIR / "logreg_validation_diagnostics_v1.json",
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(diagnostics, f, indent=4)

if __name__ == "__main__":
    main()

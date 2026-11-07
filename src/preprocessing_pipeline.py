
import pandas as pd
import numpy as np
import warnings
import json
import joblib
import sklearn

from pathlib import Path
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder,RobustScaler,FunctionTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.exceptions import ConvergenceWarning


OUTPUT_DIR = Path("outputs/logistic_regression")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_parquet("data/processed/hmda_master_v1.parquet")

manifest = pd.read_parquet("outputs/logistic_regression/train_validation_assignments.parquet")
train_ids = manifest.loc[manifest["subset"] == "training","case_id"]
train_df = df.loc[df["case_id"].isin(train_ids)].copy()
validation_ids = manifest.loc[manifest["subset"] == "validation","case_id"]
validation_df = df.loc[df["case_id"].isin(validation_ids)].copy()


with open(
    OUTPUT_DIR / "predictor_whitelist.json",
    "r",
    encoding="utf-8"
) as f:
    predictor_spec = json.load(f)


NUMERIC_FEATURES = predictor_spec["numeric_features"]
CATEGORICAL_FEATURES = predictor_spec["categorical_features"]
FEATURES = predictor_spec["all_features"]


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


# preprocessing_spec = {
#     "version": "1.0",
#     "numeric_features": NUMERIC_FEATURES,
#     "categorical_features": CATEGORICAL_FEATURES,
#     "numeric_conversion": "pd.to_numeric(errors='coerce')",
#     "numeric_imputation": "training_median",
#     "missingness_indicators": True,
#     "numeric_scaling": "RobustScaler",
#     "categorical_missing": "MISSING",
#     "categorical_exempt": "preserved",
#     "categorical_encoding": "OneHotEncoder",
#     "unknown_categories": "ignore",
#     "extreme_cltv_values": "retained_without_capping",
#     "fitting_scope": "training_only"
# }

# with open(
#     OUTPUT_DIR / "preprocessing_specification.json",
#     "w",
#     encoding="utf-8"
# ) as f:
#     json.dump(preprocessing_spec, f, indent=4)

# print("Preprocessing specification saved.")


SEED = 2026
DECISION_THRESHOLD = 0.5

model = Pipeline(
    steps=[
        ("preprocessing", preprocessor),
        ("classifier", LogisticRegression(
            penalty="l2",
            C=1.0,
            solver="lbfgs",
            max_iter=1000,
            class_weight=None,
            random_state=SEED
        ))
    ]
)


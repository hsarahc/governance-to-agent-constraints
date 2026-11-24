
import numpy as np
import pandas as pd
from pathlib import Path

from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score,
    matthews_corrcoef
)


OUTPUT_DIR = Path("outputs/logistic_regression")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

validation_predictions = pd.read_parquet(OUTPUT_DIR / "logreg_validation_predictions_v1.parquet")


def evaluate_binary_predictions(
    y_true,
    y_pred,
    sample_weight=None,
    model_name="model"
):
    """
    Evaluate historical-action predictions.

    Labels:
        0 = historically originated
        1 = historically denied

    Predictions may contain:
        0, 1, or missing values representing abstention.

    If abstentions exist, classification metrics are calculated on determinate predictions only.
    Coverage is always reported separately.
    """

    # -----------------------------------------
    # 1. Normalize inputs
    # -----------------------------------------

    y_true = pd.Series(y_true).reset_index(drop=True)
    y_pred = pd.Series(y_pred).reset_index(drop=True)

    if len(y_true) != len(y_pred):
        raise ValueError(
            "y_true and y_pred must have equal lengths."
        )

    if not y_true.isin([0, 1]).all():
        raise ValueError(
            "y_true must contain only 0 and 1."
        )

    valid_predictions = y_pred.isin([0, 1])

    if not (
        valid_predictions | y_pred.isna()
    ).all():
        raise ValueError(
            "y_pred must contain 0, 1, or missing values."
        )

    if sample_weight is not None:
        weights = np.asarray(sample_weight,dtype=float)

        if len(weights) != len(y_true):
            raise ValueError("sample_weight length mismatch.")

        if not np.isfinite(weights).all():
            raise ValueError("sample weights must be finite.")

        if (weights < 0).any():
            raise ValueError("sample weights cannot be negative.")

    else:
        weights = None

    # -----------------------------------------
    # 2. Calculate coverage
    # -----------------------------------------

    total_n = len(y_true)
    determinate_n = int(valid_predictions.sum())

    coverage = (
        determinate_n / total_n
        if total_n > 0 else np.nan
    )

    weighted_coverage = np.nan

    if weights is not None:
        total_weight = weights.sum()

        if total_weight <= 0:
            raise ValueError("Total sample weight must be positive.")

        weighted_coverage = (weights[valid_predictions.to_numpy()].sum() / total_weight)

    # -----------------------------------------
    # 3. Handle no determinate predictions
    # -----------------------------------------

    if determinate_n == 0:
        return {
            "model": model_name,
            "total_n": total_n,
            "determinate_n": 0,
            "abstained_n": total_n,
            "coverage": coverage,
            "weighted_coverage": weighted_coverage,
            "accuracy": np.nan,
            "denial_precision": np.nan,
            "denial_recall": np.nan,
            "denial_f1": np.nan,
            "balanced_accuracy": np.nan,
            "mcc": np.nan,
            "tn": 0,
            "fp": 0,
            "fn": 0,
            "tp": 0
        }

    # -----------------------------------------
    # 4. Select determinate observations
    # -----------------------------------------

    mask = valid_predictions.to_numpy()

    yt = y_true.to_numpy(dtype=int)[mask]
    yp = y_pred[valid_predictions].to_numpy(dtype=int)

    w = weights[mask] if weights is not None else None

    # -----------------------------------------
    # 5. Calculate confusion matrix
    # -----------------------------------------

    cm = confusion_matrix(
        yt,
        yp,
        labels=[0, 1],
        sample_weight=w
    )

    tn, fp, fn, tp = cm.ravel()

    # -----------------------------------------
    # 6. Calculate metrics
    # -----------------------------------------

    results = {
        "model": model_name,
        "total_n": total_n,
        "determinate_n": determinate_n,
        "abstained_n": total_n - determinate_n,
        "coverage": coverage,
        "weighted_coverage": weighted_coverage,

        "accuracy": accuracy_score(
            yt, yp, sample_weight=w
        ),

        "denial_precision": precision_score(
            yt, yp,
            pos_label=1,
            sample_weight=w,
            zero_division=0
        ),

        "denial_recall": recall_score(
            yt, yp,
            pos_label=1,
            sample_weight=w,
            zero_division=0
        ),

        "denial_f1": f1_score(
            yt, yp,
            pos_label=1,
            sample_weight=w,
            zero_division=0
        ),

        "balanced_accuracy": balanced_accuracy_score(yt, yp, sample_weight=w),

        "mcc": matthews_corrcoef(yt, yp, sample_weight=w),

        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp
    }

    return results


# majority_predictions = np.zeros(
#     len(validation_predictions),
#     dtype=int
# )

# majority_results = evaluate_binary_predictions(
#     y_true=validation_predictions["historical_denied"],
#     y_pred=majority_predictions,
#     model_name="majority_class"
# )

# print(pd.Series(majority_results))


# results = evaluate_binary_predictions(
#     y_true=validation_predictions["historical_denied"],
#     y_pred=validation_predictions["predicted_denied"],
#     model_name="logistic_regression_v1"
# )

# benchmark_comparison = pd.DataFrame([
#     results,           # Logistic regression
#     majority_results   # Majority-class benchmark
# ])

# print(benchmark_comparison.T)

# output_path = OUTPUT_DIR / "logreg_validation_metrics_v1.csv"
# benchmark_comparison.to_csv(output_path, index=False)


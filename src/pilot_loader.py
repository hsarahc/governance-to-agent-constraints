
import pandas as pd
import numpy as np

import math
import json
import hashlib
from datetime import datetime, timezone
from pathlib import Path

def to_json_value(value):
    """
    Convert pandas/numpy values into JSON-compatible Python values without imputing missing information.
    """

    if value is None:
        return None

    if pd.isna(value):
        return None

    if isinstance(value, str):
        value = value.strip()

        if value.upper() in {
            "", "NA", "N/A", "NAN", "NULL"
        }:
            return None

        # Preserve reported categorical values,
        # DTI intervals and exemption codes.
        return value

    if isinstance(value, (np.integer, int)):
        return int(value)

    if isinstance(value, (np.floating, float)):
        if not math.isfinite(float(value)):
            return None
        return float(value)

    if isinstance(value, (np.bool_, bool)):
        return bool(value)

    raise TypeError(
        f"Unsupported input value type: {type(value)}"
    )

def sha256_file(path):
    digest = hashlib.sha256()

    with open(path, "rb") as f:
        for chunk in iter(
            lambda: f.read(1024 * 1024),
            b""
        ):
            digest.update(chunk)

    return digest.hexdigest()

OUTPUT_DIR = Path("outputs/pilot")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_parquet("data/processed/hmda_master_v1.parquet")
manifest = pd.read_parquet("data/partitions/partition_manifest_v1.parquet")
pilot_ids = manifest.loc[manifest["partition"] == "pilot","case_id"]
pilot_df = df.loc[df["case_id"].isin(pilot_ids)].copy()

with open(
    "outputs/logistic_regression/predictor_whitelist.json",
    "r",
    encoding="utf-8"
) as f:
    predictor_spec = json.load(f)

MODEL_INPUT_COLS = predictor_spec["all_features"]

EXPECTED_FEATURES = {
    "debt_to_income_ratio",
    "loan_to_value_ratio",
    "total_units",
    "loan_term",
    "interest_only_payment",
    "negative_amortization",
    "balloon_payment"
}

assert len(MODEL_INPUT_COLS) == 7
assert set(MODEL_INPUT_COLS) == EXPECTED_FEATURES

applications = []

for _, row in pilot_df.iterrows():

    application = {
        col: to_json_value(row[col])
        for col in MODEL_INPUT_COLS
    }

    record = {
        "case_id": str(row["case_id"]),
        "application": application
    }

    json.dumps(record, allow_nan=False)

    applications.append(record)

print("\nExample application:")
print(
    json.dumps(
        applications[0],
        indent=2,
        allow_nan=False
    )
)

# manifest_info = {
#     "version": "1.0",
#     "created_at_utc": datetime.now(
#         timezone.utc
#     ).isoformat(),
#     "partition": "pilot",
#     "application_count": len(applications),
#     "input_columns": MODEL_INPUT_COLS,
#     "case_id_in_model_input": False,
#     "historical_outcomes_in_model_input": False,
#     "master_sha256": sha256_file(
#         "data/processed/hmda_master_v1.parquet"
#     ),
#     "partition_manifest_sha256": sha256_file(
#         "data/partitions/partition_manifest_v1.parquet"
#     ),
#     "predictor_whitelist_sha256": sha256_file(
#         "outputs/logistic_regression/predictor_whitelist.json"
#     )
# }

# with open(
#     OUTPUT_DIR / "pilot_input_manifest_v1.json",
#     "w",
#     encoding="utf-8"
# ) as f:
#     json.dump(manifest_info, f, indent=2)

# print("Pilot input manifest saved.")

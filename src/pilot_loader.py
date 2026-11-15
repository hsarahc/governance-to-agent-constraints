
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

MASTER_PATH = Path("data/processed/hmda_master_v1.parquet")
PARTITION_PATH = Path("data/partitions/partition_manifest_v1.parquet")
WHITELIST_PATH = Path("outputs/logistic_regression/predictor_whitelist.json")
OUTPUT_DIR = Path("outputs/pilot")

EXPECTED_FEATURES = {
    "debt_to_income_ratio",
    "loan_to_value_ratio",
    "total_units",
    "loan_term",
    "interest_only_payment",
    "negative_amortization",
    "balloon_payment"
}

def load_pilot_applications(
    master_path=MASTER_PATH,
    partition_path=PARTITION_PATH,
    whitelist_path=WHITELIST_PATH
):
    """
    Load the 500 frozen pilot applications from the HMDA master dataset.

    Return:
        [
            {
                "case_id": "...",
                "application": {
                    seven HMDA variables
                }
            },
            ...
        ]
    """

    # --------------------------------------
    # 1. Load source files
    # --------------------------------------

    df = pd.read_parquet(master_path)

    manifest = pd.read_parquet(partition_path)

    with open(
        whitelist_path,
        "r",
        encoding="utf-8"
    ) as f:
        predictor_spec = json.load(f)

    model_input_cols = predictor_spec["all_features"]

    # --------------------------------------
    # 2. Verify predictor whitelist
    # --------------------------------------

    assert len(model_input_cols) == 7
    assert set(model_input_cols) == EXPECTED_FEATURES

    required_master_cols = [
        "case_id", *model_input_cols
    ]

    missing_cols = set(required_master_cols) - set(df.columns)

    if missing_cols:
        raise ValueError(f"Missing master columns: {missing_cols}")

    if not df["case_id"].is_unique:
        raise ValueError("Duplicate case IDs in master dataset.")

    # --------------------------------------
    # 3. Select frozen pilot partition
    # --------------------------------------

    pilot_ids = manifest.loc[manifest["partition"] == "pilot", ["case_id"]].copy()

    if len(pilot_ids) != 500:
        raise ValueError(f"Expected 500 pilot IDs, found {len(pilot_ids)}")

    if pilot_ids["case_id"].isna().any():
        raise ValueError("Missing case IDs in pilot manifest.")

    if not pilot_ids["case_id"].is_unique:
        raise ValueError("Duplicate case IDs in pilot manifest.")

    # Merge in manifest order.
    pilot_df = pilot_ids.merge(
        df[required_master_cols],
        on="case_id",
        how="left",
        validate="one_to_one",
        indicator=True
    )

    if not pilot_df["_merge"].eq("both").all():
        raise ValueError("Some pilot IDs are missing from the master dataset.")

    pilot_df = pilot_df.drop(columns="_merge")

    # --------------------------------------
    # 4. Construct LLM application records
    # --------------------------------------

    applications = []

    for _, row in pilot_df.iterrows():

        application = {
            col: to_json_value(row[col])
            for col in model_input_cols
        }

        record = {
            "case_id": str(row["case_id"]),
            "application": application
        }

        # Reject NaN, Infinity and
        # non-JSON-compatible values.
        json.dumps(record, allow_nan=False)

        applications.append(record)

    # --------------------------------------
    # 5. Final validation
    # --------------------------------------

    assert len(applications) == 500

    assert len({
        record["case_id"]
        for record in applications
    }) == 500

    for record in applications:
        assert set(
            record["application"]
        ) == EXPECTED_FEATURES

    return applications


def save_pilot_manifest(
    applications,
    output_dir=OUTPUT_DIR
):
    output_dir = Path(output_dir)
    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    manifest_info = {
        "version": "1.0",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "partition": "pilot",
        "application_count": len(applications),
        "input_columns": sorted(EXPECTED_FEATURES),
        "case_id_in_model_input": False,
        "historical_outcomes_in_model_input": False,
        "master_sha256": sha256_file(MASTER_PATH),
        "partition_manifest_sha256": sha256_file(PARTITION_PATH),
        "predictor_whitelist_sha256": sha256_file(WHITELIST_PATH)
    }

    output_path = (output_dir / "pilot_input_manifest_v1.json")

    with open(
        output_path,
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(
            manifest_info,
            f,
            indent=2
        )

    return output_path


if __name__ == "__main__":

    applications = load_pilot_applications()

    print("Pilot applications loaded:", len(applications))

    print("\nExample application:")
    print(
        json.dumps(
            applications[0],
            indent=2,
            allow_nan=False
        )
    )

    manifest_path = save_pilot_manifest(
        applications
    )

    print("\nManifest saved:", manifest_path)

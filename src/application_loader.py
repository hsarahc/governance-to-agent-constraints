
import pandas as pd
import numpy as np

import math
import json
import hashlib

from datetime import datetime, timezone
from pathlib import Path

MASTER_PATH = Path("data/processed/hmda_master_v1.parquet")
PARTITION_PATH = Path("data/partitions/partition_manifest_v1.parquet")
WHITELIST_PATH = Path("outputs/logistic_regression/predictor_whitelist.json")
PILOT_OUTPUT_DIR = Path("outputs/pilot")
FINAL_OUTPUT_DIR = Path("outputs/final_evaluation")

SEED = 2026

EXPECTED_FEATURES = {
    "debt_to_income_ratio",
    "loan_to_value_ratio",
    "total_units",
    "loan_term",
    "interest_only_payment",
    "negative_amortization",
    "balloon_payment"
}

PARTITION_CONFIG = {
    "pilot": {
        "sample_size": 50,
        "output_dir": PILOT_OUTPUT_DIR
    },
    "final_evaluation": {
        "sample_size": 1000,
        "output_dir": FINAL_OUTPUT_DIR
    }
}

# JSON serialization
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
        if value.upper() in {"", "NA", "N/A", "NAN", "NULL"}:
            return None
        # Preserve reported categorical values, DTI intervals and exemption codes.
        return value

    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    
    if isinstance(value, (np.integer, int)):
        return int(value)

    if isinstance(value, (np.floating, float)):
        if not math.isfinite(float(value)):
            return None
        return float(value)

    raise TypeError(
        f"Unsupported input value type: {type(value)}"
    )

# File hashing
def sha256_file(path):
    digest = hashlib.sha256()

    with open(path, "rb") as f:
        for chunk in iter(
            lambda: f.read(1024 * 1024),
            b""
        ):
            digest.update(chunk)

    return digest.hexdigest()

# Shared application loader
def load_applications(
    partition="pilot",
    master_path=MASTER_PATH,
    partition_path=PARTITION_PATH,
    whitelist_path=WHITELIST_PATH,
    seed=SEED
):
    """
    pilot:
        Load all 500 frozen pilot applications.

    final_evaluation:
        Select 1000 applications from the final evaluation partition using a fixed seed.

    Returns:
        List of application records.
    """

    if partition not in PARTITION_CONFIG:
        raise ValueError(f"Unknown partition: {partition}")

    sample_size = PARTITION_CONFIG[partition]["sample_size"]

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

    if (len(model_input_cols) != 7 or set(model_input_cols) != EXPECTED_FEATURES):
        raise ValueError("Predictor whitelist does not match the seven approved features.")

    required_master_cols = ["case_id", *model_input_cols]

    missing_cols = set(required_master_cols) - set(df.columns)

    if missing_cols:
        raise ValueError(f"Missing master columns: {missing_cols}")

    if not df["case_id"].is_unique:
        raise ValueError("Duplicate case IDs in master dataset.")

    # --------------------------------------
    # 3. Select partition
    # --------------------------------------

    partition_ids = manifest.loc[manifest["partition"] == partition, ["case_id"]].copy()

    if partition_ids.empty: 
        raise ValueError(f"No applications found for {partition}")

    if partition_ids["case_id"].isna().any():
        raise ValueError("Missing case IDs in partition manifest.")

    if not partition_ids["case_id"].is_unique:
        raise ValueError("Duplicate case IDs in partition manifest.")

    # --------------------------------------
    # 4. Select applications
    # --------------------------------------

    if partition == "pilot":
        if len(partition_ids) != sample_size:
            raise ValueError(
                "Pilot partition does not contain " f"{sample_size} applications."
            )

        selected_ids = partition_ids.copy()

    else:
        if len(partition_ids) < sample_size:
            raise ValueError(
                f"Only {len(partition_ids)} applications " f"available; {sample_size} requested."
            )

        # Sort before sampling so results do not depend on manifest row ordering.
        selected_ids = (
            partition_ids
            .sort_values("case_id")
            .sample(n=sample_size, random_state=seed)
            .sort_values("case_id")
            .reset_index(drop=True)
        )

    # --------------------------------------
    # 5. Merge applications variables
    # --------------------------------------

    # Merge in manifest order.
    selected_df = selected_ids.merge(
        df[required_master_cols],
        on="case_id",
        how="left",
        validate="one_to_one",
        indicator=True
    )

    if not selected_df["_merge"].eq("both").all():
        raise ValueError("Some selected case IDs are missing from the master dataset.")

    selected_df = selected_df.drop(columns="_merge")

    # --------------------------------------
    # 6. Construct LLM application records
    # --------------------------------------

    applications = []

    for _, row in selected_df.iterrows():
        application = {
            col: to_json_value(row[col])
            for col in model_input_cols
        }

        record = {
            "case_id": str(row["case_id"]),
            "application": application
        }

        # Reject NaN, Infinity and non-JSON-compatible values.
        json.dumps(record, allow_nan=False)
        applications.append(record)

    # --------------------------------------
    # 7. Final validation
    # --------------------------------------

    if len(applications) != sample_size:
        raise ValueError(f"Expected {sample_size} applications, " f"found {len(applications)}.")

    case_ids = [
        record["case_id"]
        for record in applications
    ]

    if len(set(case_ids)) != sample_size:
        raise ValueError("Duplicate selected application IDs.")

    for record in applications:
        if set(record["application"]) != EXPECTED_FEATURES:
            raise ValueError("Application contains incorrect fields.")

    return applications

# BACKWARD-COMPATIBLE PILOT LOADER
def load_pilot_applications(
    master_path=MASTER_PATH,
    partition_path=PARTITION_PATH,
    whitelist_path=WHITELIST_PATH
):

    return load_applications(
        partition="pilot",
        master_path=master_path,
        partition_path=partition_path,
        whitelist_path=whitelist_path
    )

# FINAL EVALUATION LOADER
def load_final_applications(
    master_path=MASTER_PATH,
    partition_path=PARTITION_PATH,
    whitelist_path=WHITELIST_PATH,
    seed=SEED
):

    return load_applications(
        partition="final_evaluation",
        master_path=master_path,
        partition_path=partition_path,
        whitelist_path=whitelist_path,
        seed=seed
    )  

# Save input manifest
def save_input_manifest(
    applications,
    partition,
    output_dir=None,
    seed=SEED
):
    if partition not in PARTITION_CONFIG:
        raise ValueError(f"Unknown partition: {partition}")

    if output_dir is None:
        output_dir = PARTITION_CONFIG[partition]["output_dir"]

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    case_ids = [
        record["case_id"]
        for record in applications
    ]

    manifest_info = {
        "version": "1.0",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "partition": partition,
        "application_count": len(applications),
        "input_columns": sorted(EXPECTED_FEATURES),
        "case_id_in_model_input": False,
        "historical_outcomes_in_model_input": False,
        "master_sha256": sha256_file(MASTER_PATH),
        "partition_manifest_sha256": sha256_file(PARTITION_PATH),
        "predictor_whitelist_sha256": sha256_file(WHITELIST_PATH)
    }

    output_path = (output_dir / f"{partition}_input_manifest_v1.json")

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

# BACKWARD-COMPATIBLE MANIFEST FUNCTION
def save_pilot_manifest(
    applications,
    output_dir=PILOT_OUTPUT_DIR
):

    return save_input_manifest(
        applications=applications,
        partition="pilot",
        output_dir=output_dir
    )

# MAIN
if __name__ == "__main__":

    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--partition", choices=["pilot", "final_evaluation"], default="pilot")
    
    args = parser.parse_args()
    applications = load_applications(partition=args.partition)

    print(f"{args.partition} applications loaded:", len(applications))

    print("\nExample application:")
    print(
        json.dumps(
            applications[0],
            indent=2,
            allow_nan=False
        )
    )

    manifest_path = save_input_manifest(applications, partition=args.partition)
    print("\nManifest saved:", manifest_path)

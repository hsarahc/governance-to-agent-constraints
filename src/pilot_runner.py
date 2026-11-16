
import json
import time
import hashlib
from pathlib import Path
from collections import Counter
from datetime import datetime, timezone
import pandas as pd

from src.prompt_builder import build_messages
from src.inference_client import run_inference
from src.assessment_logger import (
    make_attempt_record,
    append_attempt,
    load_attempts
)
from src.pilot_loader import load_pilot_applications

LOG_PATH = Path("outputs/pilot/pilot_50_attempts_v2.jsonl")
CONFIG_PATH = Path("configs/retry_policy_v1.json")
MANIFEST_PATH = Path("outputs/pilot/pilot_50_run_manifest_v2.json")

CONDITIONS = [
    "baseline",
    "framework_A",
    "framework_B",
    "framework_AB"
]

RUN_NUMBER = 1
CONFIGURATION_ID = "qwen3_1.7b_v1"

# Use a small number for runner testing.
# Set to None for the full pilot.
MAX_APPLICATIONS = 50


# ------------------------------------------
# 1. Load retry configuration
# ------------------------------------------

retry_config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))

MAX_ATTEMPTS = retry_config["max_attempts"]

RETRYABLE_ERRORS = set(retry_config["retryable_errors"])

assert MAX_ATTEMPTS == 2


# ------------------------------------------
# 2. Hash frozen configuration files
# ------------------------------------------

def sha256_file(path):
    digest = hashlib.sha256()

    with open(path, "rb") as f:
        for chunk in iter(
            lambda: f.read(1024 * 1024),
            b""
        ):
            digest.update(chunk)

    return digest.hexdigest()


def configuration_hashes():
    paths = {
        "common_task": (Path("prompts") / "common_task_v1.txt"),
        "credit_policy": (Path("prompts") / "credit_policy_v1.txt"),
        "framework_A": (Path("prompts") / "framework_A_v1.txt"),
        "framework_B": (Path("prompts") / "framework_B_v1.txt"),
        "output_schema": (Path("outputs") / "output_schema_v1.json"),
        "retry_policy": CONFIG_PATH
    }

    return {
        name: sha256_file(path)
        for name, path in paths.items()
    }


def verify_run_manifest(hashes):

    current = {
        "configuration_id": CONFIGURATION_ID,
        "model_id": "qwen/qwen3-1.7b",
        "file_hashes": hashes,
        "sample_sha256": sha256_file(SAMPLE_PATH)
    }

    if MANIFEST_PATH.exists():

        saved = json.loads(
            MANIFEST_PATH.read_text(
                encoding="utf-8"
            )
        )

        if saved != current:
            raise RuntimeError(
                "Run configuration or sample changed. "
                "Cannot safely resume."
            )

    else:

        if LOG_PATH.exists() and LOG_PATH.stat().st_size > 0:
            raise RuntimeError(
                "Existing assessment log has no run manifest."
            )

        MANIFEST_PATH.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        MANIFEST_PATH.write_text(
            json.dumps(current, indent=2),
            encoding="utf-8"
        )


# ------------------------------------------
# 3. Determine whether an attempt succeeded
# ------------------------------------------

def is_success(record):
    return (
        record["validation_status"] == "SUCCESS"
        and record["structurally_valid"] is True
        and record["error_type"] is None
        and record["finish_reason"] == "stop"
    )


# ------------------------------------------
# 4. Determine retry eligibility
# ------------------------------------------

def is_retryable(record):
    error = record.get("error_type")

    return (
        not is_success(record)
        and error in RETRYABLE_ERRORS
    )


# ------------------------------------------
# 5. Build an index of previous attempts
# ------------------------------------------

def index_attempts(records):
    index = {}

    for record in records:
        key = (
            record["case_id"],
            record["condition"],
            record["run_number"]
        )

        index.setdefault(key, []).append(record)

    for attempts in index.values():
        attempts.sort(
            key=lambda r: r["attempt_number"]
        )

    return index


# ------------------------------------------
# 6. Select next attempt
# ------------------------------------------

def next_attempt_number(previous_attempts):
    """
    Return:
        1 or 2 -> execute that attempt
        None   -> skip assessment
    """

    if not previous_attempts:
        return 1

    # Any successful attempt completes the assessment.
    if any(is_success(r) for r in previous_attempts):
        return None

    last = previous_attempts[-1]

    if last["attempt_number"] >= MAX_ATTEMPTS:
        return None

    if not is_retryable(last):
        return None

    return last["attempt_number"] + 1


# ------------------------------------------
# 7. Execute one assessment attempt
# ------------------------------------------

def execute_attempt(
    case_id,
    application,
    condition,
    attempt_number,
    hashes
):
    messages = build_messages(
        application=application,
        condition=condition
    )

    result = run_inference(messages)

    attempt = make_attempt_record(
        case_id=case_id,
        condition=condition,
        messages=messages,
        inference_result=result,
        prompt_metadata={
            "prompt_version": "1.0",
            "policy_version": "1.1",
            "file_hashes": hashes
        },
        configuration_id=CONFIGURATION_ID,
        run_number=RUN_NUMBER,
        attempt_number=attempt_number
    )

    # Save immediately after inference.
    append_attempt(
        attempt,
        log_path=LOG_PATH
    )

    return attempt


# ------------------------------------------
# 8. Main pilot execution
# ------------------------------------------

SEED = 2026

SAMPLE_PATH = Path("outputs/pilot/pilot_50_case_ids_v1.json")
MASTER_PATH = Path("data/processed/hmda_master_v1.parquet")


def select_balanced_pilot(applications):
    """
    Select 25 historically originated and 25 historically denied applications.

    The selection is saved and reused on subsequent runs.
    """

    master = pd.read_parquet(MASTER_PATH, columns=["case_id", "action_taken"])

    pilot_ids = {
        record["case_id"]
        for record in applications
    }

    pilot_outcomes = master.loc[master["case_id"].isin(pilot_ids), ["case_id", "action_taken"]].copy()

    if len(pilot_outcomes) != 500:
        raise ValueError(
            "Expected 500 pilot outcome records."
        )

    if not pilot_outcomes["case_id"].is_unique:
        raise ValueError(
            "Duplicate case IDs in master."
        )

    pilot_outcomes["action_taken"] = (
        pd.to_numeric(
            pilot_outcomes["action_taken"],
            errors="raise"
        )
    )

    # --------------------------------------
    # Reuse saved sample if it exists
    # --------------------------------------

    if not SAMPLE_PATH.exists():
        raise FileNotFoundError(
            "Original 50-case sample not found. "
            "The corrected pilot must reuse the "
            "original selected applications."
        )

    selected_ids = json.loads(
        SAMPLE_PATH.read_text(encoding="utf-8")
    )

    # if SAMPLE_PATH.exists():
    #     selected_ids = json.loads(SAMPLE_PATH.read_text(encoding="utf-8"))

    # else:
    #     originated = (
    #         pilot_outcomes.loc[pilot_outcomes["action_taken"] == 1]
    #         .sort_values("case_id")
    #         .sample(n=25, random_state=SEED)
    #     )

    #     denied = (
    #         pilot_outcomes.loc[pilot_outcomes["action_taken"] == 3]
    #         .sort_values("case_id")
    #         .sample(n=25, random_state=SEED)
    #     )

    #     selected_ids = (
    #         originated["case_id"].tolist()
    #         + denied["case_id"].tolist()
    #     )

    #     SAMPLE_PATH.parent.mkdir(parents=True, exist_ok=True)
    #     SAMPLE_PATH.write_text(json.dumps(selected_ids, indent=2), encoding="utf-8")

    # --------------------------------------
    # Validate saved selection
    # --------------------------------------

    if len(selected_ids) != 50:
        raise ValueError(
            "Saved sample must contain 50 IDs."
        )

    if len(set(selected_ids)) != 50:
        raise ValueError(
            "Duplicate IDs in saved sample."
        )

    if not set(selected_ids).issubset(pilot_ids):
        raise ValueError(
            "Sample contains IDs outside pilot."
        )

    selected_outcomes = (
        pilot_outcomes.set_index("case_id")
        .loc[selected_ids, "action_taken"]
    )

    counts = selected_outcomes.value_counts()

    if counts.get(1, 0) != 25 or counts.get(3, 0) != 25:
        raise ValueError("Sample must contain 25 originated and 25 denied applications.")

    # --------------------------------------
    # Retrieve only seven-variable records
    # --------------------------------------

    application_lookup = {
        record["case_id"]: record
        for record in applications
    }

    selected_applications = [
        application_lookup[case_id]
        for case_id in selected_ids
    ]

    return selected_applications


def run_pilot():

    applications = load_pilot_applications()

    assert len(applications) == 500

    applications = select_balanced_pilot(applications)

    assert len(applications) == 50

    print("Balanced pilot applications selected:", len(applications))

    hashes = configuration_hashes()
    verify_run_manifest(hashes)

    existing_records = load_attempts(LOG_PATH)
    attempt_index = index_attempts(existing_records)

    print("Applications selected:", len(applications))
    print("Existing attempts:", len(existing_records))

    completed = 0
    unresolved = 0
    new_attempts = 0

    # Process each application under all conditions.
    for application_record in applications:

        case_id = application_record["case_id"]
        application = application_record["application"]

        print("\nApplication:", case_id)

        for condition in CONDITIONS:

            key = (
                case_id,
                condition,
                RUN_NUMBER
            )

            previous = attempt_index.get(key, [])

            attempt_number = next_attempt_number(
                previous
            )

            if attempt_number is None:
                if any(is_success(r) for r in previous):
                    completed += 1
                else:
                    unresolved += 1
                continue

            while attempt_number is not None:

                print(
                    f"Running {case_id} | "
                    f"{condition} | "
                    f"attempt {attempt_number}"
                )

                attempt = execute_attempt(
                    case_id=case_id,
                    application=application,
                    condition=condition,
                    attempt_number=attempt_number,
                    hashes=hashes
                )

                new_attempts += 1

                attempt_index.setdefault(
                    key, []
                ).append(attempt)

                print(
                    "Status:",
                    attempt["validation_status"],
                    "| Error:",
                    attempt["error_type"],
                    "| Seconds:",
                    attempt["elapsed_seconds"]
                )

                attempt_number = next_attempt_number(
                    attempt_index[key]
                )

            if any(
                is_success(r)
                for r in attempt_index[key]
            ):
                completed += 1
            else:
                unresolved += 1

    print("\nPilot runner finished.")
    print("Completed assessments:", completed)
    print("Unresolved assessments:", unresolved)
    print("New attempts:", new_attempts)
    print("Log:", LOG_PATH)


if __name__ == "__main__":
    run_pilot()

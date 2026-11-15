
import json
import time
import hashlib
from pathlib import Path
from collections import Counter
from datetime import datetime, timezone

from prompt_builder import build_messages
from inference_client import run_inference
from assessment_logger import (
    make_attempt_record,
    append_attempt,
    load_attempts,
    attempt_key
)
from pilot_loader import load_pilot_applications

LOG_PATH = Path("outputs/pilot/attempts_v1.jsonl")
CONFIG_PATH = Path("config/retry_policy_v1.json")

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
MAX_APPLICATIONS = 5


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
            "policy_version": "1.0",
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

def run_pilot():

    applications = load_pilot_applications()

    assert len(applications) == 500

    if MAX_APPLICATIONS is not None:
        applications = applications[:MAX_APPLICATIONS]

    hashes = configuration_hashes()

    # Read existing attempts once at startup.
    existing_records = load_attempts(LOG_PATH)

    attempt_index = index_attempts(existing_records)

    print("Applications selected:", len(applications))
    print("Existing attempts:", len(existing_records))

    completed = 0
    unresolved = 0
    new_attempts = 0

    # Process by condition, as in your timing tests.
    for condition in CONDITIONS:

        print("\nCondition:", condition)

        for application_record in applications:

            case_id = application_record["case_id"]
            application = application_record["application"]

            key = (case_id, condition, RUN_NUMBER)

            previous = attempt_index.get(key, [])

            attempt_number = next_attempt_number(previous)

            if attempt_number is None:
                if any(is_success(r) for r in previous):
                    completed += 1
                else:
                    unresolved += 1
                continue

            # At most two attempts.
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

                attempt_index.setdefault(key, []).append(attempt)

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

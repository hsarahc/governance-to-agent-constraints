
from openai import OpenAI, APIConnectionError, APITimeoutError
import json
import hashlib
from pathlib import Path

import pandas as pd
import numpy as np
import argparse

from src.inference.prompt_builder import build_messages
from src.inference.inference_client import run_inference
from src.inference.assessment_logger import (
    make_attempt_record,
    append_attempt,
    load_attempts
)
from src.inference.application_loader import load_pilot_applications, load_final_applications

SEED = 2026
CONDITIONS = ["baseline", "framework_A", "framework_B", "framework_AB"]
RUN_NUMBER = 1
CONFIGURATION_ID = "qwen3_1.7b_v1"

MASTER_PATH = Path("data/processed/hmda_master_v1.parquet")
CONFIG_PATH = Path("configs/retry_policy_v1.json")

PARTITION_CONFIG = {
    "pilot": {
        "sample_path": Path("outputs/pilot/pilot_50_case_ids_v1.json"),
        "log_path": Path("outputs/pilot/pilot_50_attempts_v2.jsonl"),
        "manifest_path": Path("outputs/pilot/pilot_50_run_manifest_v2.json"),
        "originated": 25,
        "denied": 25
    },
    "final_evaluation": {
        "sample_path": Path("outputs/final_evaluation/final_1000_case_ids_v1.json"),
        "log_path": Path("outputs/final_evaluation/final_1000_attempts_v1.jsonl"),
        "manifest_path": Path("outputs/final_evaluation/final_1000_run_manifest_v1.json"),
        "originated": 500,
        "denied": 500
    },
    "test": {
        "sample_path": Path("outputs/runner_test/test_2_case_ids.json"),
        "log_path": Path("outputs/runner_test/test_2_attempts.jsonl"),
        "manifest_path": Path("outputs/runner_test/test_2_run_manifest.json"),
        "originated": 1,
        "denied": 1
    },
        "final_extension": {
        "sample_path": Path("outputs/final_evaluation/final_extension_200_case_ids_v1.json"),
        "log_path": Path("outputs/final_evaluation/final_extension_200_attempts_v1.jsonl"),
        "manifest_path": Path("outputs/final_evaluation/final_extension_200_run_manifest_v1.json"),
        "originated": 100,
        "denied": 100
    }
}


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


def verify_run_manifest(hashes, config):

    sample_path = config["sample_path"]
    manifest_path = config["manifest_path"]
    log_path = config["log_path"]

    current = {
        "configuration_id": CONFIGURATION_ID,
        "model_id": "qwen/qwen3-1.7b",
        "file_hashes": hashes,
        "sample_sha256": sha256_file(sample_path),
        "originated_count": config["originated"],
        "denied_count": config["denied"]
    }

    if config is PARTITION_CONFIG["final_extension"]:

        original_sample_path = PARTITION_CONFIG[
            "final_evaluation"
        ]["sample_path"]

        current["excluded_sample_sha256"] = (
            sha256_file(original_sample_path)
        )

    if manifest_path.exists():
        saved = json.loads(manifest_path.read_text(encoding="utf-8"))

        if saved != current:
            raise RuntimeError("Run configuration or sample changed. Cannot safely resume.")

    else:
        if log_path.exists() and log_path.stat().st_size > 0:
            raise RuntimeError("Existing assessment log has no run manifest.")

        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        with manifest_path.open(
            "x",
            encoding="utf-8"
        ) as f:
            json.dump(
                current,
                f,
                indent=2
            )


# ------------------------------------------
# 3. Determine whether LLM Studio server is online
# ------------------------------------------

def check_lm_studio():
    """
    Check whether the local LM Studio API
    is reachable before continuing inference.
    """

    client = OpenAI(
        base_url="http://127.0.0.1:1234/v1",
        api_key="lm-studio",
        timeout=10.0,
        max_retries=0
    )

    try:
        client.models.list()
        return True

    except (APIConnectionError, APITimeoutError):
        return False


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
    return (not is_success(record) and error in RETRYABLE_ERRORS)


# ------------------------------------------
# 5. Build an index of previous attempts
# ------------------------------------------

def index_attempts(records):
    index = {}

    for record in records:
        key = (record["case_id"], record["condition"], record["run_number"])
        index.setdefault(key, []).append(record)

    for attempts in index.values():
        attempts.sort(key=lambda r: r["attempt_number"])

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
    hashes,
    log_path
):
    messages = build_messages(application=application, condition=condition)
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
    append_attempt(attempt, log_path=log_path)
    return attempt


# ------------------------------------------
# 8. Select balanced applications
# ------------------------------------------

def select_balanced_applications(applications, partition, config):
    """
    Pilot:
        Reuse 25 originated + 25 denied.
    Final:
        Select and freeze 500 originated + 500 denied applications.

    Historical outcomes are used only for sample selection.
    """

    sample_path = config["sample_path"]
    n_originated = config["originated"]
    n_denied = config["denied"]

    expected_n = n_originated + n_denied

# --------------------------------------
# Exclude original final applications
# when selecting the extension.
# --------------------------------------

    excluded_ids = set()

    if partition == "final_extension":

        original_sample_path = PARTITION_CONFIG[
            "final_evaluation"
        ]["sample_path"]

        if not original_sample_path.exists():
            raise FileNotFoundError(
                "Original frozen 1000-case sample "
                "must exist before creating the extension."
            )

        original_ids = json.loads(
            original_sample_path.read_text(
                encoding="utf-8"
            )
        )

        if len(original_ids) != 1000:
            raise ValueError(
                "Original final sample must contain 1000 IDs."
            )

        if len(set(original_ids)) != 1000:
            raise ValueError(
                "Original final sample contains duplicate IDs."
            )

        excluded_ids = set(original_ids)

    # Load historical outcomes
    master = pd.read_parquet(MASTER_PATH, columns=["case_id", "action_taken"])

    if not master["case_id"].is_unique:
        raise ValueError("Duplicate case IDs in master.")

    application_lookup = {
        record["case_id"]: record
        for record in applications
    }

    eligible_ids = set(application_lookup)

    outcomes = master.loc[master["case_id"].isin(eligible_ids), ["case_id", "action_taken"]].copy()

    if len(outcomes) != len(eligible_ids):
        raise ValueError("Some eligible applications lack outcomes.")

    outcomes["action_taken"] = pd.to_numeric(outcomes["action_taken"], errors="raise")

    if partition == "final_extension":

        if not excluded_ids.issubset(eligible_ids):
            raise ValueError(
                "Original final sample contains IDs "
                "outside the final evaluation partition."
            )

        outcomes = outcomes.loc[
            ~outcomes["case_id"].isin(excluded_ids)
        ].copy()

        print(
            "Eligible remaining applications:",
            len(outcomes)
        )

    # Load existing frozen selection
    if sample_path.exists():
        selected_ids = json.loads(sample_path.read_text(encoding="utf-8"))
        print("Reusing frozen sample:", sample_path)

    else:
        # Do not regenerate the original pilot.
        if partition == "pilot":
            raise FileNotFoundError("Original pilot sample is missing.")

        # Prevent creating a new sample when an existing run already has results.
        if (config["log_path"].exists() or config["manifest_path"].exists()):
            raise RuntimeError("Final run files already exist, but the frozen sample is missing.")

        # Balanced random selection
        originated_pool = (
            outcomes.loc[outcomes["action_taken"] == 1]
            .sort_values("case_id")
        )

        denied_pool = (
            outcomes.loc[outcomes["action_taken"] == 3]
            .sort_values("case_id")
        )

        if len(originated_pool) < n_originated:
            raise ValueError("Not enough originated applications.")

        if len(denied_pool) < n_denied:
            raise ValueError("Not enough denied applications.")

        originated = originated_pool.sample(n=n_originated, random_state=SEED)
        denied = denied_pool.sample(n=n_denied, random_state=SEED + 1)
        selected_ids = (originated["case_id"].tolist() + denied["case_id"].tolist())

        # Shuffle the combined sample so applications are not grouped by historical outcome.
        rng = np.random.default_rng(SEED)
        rng.shuffle(selected_ids)

        sample_path.parent.mkdir(parents=True, exist_ok=True)

        # Never overwrite an existing frozen selection.
        with sample_path.open(
            "x",
            encoding="utf-8"
        ) as f:
            json.dump(
                selected_ids,
                f,
                indent=2
            )

        print("Frozen balanced sample saved:", sample_path)

    # Validate frozen selection
    if len(selected_ids) != expected_n:
        raise ValueError(f"Expected {expected_n} selected IDs."
        )

    if len(set(selected_ids)) != expected_n:
        raise ValueError("Duplicate IDs in frozen sample.")

    if partition == "final_extension":

        overlap = set(selected_ids) & excluded_ids

        if overlap:
            raise ValueError(
                f"Extension overlaps original sample: "
                f"{len(overlap)} applications."
            )

    if not set(selected_ids).issubset(eligible_ids):
        raise ValueError("Sample contains IDs outside the selected partition.")

    selected_outcomes = (
        outcomes
        .set_index("case_id")
        .loc[selected_ids, "action_taken"]
    )

    counts = selected_outcomes.value_counts()

    if (
        counts.get(1, 0) != n_originated
        or counts.get(3, 0) != n_denied
    ):
        raise ValueError("Frozen sample does not have the required outcome balance.")

    # Retrieve LLM application records
    selected_applications = [
        application_lookup[case_id]
        for case_id in selected_ids
    ]

    # Verify that historical outcomes are excluded from LLM inputs.
    for record in selected_applications:

        if "action_taken" in record["application"]:
            raise ValueError("Historical outcome leaked into LLM application input.")

    print("\nSelected applications:", expected_n)
    print("Originated:", counts.get(1, 0))
    print("Denied:", counts.get(3, 0))

    return selected_applications

def run_experiment(partition="pilot"):

    if partition not in PARTITION_CONFIG:
        raise ValueError(
            f"Unknown partition: {partition}"
        )

    config = PARTITION_CONFIG[partition]

    if partition == "pilot":
        applications = load_pilot_applications()
    else:
        applications = load_final_applications()

    applications = select_balanced_applications(applications, partition, config)
    hashes = configuration_hashes()
    verify_run_manifest(hashes, config)

    log_path = config["log_path"]
    existing_records = load_attempts(log_path)
    attempt_index = index_attempts(existing_records)

    print("\nPartition:", partition)
    print("Applications selected:", len(applications))
    print("Expected assessments:", len(applications) * len(CONDITIONS))
    print("Existing attempts:", len(existing_records))

    completed = 0
    unresolved = 0
    new_attempts = 0

    # Run application by application
    for application_record in applications:
        case_id = application_record["case_id"]
        application = application_record["application"]

        print("\nApplication:", case_id)

        for condition in CONDITIONS:
            key = (case_id, condition, RUN_NUMBER)

            previous = attempt_index.get(key, [])
            attempt_number = next_attempt_number(previous)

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

                if not check_lm_studio():
                    raise RuntimeError(
                        "LM Studio is unavailable. "
                        "Experiment stopped safely. "
                        "Restart the server and rerun the same command to resume."
                    )


                try:
                    attempt = execute_attempt(
                        case_id=case_id,
                        application=application,
                        condition=condition,
                        attempt_number=attempt_number,
                        hashes=hashes,
                        log_path=log_path
                    )

                except (APIConnectionError, APITimeoutError) as exc:
                    raise RuntimeError(
                        "LM Studio connection lost during inference. "
                        "Experiment stopped without recording an exhausted assessment attempt. "
                        "Restart LM Studio and rerun the same command to resume."
                    ) from exc

                new_attempts += 1
                attempt_index.setdefault(key, []).append(attempt)

                print(
                    "Status:", attempt["validation_status"],
                    "| Error:", attempt["error_type"],
                    "| Seconds:", attempt["elapsed_seconds"]
                )

                attempt_number = next_attempt_number(attempt_index[key])

            if any(is_success(r) for r in attempt_index[key]):
                completed += 1
            else:
                unresolved += 1

    print("\nExperiment finished.")
    print("Partition:", partition)
    print("Completed assessments:", completed)
    print("Unresolved assessments:", unresolved)
    print("New attempts:", new_attempts)
    print("Log:", log_path)


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--partition",
        choices=["pilot", "final_evaluation", "final_extension", "test"],
        default="test"
    )

    args = parser.parse_args()

    run_experiment(
        partition=args.partition
    )

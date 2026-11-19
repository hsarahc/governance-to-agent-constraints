
import json
import os
from pathlib import Path
from datetime import datetime, timezone


DEFAULT_LOG_PATH = Path("outputs/final_evaluation/final_attempts_v1.jsonl")

CONDITIONS = ["baseline", "framework_A", "framework_B", "framework_AB"]

def attempt_key(record):
    return (
        record["case_id"],
        record["condition"],
        record["run_number"],
        record["attempt_number"]
    )

def load_attempts(log_path=DEFAULT_LOG_PATH):
    log_path = Path(log_path)

    if not log_path.exists():
        return []

    records = []
    seen = set()

    with log_path.open("r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):

            if not line.strip():
                continue

            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSONL record at line "
                    f"{line_number}: {exc}"
                ) from exc

            key = attempt_key(record)

            if key in seen:
                raise ValueError(f"Duplicate attempt in log: {key}")

            seen.add(key)
            records.append(record)

    return records

def make_attempt_record(
    case_id,
    condition,
    messages,
    inference_result,
    prompt_metadata,
    configuration_id,
    run_number=1,
    attempt_number=1
):
    if not isinstance(case_id, str) or not case_id.strip():
        raise ValueError("case_id must be nonempty.")

    if condition not in CONDITIONS:
        raise ValueError(f"Unknown condition: {condition}")

    if run_number < 1 or attempt_number < 1:
        raise ValueError("Run and attempt numbers must be positive.")

    if not isinstance(messages, list) or len(messages) != 2:
        raise ValueError("Expected one system and one user message.")

    if (messages[0].get("role") != "system" or messages[1].get("role") != "user"):
        raise ValueError("Unexpected message roles.")

    valid = (
        inference_result["structurally_valid"]
        and inference_result["error_type"] is None
        and inference_result["finish_reason"] == "stop"
    )
    status = ("SUCCESS" if valid else "TECHNICAL_FAILURE")
    record = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),

        "case_id": case_id,
        "condition": condition,
        "run_number": run_number,
        "attempt_number": attempt_number,

        "prompt_metadata": prompt_metadata,
        "configuration_id": configuration_id,

        "model_requested": inference_result["model_requested"],
        "model_returned": inference_result["model_returned"],
        "response_id": inference_result["response_id"],
        
        "request": messages,

        "raw_response": inference_result["raw_response"],
        "parsed_output": inference_result["parsed_output"],

        "structurally_valid": inference_result["structurally_valid"],
        "validation_status": status,
        "error_type": inference_result["error_type"],
        "error_message": inference_result["error_message"],
        "finish_reason": inference_result["finish_reason"],

        "elapsed_seconds": inference_result["elapsed_seconds"],
        "prompt_tokens": inference_result["prompt_tokens"],
        "completion_tokens": inference_result["completion_tokens"],
        "reasoning_tokens": inference_result["reasoning_tokens"],
        "reasoning_characters": inference_result["reasoning_characters"],
        "reasoning_content": inference_result["reasoning_content"]
    }
    json.dumps(record, allow_nan=False)
    return record


def append_attempt(record, log_path=DEFAULT_LOG_PATH):
    """
    Append one assessment attempt to the JSONL log.
    Duplicate prevention is handled by the application runner's in-memory attempt index.
    Each record is flushed and synchronized immediately for crash resilience.
    """

    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    # Validate record identity.
    attempt_key(record)

    # Ensure the record is JSON-compatible.
    line = json.dumps(record, ensure_ascii=False, allow_nan=False)

    # Append and synchronize immediately.
    with log_path.open(
        "a",
        encoding="utf-8"
    ) as f:

        f.write(line + "\n")
        f.flush()
        os.fsync(f.fileno())

    return log_path



import sys
import tempfile
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC_DIR))

from assessment_logger import (
    make_attempt_record,
    append_attempt,
    load_attempts
)


# ------------------------------------------
# 1. Synthetic request
# ------------------------------------------

messages = [
    {
        "role": "system",
        "content": "Apply the supplied credit policy."
    },
    {
        "role": "user",
        "content": '{"debt_to_income_ratio": "30"}'
    }
]

# This test checks logging, not input validation.
# The real prompt builder enforces seven fields.


# ------------------------------------------
# 2. Synthetic inference result
# ------------------------------------------

result = {
    "response_id": "test_response_001",
    "model_requested": "qwen/qwen3-1.7b",
    "model_returned": "qwen/qwen3-1.7b",

    "raw_response": '{"recommendation": "PASS"}',
    "parsed_output": {"recommendation": "PASS"},

    "structurally_valid": True,
    "error_type": None,
    "error_message": None,
    "finish_reason": "stop",

    "elapsed_seconds": 12.5,
    "prompt_tokens": 500,
    "completion_tokens": 200,
    "reasoning_tokens": 100,
    "reasoning_characters": 350,
    "reasoning_content": "Synthetic reasoning."
}


# ------------------------------------------
# 3. Run tests in temporary directory
# ------------------------------------------

with tempfile.TemporaryDirectory() as temp_dir:

    log_path = (
        Path(temp_dir) / "test_attempts.jsonl"
    )

    attempt = make_attempt_record(
        case_id="test_case_001",
        condition="baseline",
        messages=messages,
        inference_result=result,
        prompt_metadata={
            "prompt_version": "1.0",
            "policy_version": "1.0"
        },
        configuration_id="test_config",
        run_number=1,
        attempt_number=1
    )

    # Test A: Save record
    append_attempt(attempt, log_path)

    assert log_path.exists()

    # Test B: Read record
    records = load_attempts(log_path)

    assert len(records) == 1
    assert records[0]["case_id"] == "test_case_001"
    assert records[0]["validation_status"] == "SUCCESS"

    print("Record persistence test passed.")

    # Test C: Reject duplicate attempt
    try:
        append_attempt(attempt, log_path)
    except ValueError:
        print("Duplicate prevention test passed.")
    else:
        raise AssertionError(
            "Duplicate attempt was accepted."
        )

    # Test D: Preserve a second technical attempt
    retry = make_attempt_record(
        case_id="test_case_001",
        condition="baseline",
        messages=messages,
        inference_result=result,
        prompt_metadata={
            "prompt_version": "1.0",
            "policy_version": "1.0"
        },
        configuration_id="test_config",
        run_number=1,
        attempt_number=2
    )

    append_attempt(retry, log_path)

    assert len(load_attempts(log_path)) == 2

    print("Attempt numbering test passed.")

print("All assessment logger tests passed.")

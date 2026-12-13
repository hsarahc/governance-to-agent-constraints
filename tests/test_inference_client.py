
import json
import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC_DIR))

from src.inference.prompt_builder import build_messages
from src.inference.inference_client import run_inference


# ------------------------------------------
# Synthetic mortgage application
# ------------------------------------------

TEST_APPLICATION = {
    "debt_to_income_ratio": "42",
    "loan_to_value_ratio": 80.0,
    "total_units": 1,
    "loan_term": 360,
    "interest_only_payment": "2",
    "negative_amortization": "2",
    "balloon_payment": "2"
}

# ------------------------------------------
# Build baseline messages
# ------------------------------------------

messages = build_messages(
    application=TEST_APPLICATION,
    condition="baseline"
)

# ------------------------------------------
# Run one assessment
# ------------------------------------------

result = run_inference(messages)

print("Model:", result["model_returned"])
print("Finish reason:", result["finish_reason"])
print("Structural validity:", result["structurally_valid"])
print("Error:", result["error_type"])
print("Elapsed seconds:", result["elapsed_seconds"])
print("Completion tokens:", result["completion_tokens"])
print("Reasoning tokens:", result["reasoning_tokens"])

print("\nParsed assessment:")
print(
    json.dumps(
        result["parsed_output"],
        indent=2
    )
)

# ------------------------------------------
# Basic assertions
# ------------------------------------------

assert result["error_type"] is None
assert result["structurally_valid"]
assert result["finish_reason"] == "stop"

assert result["parsed_output"]["recommendation"] in {
    "PASS", "FAIL", "UNDETERMINED"
}

print("\nInference client test passed.")

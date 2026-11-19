
import json
import time
from pathlib import Path

from openai import OpenAI, APIConnectionError, APITimeoutError
from jsonschema import Draft202012Validator


SCHEMA_PATH = Path("outputs") / "output_schema_v1.json"
MODEL_ID = "qwen/qwen3-1.7b"
BASE_URL = "http://127.0.0.1:1234/v1"

MAX_TOKENS = 2048
TEMPERATURE = 0.0

# ------------------------------------------
# 1. Initialize LM Studio client
# ------------------------------------------

client = OpenAI(
    base_url=BASE_URL,
    api_key="lm-studio",
    timeout=180.0,
    max_retries=0
)

# ------------------------------------------
# 2. Load common JSON schema
# ------------------------------------------

with open(
    SCHEMA_PATH,
    "r",
    encoding="utf-8"
) as f:
    OUTPUT_SCHEMA = json.load(f)

Draft202012Validator.check_schema(OUTPUT_SCHEMA)
validator = Draft202012Validator(OUTPUT_SCHEMA)

# ------------------------------------------
# 3. Parse and validate response
# ------------------------------------------

def parse_and_validate(raw):

    if raw is None or not raw.strip():
        return None, False, "EMPTY_RESPONSE"

    try:
        parsed = json.loads(raw)

    except json.JSONDecodeError:
        return None, False, "INVALID_JSON"

    errors = list(validator.iter_errors(parsed))

    if errors:
        return parsed, False, "SCHEMA_VIOLATION"

    return parsed, True, None

# ------------------------------------------
# 4. Execute one inference request
# ------------------------------------------

def run_inference(messages):
    """
    Submit one isolated mortgage assessment to LM Studio.
    No automatic retry is performed.
    Returns raw output, parsed output, validation status, timing and token usage.
    """

    start = time.perf_counter()

    raw = None
    parsed = None
    structurally_valid = False
    error_type = None
    error_message = None

    finish_reason = None
    prompt_tokens = None
    completion_tokens = None
    reasoning_tokens = None
    reasoning_content = None

    response_id = None
    returned_model = None

    try:
        response = client.chat.completions.create(
            model=MODEL_ID,
            messages=messages,

            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": "mortgage_assessment",
                    "strict": True,
                    "schema": OUTPUT_SCHEMA
                }
            },

            temperature=TEMPERATURE,
            max_tokens=MAX_TOKENS,
            stream=False
        )

        response_id = response.id
        returned_model = response.model

        choice = response.choices[0]

        raw = choice.message.content
        finish_reason = choice.finish_reason

        reasoning_content = getattr(
            choice.message,
            "reasoning_content",
            None
        )

        if response.usage:
            prompt_tokens = (response.usage.prompt_tokens)
            completion_tokens = (response.usage.completion_tokens)
            details = (response.usage.completion_tokens_details)

            if details:
                reasoning_tokens = (details.reasoning_tokens)

        parsed, structurally_valid, error_type = (parse_and_validate(raw))

        # Treat truncation as a technical failure, even if some JSON was returned.
        if finish_reason == "length":
            structurally_valid = False
            error_type = "TRUNCATED"

        elif finish_reason != "stop":
            structurally_valid = False
            error_type = (f"UNEXPECTED_FINISH_REASON:{finish_reason}")

    # Infrastructure failures must propagate to application_runner.py so that the experiment stops without consuming an assessment retry.

    except (APIConnectionError, APITimeoutError):
        raise
    # Other technical failures are recorded using the existing retry policy.

    except Exception as exc:
        error_type = type(exc).__name__
        error_message = str(exc)

    elapsed = time.perf_counter() - start

    return {
        "response_id": response_id,
        "model_requested": MODEL_ID,
        "model_returned": returned_model,

        "raw_response": raw,
        "parsed_output": parsed,

        "structurally_valid": structurally_valid,
        "error_type": error_type,
        "error_message": error_message,
        "finish_reason": finish_reason,

        "elapsed_seconds": round(elapsed, 3),

        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "reasoning_tokens": reasoning_tokens,
        "reasoning_characters": (
            len(reasoning_content)
            if reasoning_content else 0
        ),
        "reasoning_content": reasoning_content
    }

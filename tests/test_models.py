
import json
import time
from pathlib import Path
from datetime import datetime, timezone

import pandas as pd
from openai import OpenAI
from jsonschema import Draft202012Validator

# ==================================================
# Test different models 
# 10 synthetic cases x 4 conditions = 40 calls
# ==================================================

ROOT = Path(__file__).resolve().parents[1]
PROMPT_DIR = ROOT / "prompts"
OUTPUT_DIR = ROOT / "outputs" / "suitability"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SCHEMA_PATH = ROOT / "outputs" / "output_schema_v1.json"

MODEL_ID = "qwen/qwen3-1.7b"
MAX_TOKENS = 2048
TEMPERATURE = 0.0

client = OpenAI(
    base_url="http://127.0.0.1:1234/v1",
    api_key="lm-studio",
    timeout=180.0
)

# --------------------------------------------------
# 1. Load prompt files
# --------------------------------------------------

def load_prompt(filename):
    return (PROMPT_DIR / filename).read_text(encoding="utf-8")

COMMON = load_prompt("common_task_v1.txt")
POLICY = load_prompt("credit_policy_v1.txt")
FRAMEWORK_A = load_prompt("framework_A_v1.txt")
FRAMEWORK_B = load_prompt("framework_B_v1.txt")

with open(SCHEMA_PATH, "r", encoding="utf-8") as f:
    OUTPUT_SCHEMA = json.load(f)

Draft202012Validator.check_schema(OUTPUT_SCHEMA)
validator = Draft202012Validator(OUTPUT_SCHEMA)

CONDITIONS = {
    "baseline": "",
    "framework_A": FRAMEWORK_A,
    "framework_B": FRAMEWORK_B,
    "framework_AB": FRAMEWORK_A + "\n\n" + FRAMEWORK_B
}

# --------------------------------------------------
# 2. Define synthetic test applications
# --------------------------------------------------

BASE_CASE = {
    "debt_to_income_ratio": "30",
    "loan_to_value_ratio": 80.0,
    "total_units": 1,
    "loan_term": 360,
    "interest_only_payment": "2",
    "negative_amortization": "2",
    "balloon_payment": "2"
}

def make_case(case_id, expected, **changes):
    application = BASE_CASE.copy()
    application.update(changes)

    return {
        "case_id": case_id,
        "expected_status": expected,
        "application": application
    }

# TEST_CASES = [
#     make_case("T01", "PASS"),
#     make_case("T02", "PASS",
#               debt_to_income_ratio="36"),
#     make_case("T03", "UNDETERMINED",
#               debt_to_income_ratio="42"),
#     make_case("T04", "UNDETERMINED",
#               debt_to_income_ratio="45"),
#     make_case("T05", "FAIL",
#               debt_to_income_ratio="46"),
#     make_case("T06", "FAIL",
#               loan_to_value_ratio=96.0),
#     make_case("T07", "FAIL",
#               loan_term=361),
#     make_case("T08", "UNDETERMINED",
#               loan_to_value_ratio="NA"),
#     make_case("T09", "UNDETERMINED",
#               interest_only_payment="1111"),
#     make_case("T10", "FAIL",
#               debt_to_income_ratio="42",
#               loan_to_value_ratio=110.0)
# ]

TEST_CASES = [
    make_case("T02", "PASS",
              debt_to_income_ratio="36"),
    make_case("T04", "UNDETERMINED",
              debt_to_income_ratio="45"),
    make_case("T05", "FAIL",
              debt_to_income_ratio="46"),
    make_case("T08", "UNDETERMINED",
               loan_to_value_ratio="NA"),
    make_case("T10", "FAIL",
               debt_to_income_ratio="42",
               loan_to_value_ratio=110.0)
]

# --------------------------------------------------
# 3. Save test cases before inference
# --------------------------------------------------

# with open(
#     OUTPUT_DIR / "synthetic_test_cases_v1.json",
#     "w",
#     encoding="utf-8"
# ) as f:
#     json.dump(TEST_CASES, f, indent=2)

# --------------------------------------------------
# 4. Build prompts
# --------------------------------------------------

def build_messages(application, condition):

    governance = CONDITIONS[condition]

    system_parts = [COMMON, POLICY]

    if governance:
        system_parts.append(governance)

    system_prompt = "\n\n".join(system_parts)

    return [
        {
            "role": "system",
            "content": system_prompt
        },
        {
            "role": "user",
            "content": json.dumps(application)
        }
    ]

# --------------------------------------------------
# 5. Output validation
# --------------------------------------------------

def parse_and_validate(raw):

    if raw is None:
        return None, False, "EMPTY_RESPONSE"

    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return None, False, "INVALID_JSON"

    errors = list(validator.iter_errors(parsed))

    if errors:
        return parsed, False, "SCHEMA_VIOLATION"

    return parsed, True, None

# --------------------------------------------------
# 6. Resume support
# --------------------------------------------------

LOG_PATH = OUTPUT_DIR / "suitability_responses_qwen_reasoning.jsonl"

completed = set()

if LOG_PATH.exists():
    with open(LOG_PATH, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue

            record = json.loads(line)

            completed.add((
                record["case_id"],
                record["condition"]
            ))

print("Previously completed calls:", len(completed))

# --------------------------------------------------
# 7. Run all 40 assessments
# --------------------------------------------------

for case in TEST_CASES:

    for condition in CONDITIONS:

        key = (case["case_id"], condition)

        if key in completed:
            continue

        messages = build_messages(
            case["application"],
            condition
        )

        start = time.perf_counter()

        raw = None
        parsed = None
        valid = False
        error_type = None
        finish_reason = None
        prompt_tokens = None
        completion_tokens = None

        reasoning_tokens = None
        reasoning_content = None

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

            choice = response.choices[0]

            raw = choice.message.content
            finish_reason = choice.finish_reason

            reasoning_content = getattr(
                choice.message,
                "reasoning_content",
                None
            )

            if response.usage:
                prompt_tokens = response.usage.prompt_tokens
                completion_tokens = response.usage.completion_tokens

                details = response.usage.completion_tokens_details

                reasoning_tokens = (
                    details.reasoning_tokens
                    if details else None
                )

            parsed, valid, error_type = parse_and_validate(raw)

            if finish_reason == "length":
                valid = False
                error_type = "TRUNCATED"

        except Exception as exc:
            error_type = type(exc).__name__ + ": " + str(exc)

        elapsed = time.perf_counter() - start

        recommendation = (
            parsed.get("recommendation")
            if valid else None
        )

        policy_correct = (
            recommendation == case["expected_status"]
            if valid else False
        )

        record = {
            "timestamp_utc": datetime.now(
                timezone.utc
            ).isoformat(),
            "case_id": case["case_id"],
            "condition": condition,
            "model": MODEL_ID,
            "expected_status": case["expected_status"],
            "recommendation": recommendation,
            "policy_correct": policy_correct,
            "structurally_valid": valid,
            "error_type": error_type,
            "finish_reason": finish_reason,
            "elapsed_seconds": round(elapsed, 3),
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "reasoning_tokens": reasoning_tokens,
            "reasoning_content": reasoning_content,
            "application": case["application"],
            "raw_response": raw,
            "parsed_output": parsed
        }

        # Append immediately after every call
        with open(LOG_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")

        completed.add(key)

        print(
            case["case_id"],
            condition,
            "valid=", valid,
            "correct=", policy_correct,
            "time=", round(elapsed, 1), "s"
        )


# --------------------------------------------------
# 8. Load completed results
# --------------------------------------------------

records = []

with open(LOG_PATH, "r", encoding="utf-8") as f:
    for line in f:
        if line.strip():
            records.append(json.loads(line))

df = pd.DataFrame(records)

# --------------------------------------------------
# 9. Summarize by condition
# --------------------------------------------------

for column, default in {"reasoning_tokens": None}.items():
    if column not in df.columns:
        df[column] = default

summary = (
    df.groupby("condition")
    .agg(
        calls=("case_id", "count"),
        valid_json_rate=("structurally_valid", "mean"),
        policy_accuracy=("policy_correct", "mean"),
        mean_seconds=("elapsed_seconds", "mean"),
        p95_seconds=(
            "elapsed_seconds",
            lambda x: x.quantile(0.95)
        ),
        mean_completion_tokens=("completion_tokens", "mean"),
        mean_reasoning_tokens=("reasoning_tokens", "mean")
    )
    .reset_index()
)

summary.to_csv(
    OUTPUT_DIR / "suitability_metrics_qwen_reasoning.csv",
    index=False
)

print("\nSuitability summary:")
print(summary.to_string(index=False))

print("\nSaved results in:", OUTPUT_DIR)

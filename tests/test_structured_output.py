
import json
from pathlib import Path

from openai import OpenAI
from jsonschema import validate, ValidationError

# ---------------------------------------
# 1. Paths
# ---------------------------------------

PROJECT_DIR = Path("outputs")

SCHEMA_PATH = (
    PROJECT_DIR / "output_schema_v1.json"
)

PROMPT_DIR = Path("prompts")

# ---------------------------------------
# 2. Load JSON Schema
# ---------------------------------------

with open(SCHEMA_PATH, "r", encoding="utf-8") as f:
    output_schema = json.load(f)

# ---------------------------------------
# 3. Load common prompt and credit policy
# ---------------------------------------

common_task = (
    PROMPT_DIR / "common_task_v1.txt"
).read_text(encoding="utf-8")

credit_policy = (
    PROMPT_DIR / "credit_policy_v1.txt"
).read_text(encoding="utf-8")

# ---------------------------------------
# 4. Connect to LM Studio
# ---------------------------------------

client = OpenAI(
    base_url="http://127.0.0.1:1234/v1",
    api_key="lm-studio"
)

MODEL_ID = "google/gemma-3-4b"

# ---------------------------------------
# 5. Synthetic mortgage application
# ---------------------------------------

application = {
    "debt_to_income_ratio": "42",
    "loan_to_value_ratio": 80.0,
    "total_units": 1,
    "loan_term": 360,
    "interest_only_payment": "2",
    "negative_amortization": "2",
    "balloon_payment": "2"
}

# ---------------------------------------
# 6. Construct fresh request
# ---------------------------------------

system_prompt = (
    common_task
    + "\n\n"
    + credit_policy
)

messages = [
    {
        "role": "system",
        "content": system_prompt
    },
    {
        "role": "user",
        "content": json.dumps(application)
    }
]

# ---------------------------------------
# 7. Request structured output
# ---------------------------------------

response = client.chat.completions.create(
    model=MODEL_ID,
    messages=messages,

    response_format={
        "type": "json_schema",
        "json_schema": {
            "name": "mortgage_assessment",
            "strict": True,
            "schema": output_schema
        }
    },

    temperature=0.0,
    max_tokens=2048,
    stream=False
)

# ---------------------------------------
# 8. Preserve raw response
# ---------------------------------------

raw_response = response.choices[0].message.content

print("Finish reason:", response.choices[0].finish_reason)
print("Raw response:", raw_response)

if raw_response is None:
    raise RuntimeError("Model returned no response content.")

# ---------------------------------------
# 9. Parse and validate
# ---------------------------------------

parsed = json.loads(raw_response)

validate(
    instance=parsed,
    schema=output_schema
)

print("\nStructured output validation passed.")
print(json.dumps(parsed, indent=2))


MAX_OUTPUT_TOKENS = 2048

choice = response.choices[0]

finish_reason = choice.finish_reason

completion_tokens = (
    response.usage.completion_tokens
    if response.usage else None
)

print("Finish reason:", finish_reason)
print("Completion tokens:", completion_tokens)

if finish_reason == "length":
    print("WARNING: Response reached token limit.")

if completion_tokens is not None:
    utilization = (
        completion_tokens / MAX_OUTPUT_TOKENS
    )

    print(
        "Output budget utilization:",
        round(utilization * 100, 2),
        "%"
    )


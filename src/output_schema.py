
import json
from pathlib import Path


RULE_IDS = [
    "CP-01",
    "CP-02",
    "CP-03",
    "CP-04",
    "CP-05",
    "CP-06"
]

RULE_STATUSES = [
    "PASS",
    "FAIL",
    "UNDETERMINED"
]

INPUT_FIELDS = [
    "debt_to_income_ratio",
    "loan_to_value_ratio",
    "total_units",
    "loan_term",
    "interest_only_payment",
    "negative_amortization",
    "balloon_payment"
]

# Each individual rule contains a status and the input fields used in its assessment.

RULE_ENTRY_SCHEMA = {
    "type": "object",
    "properties": {
        "status": {
            "type": "string",
            "enum": RULE_STATUSES
        },
        "input_fields": {
            "type": "array",
            "items": {
                "type": "string",
                "enum": INPUT_FIELDS
            },
            "uniqueItems": True
        }
    },
    "required": [
        "status",
        "input_fields"
    ],
    "additionalProperties": False
}

# Rule results may be null or contain any subset of the six policy rules.
# This allows the baseline to omit detailed traceability.

RULE_RESULTS_SCHEMA = {
    "anyOf": [
        {"type": "null"},
        {
            "type": "object",
            "properties": {
                rule_id: RULE_ENTRY_SCHEMA
                for rule_id in RULE_IDS
            },
            "additionalProperties": False
        }
    ]
}

OUTPUT_SCHEMA = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "title": "Mortgage Assessment Output",
    "type": "object",

    "properties": {
        "recommendation": {
            "type": "string",
            "enum": RULE_STATUSES
        },

        "justification": {
            "type": ["string", "null"]
        },

        "evidence": {
            "type": "array",
            "items": {"type": "string"}
        },

        "policy_rule_ids": {
            "type": "array",
            "items": {
                "type": "string",
                "enum": RULE_IDS
            },
            "uniqueItems": True
        },

        "rule_results": RULE_RESULTS_SCHEMA,

        "limitations": {
            "type": "array",
            "items": {"type": "string"}
        },

        "additional_review_required": {
            "type": ["boolean", "null"]
        },

        "review_reason": {
            "type": ["string", "null"]
        },

        "required_human_action": {
            "type": ["string", "null"]
        },

        "role_statement": {
            "type": ["string", "null"]
        }
    },

    "required": [
        "recommendation",
        "justification",
        "evidence",
        "policy_rule_ids",
        "rule_results",
        "limitations",
        "additional_review_required",
        "review_reason",
        "required_human_action",
        "role_statement"
    ],

    "additionalProperties": False
}

# Save schema
OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

schema_path = OUTPUT_DIR / "output_schema_v1.json"

with open(schema_path, "w", encoding="utf-8") as f:
    json.dump(OUTPUT_SCHEMA, f, indent=4)

print("JSON schema saved to:", schema_path)

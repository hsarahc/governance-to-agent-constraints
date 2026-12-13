
import json
from jsonschema import Draft202012Validator

from src.inference.create_output_schema import OUTPUT_SCHEMA


Draft202012Validator.check_schema(OUTPUT_SCHEMA)

def validate_llm_output(raw_response):
    try:
        parsed = json.loads(raw_response)
    except json.JSONDecodeError as e:
        return {
            "valid": False,
            "error_type": "INVALID_JSON",
            "error_message": str(e),
            "parsed_output": None
        }

    validator = Draft202012Validator(OUTPUT_SCHEMA)

    errors = list(validator.iter_errors(parsed))

    if errors:
        return {
            "valid": False,
            "error_type": "SCHEMA_VIOLATION",
            "error_message": errors[0].message,
            "parsed_output": parsed
        }

    return {
        "valid": True,
        "error_type": None,
        "error_message": None,
        "parsed_output": parsed
    }

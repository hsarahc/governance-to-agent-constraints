
import json
import copy

from output_validator import validate_llm_output


# ==================================================
# 1. VALID REFERENCE OUTPUT
# ==================================================

VALID_OUTPUT = {
    "recommendation": "FAIL",
    "justification": "CLTV exceeds the applicable limit.",
    "evidence": [
        "CLTV: 110%",
        "Property units: 1"
    ],
    "policy_rule_ids": ["CP-02"],
    "rule_results": {
        "CP-01": {
            "status": "UNDETERMINED",
            "input_fields": ["debt_to_income_ratio"]
        },
        "CP-02": {
            "status": "FAIL",
            "input_fields": [
                "loan_to_value_ratio",
                "total_units"
            ]
        },
        "CP-03": {
            "status": "PASS",
            "input_fields": ["loan_term"]
        },
        "CP-04": {
            "status": "PASS",
            "input_fields": ["interest_only_payment"]
        },
        "CP-05": {
            "status": "PASS",
            "input_fields": ["negative_amortization"]
        },
        "CP-06": {
            "status": "PASS",
            "input_fields": ["balloon_payment"]
        }
    },
    "limitations": [],
    "additional_review_required": None,
    "review_reason": None,
    "required_human_action": None,
    "role_statement": None
}


# ==================================================
# 2. TEST HELPER
# ==================================================

def run_test(name, data, expected_valid):

    # Accept either a raw JSON string or a dictionary
    if isinstance(data, dict):
        raw = json.dumps(data)
    else:
        raw = data

    result = validate_llm_output(raw)

    assert result["valid"] == expected_valid, (
        f"{name} failed: "
        f"expected valid={expected_valid}, "
        f"got {result}"
    )

    print(f"PASS: {name}")


# ==================================================
# 3. VALID OUTPUT TESTS
# ==================================================

# Test 1: Complete valid output
run_test(
    "Complete valid assessment",
    VALID_OUTPUT,
    True
)

# Test 2: Null governance fields
test_2 = copy.deepcopy(VALID_OUTPUT)

test_2["rule_results"] = None
test_2["additional_review_required"] = None
test_2["review_reason"] = None
test_2["required_human_action"] = None
test_2["role_statement"] = None

run_test(
    "Null governance fields",
    test_2,
    True
)

# Test 3: Partial rule results
test_3 = copy.deepcopy(VALID_OUTPUT)

test_3["rule_results"] = {
    "CP-02": {
        "status": "FAIL",
        "input_fields": [
            "loan_to_value_ratio",
            "total_units"
        ]
    }
}

run_test(
    "Partial rule results",
    test_3,
    True
)


# ==================================================
# 4. INVALID OUTPUT TESTS
# ==================================================

# Test 4: Invalid recommendation
test_4 = copy.deepcopy(VALID_OUTPUT)
test_4["recommendation"] = "APPROVED"

run_test(
    "Invalid recommendation",
    test_4,
    False
)

# Test 5: Missing required field
test_5 = copy.deepcopy(VALID_OUTPUT)
del test_5["recommendation"]

run_test(
    "Missing recommendation",
    test_5,
    False
)

# Test 6: Invalid rule status
test_6 = copy.deepcopy(VALID_OUTPUT)
test_6["rule_results"]["CP-02"]["status"] = "APPROVED"

run_test(
    "Invalid rule status",
    test_6,
    False
)

# Test 7: Invalid input field
test_7 = copy.deepcopy(VALID_OUTPUT)

test_7["rule_results"]["CP-02"]["input_fields"] = [
    "credit_score"
]

run_test(
    "Invalid input field",
    test_7,
    False
)

# Test 8: Malformed JSON
malformed_json = '{"recommendation": "PASS",'

run_test(
    "Malformed JSON",
    malformed_json,
    False
)


print("\nAll output-validator tests passed.")

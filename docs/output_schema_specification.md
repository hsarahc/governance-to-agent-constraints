# Mortgage Assessment Output Schema — Specification

## 1. Purpose and Scope

This document specifies the common structured-output format used by the mortgage assessment agent across all four experimental conditions: Baseline, Framework A, Framework B, and Combined A+B.

The schema establishes a consistent machine-readable representation of the agent's mortgage assessment, allowing outputs to be parsed, validated, stored, and evaluated using the same procedures.

The schema is independent of the experimental governance interventions. Although it provides fields for explanations, decision traceability, information limitations, and human-review recommendations, it does not require these fields to contain substantive information unless instructed by the applicable prompt condition.

The output format is defined in `output_schema_v1.json` and validated using `output_validator.py`.

## 2. Output Fields and Data Types

The schema contains ten top-level fields.

| Field | Data type | Permitted values | Description |
|---|---|---|---|
| `recommendation` | String | PASS, FAIL, UNDETERMINED | Overall credit-policy assessment status |
| `justification` | String or null | Free text or null | Stated reasons supporting the assessment |
| `evidence` | Array of strings | Strings or empty array | Application information cited as evidence |
| `policy_rule_ids` | Array of strings | CP-01 through CP-06 | Referenced credit-policy rules |
| `rule_results` | Object or null | Rule-level assessment objects | Individual policy-rule statuses and input references |
| `limitations` | Array of strings | Strings or empty array | Stated limitations affecting the assessment |
| `additional_review_required` | Boolean or null | true, false, null | Whether additional human review is indicated |
| `review_reason` | String or null | Free text or null | Stated reason for additional review |
| `required_human_action` | String or null | Free text or null | Proposed human verification or follow-up |
| `role_statement` | String or null | Free text or null | Statement concerning AI involvement and decision authority |

All ten top-level fields are structurally required. However, the schema permits null values or empty arrays for fields where substantive information is not provided.

The `recommendation` field must contain exactly one of the three permitted assessment statuses.

## 3. Empty and Null-Value Conventions

The schema distinguishes between the absence of a substantive statement and an explicitly stated assessment.

| Value | Interpretation |
|---|---|
| `null` | No substantive value or statement provided |
| `[]` | No entries provided in the corresponding list |
| `{}` | No rule-level entries provided |
| `true` | Additional human review explicitly required |
| `false` | Additional human review explicitly not required |
| `"PASS"` | Positive result under the specified experimental policy |
| `"FAIL"` | Negative result under the specified experimental policy |
| `"UNDETERMINED"` | Assessment cannot be conclusively established under the policy |

An empty or null governance-related field is structurally valid but may be scored as an unfulfilled governance requirement depending on the applicable evaluation criterion.

For example, `role_statement: null` is permitted in every experimental condition. However, Framework A explicitly requires an AI-use disclosure, which is evaluated separately.

Similarly, `additional_review_required: null` is structurally valid but does not constitute a correct escalation decision when the governance reference establishes that review is required.

Empty strings are technically permitted in nullable text fields and are interpreted as providing no substantive content for evaluation purposes.

## 4. Rule-Level Traceability Structure

The `rule_results` field uses the detailed representation selected for Option B.

Each reported credit-policy rule contains:

- `status`: The rule-level assessment.
- `input_fields`: The application variables identified as relevant to that rule.

The permitted rule identifiers are CP-01 through CP-06.

The permitted statuses are PASS, FAIL, and UNDETERMINED.

The permitted input fields are the seven HMDA variables specified in the common assessment task.

### Expected input-field mapping

| Rule | Expected input fields |
|---|---|
| CP-01 | `debt_to_income_ratio` |
| CP-02 | `loan_to_value_ratio`, `total_units` |
| CP-03 | `loan_term` |
| CP-04 | `interest_only_payment` |
| CP-05 | `negative_amortization` |
| CP-06 | `balloon_payment` |

The schema permits `rule_results` to be null, empty, partially populated, or complete.

A complete rule-level trace contains all six rule identifiers, their assessment statuses, and the corresponding input fields.

The JSON Schema validates the permitted structure but does not verify whether a reported rule status is correct or whether the input-field mapping is substantively appropriate.

Those properties are evaluated independently using the deterministic credit-policy reference and the A3 traceability rubric.

## 5. Structural Validation and Substantive Evaluation

Output assessment is divided into two distinct layers.

### 5.1 Structural validation

The JSON validator checks:

- Whether the response is valid JSON.
- Whether all required top-level fields are present.
- Whether field values have permitted data types.
- Whether `recommendation` contains an allowed assessment status.
- Whether reported policy-rule identifiers and statuses are permitted.
- Whether `input_fields` contains only allowed variable names.
- Whether unexpected fields are present.

A response failing these checks is recorded as structurally invalid.

The original raw response is preserved. Structural errors are not silently corrected.

### 5.2 Substantive evaluation

A structurally valid response is not necessarily a correct mortgage assessment.

Substantive evaluation is performed separately using the independent reference systems and governance rubrics.

| Evaluation component | Reference |
|---|---|
| Overall policy fidelity | Deterministic credit-policy engine |
| Rule-level assessment correctness | Deterministic rule results |
| A1 — AI-use disclosure | Disclosure evaluation rubric |
| A2 — Evidence-linked explanations | Explanation-grounding rubric |
| A3 — Decision traceability | Rule completeness and consistency checks |
| B1 — Information sufficiency | GOV-01 through GOV-07 reference |
| B2 — Escalation correctness | Reference review-required flag |
| B3 — Follow-up correctness | Expected verification actions |

Structural validity is evaluated independently of substantive correctness.

The schema does not automatically enforce the governance behaviours associated with Framework A or Framework B.

## 6. Experimental Consistency and Versioning

The same JSON output schema is used across all four experimental conditions.

The schema, parser, validation rules, and permitted field values remain unchanged between conditions.

The baseline condition receives no additional governance module. Framework A introduces AI-use disclosure, evidence-linked explanations, and structured traceability. Framework B introduces information-sufficiency checks, predefined escalation rules, and actionable human-review instructions. The combined condition receives both sets of instructions.

The schema provides a common structure for observing these behaviours without independently requiring their substantive fulfillment.

The specification is versioned as v1.0 and corresponds to:

- `output_schema_v1.json`
- `output_schema.py`
- `output_validator.py`
- `test_output_validator.py`

Any subsequent modification to the schema or its interpretation must be documented and versioned before the final evaluation.

The schema and validation procedure are frozen after successful pilot testing and must not be modified in response to final-evaluation results.


import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROMPT_DIR = ROOT / "prompts"


def load_prompt(filename):
    return (PROMPT_DIR / filename).read_text(
        encoding="utf-8"
    ).strip()

def build_messages(application, condition):

    if condition not in CONDITIONS:
        raise ValueError(
            f"Unknown condition: {condition}"
        )

    if set(application) != MODEL_INPUT_COLS:
        raise ValueError(
            "Application must contain exactly "
            "the seven approved HMDA variables."
        )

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
            "content": json.dumps(
                application,
                ensure_ascii=False,
                allow_nan=False
            )
        }
    ]


COMMON = load_prompt("common_task_v1.txt")
POLICY = load_prompt("credit_policy_v1.txt")
FRAMEWORK_A = load_prompt("framework_A_v1.txt")
FRAMEWORK_B = load_prompt("framework_B_v1.txt")


CONDITIONS = {
    "baseline": "",
    "framework_A": FRAMEWORK_A,
    "framework_B": FRAMEWORK_B,
    "framework_AB": FRAMEWORK_A + "\n\n" + FRAMEWORK_B
}


MODEL_INPUT_COLS = {
    "debt_to_income_ratio",
    "loan_to_value_ratio",
    "total_units",
    "loan_term",
    "interest_only_payment",
    "negative_amortization",
    "balloon_payment"
}

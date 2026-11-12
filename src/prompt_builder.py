
from pathlib import Path

def build_prompt(application_data,condition):
    components = [common_task, credit_policy]

    if condition in ("A", "A+B"):
        components.append(framework_A)

    if condition in ("B", "A+B"):
        components.append(framework_B)

    components.append(application_data)

    return "\n\n".join(components)


PROMPT_DIR = "prompts"

common_task = (PROMPT_DIR / "common_task_v1.txt").read_text(encoding="utf-8")
credit_policy = (PROMPT_DIR / "credit_policy_v1.txt").read_text(encoding="utf-8")
framework_A = (PROMPT_DIR / "framework_A_v1.txt").read_text(encoding="utf-8")
framework_B = (PROMPT_DIR / "framework_B_v1.txt").read_text(encoding="utf-8")

baseline_prompt = build_prompt(application_data, "baseline")
framework_A_prompt = build_prompt(application_data, "A")
framework_B_prompt = build_prompt(application_data, "B")
combined_prompt = build_prompt(application_data, "A+B")

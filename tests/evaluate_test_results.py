import json
import pandas as pd
from pathlib import Path

path = Path(
    "outputs/suitability/"
    "suitability_responses_qwen_full.jsonl"
)

records = [
    json.loads(line)
    for line in path.read_text(
        encoding="utf-8"
    ).splitlines()
    if line.strip()
]

df = pd.DataFrame(records)

errors = df.loc[
    ~df["policy_correct"],
    [
        "case_id",
        "condition",
        "expected_status",
        "recommendation",
        "error_type"
    ]
]

print(errors.to_string(index=False))

print(
    df.groupby("condition")[
        ["prompt_tokens", "completion_tokens"]
    ].agg(["mean", "max"])
)

df["total_tokens"] = (
    df["prompt_tokens"] + df["completion_tokens"]
)

print(
    df.groupby("condition")["total_tokens"]
    .agg(["mean", "max"])
)

print(
    df.groupby("condition")["completion_tokens"]
    .agg(["min", "mean", "max"])
)

print(
    df["finish_reason"].value_counts(dropna=False)
)

df["output_characters"] = (
    df["raw_response"]
    .fillna("")
    .str.len()
)

print(
    df[
        ["completion_tokens", "output_characters"]
    ].describe()
)

print(
    df["reasoning_content"]
    .apply(
        lambda x: (
            "Missing" if x is None
            else f"{len(x)} characters"
        )
    )
    .value_counts()
)

for case_id in ["T02"]:
    print(f"\n===== {case_id} =====")

    subset = df[df["case_id"] == case_id]

    for _, row in subset.iterrows():
        output = row["parsed_output"]

        print("\nCondition:", row["condition"])
        print("Recommendation:", row["recommendation"])

        if isinstance(output, dict):
            print("Justification:", output.get("justification"))

            print(
                "Rule results:",
                json.dumps(
                    output.get("rule_results"),
                    indent=2
                )
            )

import json
import pandas as pd
from pathlib import Path

path = Path(
    "outputs/suitability/"
    "suitability_responses_v1.jsonl"
)

records = [
    json.loads(line)
    for line in path.read_text(
        encoding="utf-8"
    ).splitlines()
    if line.strip()
]

df = pd.DataFrame(records)

comparison = df[
    [
        "case_id",
        "condition",
        "expected_status",
        "recommendation",
        "policy_correct"
    ]
].sort_values(
    ["case_id", "condition"]
)

print(comparison.to_string(index=False))

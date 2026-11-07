import pandas as pd
import json
from pathlib import Path
from sklearn.model_selection import train_test_split


SEED = 2026
TRAIN_SIZE = 0.8
VALIDATION_SIZE = 0.2

OUTPUT_DIR = Path("outputs/logistic_regression")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_parquet("data/processed/hmda_master_v1.parquet")

manifest = pd.read_parquet("data/partitions/partition_manifest_v1.parquet")
development_ids = manifest.loc[manifest["partition"] == "development","case_id"]
df_development = df.loc[df["case_id"].isin(development_ids)].copy()

action = pd.to_numeric(
    df_development["action_taken"],
    errors="coerce"
)

assert action.isin([1, 3]).all(), (
    "Development partition must contain only "
    "action_taken values 1 and 3."
)

print("\nHistorical outcome distribution:")
print(action.value_counts().sort_index())


y = (action == 3).astype(int)

train_ids, val_ids = train_test_split(
    df_development["case_id"].to_numpy(),
    train_size=TRAIN_SIZE,
    test_size=VALIDATION_SIZE,
    random_state=SEED,
    stratify=y
)

assignments = pd.DataFrame({
    "case_id": df_development["case_id"].to_numpy(),
    "action_taken": action.to_numpy(),
    "historical_denied": y.to_numpy()
})

assignments["subset"] = "validation"

assignments.loc[
    assignments["case_id"].isin(train_ids),
    "subset"
] = "training"

df_development["action_taken"].value_counts()  

# --------------------------------------------------
# 6. Calculate class counts
# --------------------------------------------------

class_counts = (
    assignments
    .groupby(["subset", "action_taken"])
    .size()
    .unstack(fill_value=0)
    .rename(columns={
        1: "originated_n",
        3: "denied_n"
    })
    .reindex(columns=["originated_n", "denied_n"])
)

class_counts["total_n"] = class_counts.sum(axis=1)

class_counts["denial_rate"] = (
    class_counts["denied_n"]
    / class_counts["total_n"]
)

print("\nClass distribution:")
print(class_counts)

# --------------------------------------------------
# 8. Save outputs
# --------------------------------------------------

assignments.to_parquet(
    OUTPUT_DIR / "train_validation_assignments.parquet",
    index=False
)

class_counts.to_csv(
    OUTPUT_DIR / "train_validation_class_counts.csv"
)

metadata = {
    "milestone": 4,
    "step": 1,
    "random_state": SEED,
    "train_size": TRAIN_SIZE,
    "validation_size": VALIDATION_SIZE,
    "stratified_by": "action_taken",
    "total_applications": int(len(df_development)),
    "training_applications": int(len(train_ids)),
    "validation_applications": int(len(val_ids)),
    "target_definition": {
        "0": "Historically originated",
        "1": "Historically denied"
    }
}

with open(
    OUTPUT_DIR / "split_metadata.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(metadata, f, indent=4)

print("\nStep 1 completed.")
print("Outputs saved in:", OUTPUT_DIR.resolve())


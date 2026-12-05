
from pathlib import Path
import pandas as pd
import numpy as np

MASTER_PATH = Path("data/processed/hmda_master_v1.parquet")
BASE_DIR = Path("outputs/final_evaluation/evaluation")

EVALUATION_PATH = (BASE_DIR / "block_b" / "automated_evaluation_1200.parquet")
WEIGHTS_PATH = Path("outputs/preprocessing/evaluation_weights_v1.csv")

OUTPUT_DIR = BASE_DIR / "block_c"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CONDITIONS = ["baseline", "framework_A", "framework_B", "framework_AB"]
KEYS = ["case_id", "condition"]
SUBGROUP_COLS = [
    "derived_race",
    "derived_ethnicity",
    "derived_sex"
]

MIN_REPORT_N = 30
PREFERRED_N = 50
MIN_EFFECTIVE_N = 50

# ==================================================
# 1. LOAD DATA
# ==================================================

df_master = pd.read_parquet(MASTER_PATH, columns=["case_id", "action_taken"] + SUBGROUP_COLS)
evaluation = pd.read_parquet(EVALUATION_PATH)
weights_df = pd.read_csv(WEIGHTS_PATH)

# ==================================================
# 2. MERGE DEMOGRAPHIC INFORMATION
# ==================================================

selected_ids = evaluation["case_id"].unique()
demographics = df_master.loc[df_master["case_id"].isin(selected_ids)].copy()

# Validate historical outcomes against master dataset.
outcome_check = evaluation[["case_id", "action_taken"]].drop_duplicates().merge(
    demographics[["case_id", "action_taken"]],
    on="case_id",
    how="left",
    validate="one_to_one",
    suffixes=("_evaluation", "_master")
)

# Preserve original HMDA subgroup categories.
for col in SUBGROUP_COLS:
    demographics[col] = (
        demographics[col]
        .astype("string")
        .str.strip())

    if (demographics[col].isna() | demographics[col].eq("")).any():
        raise ValueError(f"Missing demographic category in {col}")

# Avoid duplicated demographic columns on reruns.
evaluation = evaluation.drop(columns=SUBGROUP_COLS, errors="ignore")

evaluation = evaluation.merge(
    demographics[["case_id"] + SUBGROUP_COLS],
    on="case_id",
    how="left",
    validate="many_to_one",
    indicator=True
)

evaluation = evaluation.drop(columns="_merge")
print("Demographic information merged successfully.")

# ==================================================
# 3. ATTACH POPULATION EVALUATION WEIGHTS
# ==================================================

weight_by_outcome = (
    weights_df.set_index("action_taken")[
        "normalized_weight"
    ].to_dict()
)
evaluation["evaluation_weight"] = (
    evaluation["action_taken"]
    .map(weight_by_outcome)
    .astype(float)
)

# One observation per application.
case_info = evaluation.loc[
    evaluation["condition"].eq("baseline"),
    ["case_id", "action_taken", "evaluation_weight"] + SUBGROUP_COLS
].copy()

# Validate population weighting.
weighted_outcomes = case_info.groupby("action_taken")["evaluation_weight"].sum()
weighted_outcomes = weighted_outcomes / weighted_outcomes.sum()
population_share = weights_df.set_index("action_taken")["population_share"]

print("\nWEIGHTED HISTORICAL OUTCOME DISTRIBUTION")
print(weighted_outcomes.to_string())


# ==================================================
# 4. SUBGROUP SAMPLE DISTRIBUTIONS
# ==================================================

distribution_records = []
total_weight = case_info["evaluation_weight"].sum()

for subgroup_col in SUBGROUP_COLS:
    for subgroup, group in case_info.groupby(subgroup_col, dropna=False):
        n = len(group)
        originated_n = int(group["action_taken"].eq(1).sum())
        denied_n = int(group["action_taken"].eq(3).sum())
        
        weights = group["evaluation_weight"].to_numpy(dtype=float)
        weight_sum = weights.sum()

        effective_n = weight_sum ** 2 / np.square(weights).sum()

        if n < MIN_REPORT_N:
            reporting_status = "COUNTS_ONLY"
        elif n < PREFERRED_N:
            reporting_status = "SMALL_SAMPLE"
        else:
            reporting_status = "REPORTABLE"

        distribution_records.append({
            "subgroup_dimension": subgroup_col,
            "subgroup": subgroup,
            "originated_n": originated_n,
            "denied_n": denied_n,
            "total_n": n,
            "total_pct": n / len(case_info) * 100,
            "sample_denial_rate": denied_n / n,
            "weighted_n": weight_sum,
            "weighted_share_pct": weight_sum / total_weight * 100,
            "weighted_historical_denial_rate": np.average(group["action_taken"].eq(3), weights=weights),
            "effective_n": effective_n,
            "small_effective_n": effective_n < MIN_EFFECTIVE_N,
            "reporting_status": reporting_status
        })

subgroup_distribution = pd.DataFrame(distribution_records)

for subgroup_col in SUBGROUP_COLS:
    print(f"\nSUBGROUP DISTRIBUTION: {subgroup_col}")
    subset = subgroup_distribution.loc[subgroup_distribution["subgroup_dimension"].eq(subgroup_col)]
    print(
        subset[
            [
                "subgroup",
                "originated_n",
                "denied_n",
                "total_n",
                "total_pct",
                "weighted_share_pct",
                "effective_n",
                "small_effective_n",
                "reporting_status"
            ]
        ]
        .sort_values("total_n", ascending=False)
        .round(2)
        .to_string(index=False)
    )

# ==================================================
# 5. SAVE OUTPUTS
# ==================================================

evaluation.to_parquet(OUTPUT_DIR / "subgroup_evaluation_1200.parquet", index=False)
case_info.to_parquet(OUTPUT_DIR / "subgroup_case_information.parquet", index=False)
subgroup_distribution.to_csv(OUTPUT_DIR / "subgroup_sample_distribution.csv", index=False, encoding="utf-8-sig")

print("\nSubgroup evaluation preparation completed.")
print("Outputs saved to:", OUTPUT_DIR)

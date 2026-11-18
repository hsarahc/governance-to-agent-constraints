
import json
import hashlib
from pathlib import Path

import pandas as pd

# ==========================================
# CONFIGURATION
# ==========================================

SEED = 2026

POLICY_PATH = Path("outputs/policy_reference/credit_policy_reference_pilot.parquet")
GOVERNANCE_PATH = Path("outputs/policy_reference/governance_reference_pilot.parquet")
SAMPLE_PATH = Path("outputs/pilot/pilot_50_case_ids_v1.json")

OUTPUT_DIR = Path("outputs/pilot/manual_evaluation")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_PATH = (OUTPUT_DIR /"pilot_v1_1_manual_review_case_ids.json")

TARGET_PER_GROUP = 3
TOTAL_TARGET = 12


# ==========================================
# 1. LOAD FROZEN PILOT CASE IDS
# ==========================================

pilot_ids = json.loads(SAMPLE_PATH.read_text(encoding="utf-8"))

assert len(pilot_ids) == 50
assert len(set(pilot_ids)) == 50


# ==========================================
# 2. LOAD INDEPENDENT REFERENCES
# ==========================================

policy = pd.read_parquet(POLICY_PATH)
governance = pd.read_parquet(GOVERNANCE_PATH)

assert policy["case_id"].is_unique
assert governance["case_id"].is_unique

reference = policy[["case_id", "policy_status"]].merge(
    governance[
        [
            "case_id",
            "expected_issue_ids",
            "review_required"
        ]
    ],
    on="case_id",
    how="inner",
    validate="one_to_one"
)

reference = reference.loc[reference["case_id"].isin(pilot_ids)].copy()

if len(reference) != 50:
    raise ValueError("Expected references for all 50 pilot cases.")


# ==========================================
# 3. NORMALIZE GOVERNANCE ISSUES
# ==========================================

def normalize_issues(value):

    if isinstance(value, (list, tuple)):
        return list(value)

    # Parquet may load lists as NumPy arrays.
    if hasattr(value, "tolist"):
        converted = value.tolist()

        if isinstance(converted, list):
            return converted

    raise ValueError(f"Unexpected issue structure: {value!r}")


reference["issue_list"] = (reference["expected_issue_ids"].apply(normalize_issues))

reference["has_trigger"] = (reference["issue_list"].apply(lambda issues: len(issues) > 0))

# Verify governance reference consistency.
if not (reference["has_trigger"] == reference["review_required"]).all():
    raise ValueError("Governance issues and review flags disagree.")


# ==========================================
# 4. DEFINE SELECTION GROUPS
# ==========================================

g1 = reference.loc[(reference["policy_status"] == "PASS") & (~reference["has_trigger"])].copy()
g2 = reference.loc[(reference["policy_status"] == "FAIL") & (~reference["has_trigger"])].copy()
g3 = reference.loc[(reference["policy_status"] == "UNDETERMINED") & (reference["has_trigger"])].copy()

# Rare governance issues first.
RARE_ISSUES = {"GOV-01", "GOV-03", "GOV-04", "GOV-05", "GOV-06", "GOV-07"}
g4 = reference.loc[reference["issue_list"].apply(lambda issues: bool(set(issues) & RARE_ISSUES))].copy()


# ==========================================
# 5. SELECT CASES
# ==========================================

selected_ids = []
selection_records = []
shortfalls = {}


def select_from_group(group, group_name, target, seed):

    eligible = group.loc[~group["case_id"].isin(selected_ids)].sort_values("case_id")
    n = min(target, len(eligible))
    sampled = eligible.sample(n=n, random_state=seed)

    for case_id in sampled["case_id"]:
        selected_ids.append(case_id)
        selection_records.append({
            "case_id": case_id,
            "selection_group": group_name
        })

    shortfalls[group_name] = target - n


# Prioritize rare governance cases.
select_from_group(g4, "G4_rare_governance", TARGET_PER_GROUP, SEED)
select_from_group(g1, "G1_pass_no_trigger", TARGET_PER_GROUP, SEED + 1)
select_from_group(g2, "G2_fail_no_trigger", TARGET_PER_GROUP, SEED + 2)
select_from_group(g3, "G3_undetermined_trigger", TARGET_PER_GROUP, SEED + 3)


# ==========================================
# 6. FILL REMAINING SLOTS
# ==========================================

remaining = TOTAL_TARGET - len(selected_ids)

if remaining > 0:

    eligible = reference.loc[~reference["case_id"].isin(selected_ids)].sort_values("case_id")

    if len(eligible) < remaining:
        raise ValueError("Not enough unique pilot cases.")

    sampled = eligible.sample(n=remaining, random_state=SEED + 4)

    for case_id in sampled["case_id"]:
        selected_ids.append(case_id)
        selection_records.append({"case_id": case_id, "selection_group": "FILL_remaining"})


# ==========================================
# 7. VALIDATE SELECTION
# ==========================================

assert len(selected_ids) == TOTAL_TARGET
assert len(set(selected_ids)) == TOTAL_TARGET

assert set(selected_ids).issubset(set(pilot_ids))

selected_reference = reference.loc[reference["case_id"].isin(selected_ids)].copy()

print("\nSelected applications:", len(selected_ids))

print("\nPolicy distribution:")
print(selected_reference["policy_status"].value_counts())

print("\nReview distribution:")
print(selected_reference["review_required"].value_counts())

print("\nSelection groups:")
print(pd.DataFrame(selection_records)["selection_group"].value_counts())

print("\nGroup shortfalls:")
print(shortfalls)


# ==========================================
# 8. SAVE FROZEN SELECTION
# ==========================================

selection_manifest = {
    "version": "1.0",
    "purpose": "Milestone 7 manual rubric validation",
    "seed": SEED,
    "target_applications": TOTAL_TARGET,
    "expected_assessments": TOTAL_TARGET * 4,
    "source_sample": str(SAMPLE_PATH),
    "selection_method": (
        "Reference-stratified purposive selection "
        "using policy status and governance issues."
    ),
    "group_targets": {
        "G1_pass_no_trigger": 3,
        "G2_fail_no_trigger": 3,
        "G3_undetermined_trigger": 3,
        "G4_rare_governance": 3
    },
    "group_shortfalls": shortfalls,
    "selected_cases": selection_records
}

if OUTPUT_PATH.exists():

    existing = json.loads(OUTPUT_PATH.read_text(encoding="utf-8"))

    if existing != selection_manifest:
        raise RuntimeError("A different manual-review selection already exists. Do not overwrite it.")

else:

    OUTPUT_PATH.write_text(
        json.dumps(selection_manifest, indent=2), encoding="utf-8"
    )

print("\nSelection saved to:")
print(OUTPUT_PATH)

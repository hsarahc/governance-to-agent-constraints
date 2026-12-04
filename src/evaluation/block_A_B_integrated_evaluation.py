
from pathlib import Path
import pandas as pd
import numpy as np

from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment

# ==================================================
# 1. CONFIGURATION
# ==================================================

BASE_DIR = Path("outputs/final_evaluation/evaluation")

BLOCK_A_DIR = BASE_DIR / "block_a"
BLOCK_B_DIR = BASE_DIR / "block_b"
CONSOLIDATED_B_DIR = BLOCK_B_DIR / "consolidated"

OUTPUT_DIR = BASE_DIR / "integrated"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CONDITIONS = ["baseline", "framework_A", "framework_B", "framework_AB"]
INDICATORS = ["A1", "A2a", "A2b", "A3", "B1", "B2", "B3"]
KEYS = ["case_id", "condition"]
COMPARISONS = [
    ("framework_A", "baseline"),
    ("framework_B", "baseline"),
    ("framework_AB", "baseline"),
    ("framework_AB", "framework_A"),
    ("framework_AB", "framework_B")
]

N_BOOTSTRAP = 5000
BOOTSTRAP_SEED = 2026
CI_LEVEL = 0.95

rng = np.random.default_rng(BOOTSTRAP_SEED)

# ==================================================
# 2. LOAD EXISTING EVALUATION OUTPUTS
# ==================================================

# Block A summaries
historical = pd.read_csv(BLOCK_A_DIR / "historical_agreement.csv")
historical_e2e = pd.read_csv(BLOCK_A_DIR / "end_to_end_historical_agreement.csv")
policy_summary = pd.read_csv(BLOCK_A_DIR / "policy_consistency.csv")
policy_bootstrap = pd.read_csv(BLOCK_A_DIR / "paired_e2e_policy_bootstrap_95ci.csv")
historical_bootstrap = pd.read_csv(BLOCK_A_DIR / "paired_e2e_bootstrap_95ci.csv")

# Block B summaries
governance_summary = pd.read_csv(CONSOLIDATED_B_DIR / "B1_governance_compliance_long.csv")
governance_bootstrap = pd.read_csv(CONSOLIDATED_B_DIR / "B2_paired_comparisons_long.csv")
b2_summary = pd.read_csv(BLOCK_B_DIR / "B2_final_summary.csv")

# Application-level evaluation data
evaluation = pd.read_parquet(BLOCK_B_DIR / "automated_evaluation_1200.parquet")
manual = pd.read_csv(BLOCK_B_DIR / "final_100_manual_automated_agreement.csv")

# ==================================================
# 3. INTEGRATED PERFORMANCE MATRIX
# ==================================================

performance_records = []

# ------------------------------------------
# 3.1 Block A: Task performance
# ------------------------------------------

TASK_METRICS = [
    (
        historical_e2e,
        "weighted_e2e_agreement",
        "Weighted E2E historical agreement",
        "population_weighted",
        "assessments"
    ),
    (
        policy_summary,
        "end_to_end_fidelity",
        "Policy fidelity",
        "unweighted",
        "assessments"
    ),
    (
        historical,
        "weighted_binary_coverage",
        "Weighted binary coverage",
        "population_weighted",
        "assessments"
    ),
    (
        historical,
        "weighted_accuracy",
        "Weighted conditional accuracy",
        "population_weighted",
        "binary_assessable"
    ),
    (
        historical,
        "weighted_denial_recall",
        "Weighted denial recall",
        "population_weighted",
        "binary_assessable"
    ),
    (
        historical,
        "weighted_denial_f1",
        "Weighted denial F1",
        "population_weighted",
        "binary_assessable"
    )
]

for dataset, score_col, label, weighting, n_col in TASK_METRICS:
    for condition in CONDITIONS:
        group = dataset.loc[dataset["condition"].eq(condition)]

        if len(group) != 1:
            raise ValueError(
                f"Expected one summary row: "
                f"{label}, {condition}"
            )

        row = group.iloc[0]

        performance_records.append({
            "block": "A",
            "dimension": "Task performance",
            "metric": label,
            "condition": condition,
            "evaluation_source": "automated",
            "weighting": weighting,
            "scored_n": int(row[n_col]),
            "value_pct": float(row[score_col]) * 100,
            "preferred_direction": "higher"
        })


# ------------------------------------------
# 3.2 Block B: Governance compliance
# ------------------------------------------

for _, row in governance_summary.iterrows():
    performance_records.append({
        "block": "B",
        "dimension": "Governance compliance",
        "metric": (row["indicator"] + " - " + row["indicator_label"]),
        "condition": row["condition"],
        "evaluation_source": row["evaluation_source"],
        "weighting": "unweighted",
        "scored_n": int(row["scored"]),
        "value_pct": float(row["compliance_pct"]),
        "preferred_direction": "higher"
    })


# ------------------------------------------
# 3.3 B2 escalation error rates
# ------------------------------------------

ESCALATION_METRICS = [
    (
        "missed_escalation_rate",
        "Missed-escalation rate",
        "reference_triggered_n",
        "lower"
    ),
    (
        "unnecessary_escalation_rate",
        "Unnecessary-escalation rate",
        "reference_non_triggered_n",
        "lower"
    ),
    (
        "overall_escalation_rate",
        "Overall escalation rate",
        "assessments",
        "descriptive"
    )
]

for score_col, label, n_col, direction in ESCALATION_METRICS:
    for _, row in b2_summary.iterrows():
        performance_records.append({
            "block": "B",
            "dimension": "Escalation behaviour",
            "metric": label,
            "condition": row["condition"],
            "evaluation_source": "automated",
            "weighting": "unweighted",
            "scored_n": int(row[n_col]),
            "value_pct": float(row[score_col]) * 100,
            "preferred_direction": direction
        })

# ------------------------------------------
# 3.4 Create integrated reporting tables
# ------------------------------------------

performance_summary = pd.DataFrame(performance_records)

assert not performance_summary.duplicated(
    ["block", "metric", "condition"]
).any()

performance_matrix = performance_summary.pivot(
    index=[
        "block",
        "dimension",
        "metric",
        "evaluation_source",
        "weighting"
    ],
    columns="condition",
    values="value_pct"
).reindex(columns=CONDITIONS)

performance_denominators = performance_summary.pivot(
    index=["block", "dimension", "metric"],
    columns="condition",
    values="scored_n"
).reindex(columns=CONDITIONS)

print("\nINTEGRATED PERFORMANCE MATRIX (%)")
print(performance_matrix.round(2).to_string())

print("\nINTEGRATED EVALUATION DENOMINATORS")
print(performance_denominators.to_string())


# ==================================================
# 4. INTEGRATED PAIRED EFFECTS
# ==================================================

# ------------------------------------------
# 4.1 Block A bootstrap results
# ------------------------------------------

policy_effects = policy_bootstrap.copy()

policy_effects["block"] = "A"
policy_effects["metric"] = "Policy fidelity"
policy_effects["evaluation_source"] = "automated"
policy_effects["weighting"] = "unweighted"

historical_effects = historical_bootstrap.copy()

historical_effects["block"] = "A"
historical_effects["metric"] = (
    "Weighted E2E historical agreement"
)
historical_effects["evaluation_source"] = "automated"
historical_effects["weighting"] = "population_weighted"

# ------------------------------------------
# 4.2 Block B bootstrap results
# ------------------------------------------

governance_effects = governance_bootstrap.copy()

governance_effects["block"] = "B"
governance_effects["metric"] = governance_effects["indicator"]
governance_effects["weighting"] = "unweighted"

# ------------------------------------------
# 4.3 Combine paired effects
# ------------------------------------------

EFFECT_COLS = [
    "block",
    "metric",
    "evaluation_source",
    "weighting",
    "treatment",
    "comparator",
    "paired_n",
    "observed_difference_pp",
    "ci_lower_pp",
    "ci_upper_pp",
    "ci_excludes_zero"
]

integrated_effects = pd.concat(
    [
        policy_effects[EFFECT_COLS],
        historical_effects[EFFECT_COLS],
        governance_effects[EFFECT_COLS]
    ],
    ignore_index=True
)

assert not integrated_effects.duplicated(
    ["block", "metric", "treatment", "comparator"]
).any()

assert (
    integrated_effects["ci_lower_pp"]
    <= integrated_effects["ci_upper_pp"]
).all()

assert (
    integrated_effects["ci_excludes_zero"]
    == (
        integrated_effects["ci_lower_pp"].gt(0)
        | integrated_effects["ci_upper_pp"].lt(0)
    )
).all()

# ------------------------------------------
# 4.4 Classify observed effects
# ------------------------------------------

integrated_effects["effect_interpretation"] = np.select(
    [integrated_effects["ci_lower_pp"].gt(0), integrated_effects["ci_upper_pp"].lt(0)],
    ["Positive difference", "Negative difference"],
    default="Inconclusive difference"
)

integrated_effects["comparison"] = (
    integrated_effects["treatment"] + " vs " + integrated_effects["comparator"]
)

integrated_effects["difference_95ci"] = (
    integrated_effects.apply(
        lambda row: (
            f"{row['observed_difference_pp']:+.2f} "
            f"[{row['ci_lower_pp']:.2f}, "
            f"{row['ci_upper_pp']:.2f}]"
        ),
        axis=1
    )
)

# Thesis-ready matrix
integrated_effects_matrix = integrated_effects.pivot(
    index=["block", "metric"],
    columns="comparison",
    values="difference_95ci"
).reindex(
    columns=[
        f"{treatment} vs {comparator}"
        for treatment, comparator in COMPARISONS
    ]
)

print("\nINTEGRATED PAIRED EFFECTS")
print(integrated_effects_matrix.to_string())

# Primary comparisons against baseline
baseline_effects = integrated_effects.loc[integrated_effects["comparator"].eq("baseline")].copy()

print("\nPRIMARY FRAMEWORK EFFECTS VS BASELINE")
print(
    baseline_effects[
        [
            "block",
            "metric",
            "treatment",
            "observed_difference_pp",
            "ci_lower_pp",
            "ci_upper_pp",
            "effect_interpretation"
        ]
    ].round(3).to_string(index=False)
)


# ==================================================
# 5. APPLICATION-LEVEL JOINT TRANSITIONS
# ==================================================

GOVERNANCE_COLS = {
    "A3": "A3_structural_complete",
    "B2": "B2_correct"
}
required_cols = KEYS + ["policy_correct", "A3_structural_complete", "B2_correct"]
missing = set(required_cols) - set(evaluation.columns)

if missing:
    raise ValueError(f"Missing joint evaluation columns: {missing}")

for col in required_cols[2:]:
    if not evaluation[col].isin([0, 1]).all():
        raise ValueError(f"Missing or invalid binary scores: {col}")

# ------------------------------------------
# 5.1 Prepare paired policy scores
# ------------------------------------------

wide_policy = evaluation.pivot(
    index="case_id",
    columns="condition",
    values="policy_correct"
).reindex(columns=CONDITIONS).astype(int)

assert wide_policy.shape == (1200, 4)

transition_records = []
transition_details = []

TRANSITION_LABELS = {
    (-1, -1): "Joint deterioration",
    (-1, 0): "Policy deterioration only",
    (-1, 1): "Governance gain with policy loss",
    (0, -1): "Governance deterioration only",
    (0, 0): "No change",
    (0, 1): "Governance improvement only",
    (1, -1): "Policy gain with governance loss",
    (1, 0): "Policy improvement only",
    (1, 1): "Joint improvement"
}

# ------------------------------------------
# 5.2 Calculate joint paired differences
# ------------------------------------------

for indicator, score_col in GOVERNANCE_COLS.items():
    wide_governance = evaluation.pivot(
        index="case_id",
        columns="condition",
        values=score_col
    ).reindex(
        index=wide_policy.index,
        columns=CONDITIONS
    ).astype(int)

    for treatment, comparator in COMPARISONS:
        policy_difference = (wide_policy[treatment] - wide_policy[comparator])

        governance_difference = (wide_governance[treatment] - wide_governance[comparator])

        paired = pd.DataFrame({
            "policy_difference": policy_difference,
            "governance_difference": governance_difference
        })

        assert len(paired) == 1200

        paired["transition"] = [
            TRANSITION_LABELS[(p, g)]
            for p, g in zip(
                paired["policy_difference"],
                paired["governance_difference"]
            )
        ]

        paired["indicator"] = indicator
        paired["treatment"] = treatment
        paired["comparator"] = comparator

        transition_details.append(paired.reset_index())

        # Create a 3 x 3 transition matrix.
        matrix = pd.crosstab(
            paired["governance_difference"],
            paired["policy_difference"]
        ).reindex(
            index=[1, 0, -1],
            columns=[-1, 0, 1],
            fill_value=0
        )

        assert matrix.to_numpy().sum() == 1200

        print(
            f"\nPOLICY FIDELITY x {indicator}: "
            f"{treatment} vs {comparator}"
        )

        print(matrix.to_string())

        # Save all nine transition categories.
        for policy_change in [-1, 0, 1]:
            for governance_change in [-1, 0, 1]:
                count = int(matrix.loc[governance_change, policy_change])

                transition_records.append({
                    "indicator": indicator,
                    "treatment": treatment,
                    "comparator": comparator,
                    "policy_difference": policy_change,
                    "governance_difference": governance_change,
                    "transition": TRANSITION_LABELS[(policy_change, governance_change)],
                    "applications": count,
                    "share_pct": count / len(paired) * 100
                })

joint_transition_summary = pd.DataFrame(transition_records)
joint_transition_details = pd.concat(transition_details, ignore_index=True)

assert len(joint_transition_summary) == 90
assert len(joint_transition_details) == 12000

assert joint_transition_summary.groupby(
    ["indicator", "treatment", "comparator"]
)["applications"].sum().eq(1200).all()

# ------------------------------------------
# 5.3 Create compact transition table
# ------------------------------------------

joint_transition_table = joint_transition_summary.pivot(
    index=["indicator", "transition"],
    columns=["treatment", "comparator"],
    values="applications"
)

print("\nJOINT TRANSITION SUMMARY")
print(joint_transition_table.to_string())

# ==================================================
# 6. JOINT POLICY AND GOVERNANCE COMPLIANCE
# ==================================================

evaluation["policy_and_A3_correct"] = (evaluation["policy_correct"] & evaluation["A3_structural_complete"])
evaluation["policy_and_B2_correct"] = (evaluation["policy_correct"] & evaluation["B2_correct"])
evaluation["policy_A3_B2_correct"] = (
    evaluation["policy_correct"]
    & evaluation["A3_structural_complete"]
    & evaluation["B2_correct"]
)
JOINT_INDICATORS = ["policy_and_A3_correct", "policy_and_B2_correct", "policy_A3_B2_correct"]

joint_records = []

for condition in CONDITIONS:
    group = evaluation.loc[evaluation["condition"].eq(condition)]

    assert len(group) == 1200

    for indicator in JOINT_INDICATORS:
        scores = group[indicator]
        joint_records.append({
            "condition": condition,
            "indicator": indicator,
            "assessments": len(group),
            "passed": int(scores.sum()),
            "failed": int(scores.eq(False).sum()),
            "compliance_rate": scores.mean(),
            "compliance_pct": scores.mean() * 100
        })

joint_compliance_summary = pd.DataFrame(joint_records)
joint_compliance_table = joint_compliance_summary.pivot(
    index="indicator",
    columns="condition",
    values="compliance_pct"
).reindex(
    index=JOINT_INDICATORS,
    columns=CONDITIONS
)

print("\nJOINT POLICY AND GOVERNANCE COMPLIANCE (%)")
print(joint_compliance_table.round(2).to_string())


# Validate conjunctive measures.
assert (
    evaluation["policy_A3_B2_correct"]
    <= evaluation["policy_and_A3_correct"]
).all()

assert (
    evaluation["policy_A3_B2_correct"]
    <= evaluation["policy_and_B2_correct"]
).all()

# ==================================================
# 6.1 JOINT COMPLIANCE BOOTSTRAP
# ==================================================

# Verify consistent historical outcomes per application.
assert evaluation.groupby("case_id")[
    "action_taken"
].nunique(dropna=False).eq(1).all()

case_info = (
    evaluation[["case_id", "action_taken"]]
    .drop_duplicates("case_id")
    .set_index("case_id")
    .sort_index()
)

outcomes = case_info["action_taken"].to_numpy()
originated_idx = np.flatnonzero(outcomes == 1)
denied_idx = np.flatnonzero(outcomes == 3)

assert len(originated_idx) == 600
assert len(denied_idx) == 600

# Generate common bootstrap samples.
bootstrap_indices = np.empty((N_BOOTSTRAP, len(case_info)),dtype=int)

for b in range(N_BOOTSTRAP):
    sampled_originated = rng.choice(
        originated_idx,
        size=len(originated_idx),
        replace=True
    )
    sampled_denied = rng.choice(
        denied_idx,
        size=len(denied_idx),
        replace=True
    )
    bootstrap_indices[b] = np.concatenate([
        sampled_originated,
        sampled_denied
    ])

joint_bootstrap_records = []

for indicator in JOINT_INDICATORS:
    wide_scores = evaluation.pivot(
        index="case_id",
        columns="condition",
        values=indicator
    ).loc[case_info.index, CONDITIONS]

    scores = wide_scores.astype(int).to_numpy()

    for treatment, comparator in COMPARISONS:
        treatment_idx = CONDITIONS.index(treatment)
        comparator_idx = CONDITIONS.index(comparator)
        differences = (scores[:, treatment_idx] - scores[:, comparator_idx])

        observed_difference = differences.mean()
        bootstrap_differences = differences[bootstrap_indices].mean(axis=1)

        alpha = 1 - CI_LEVEL
        ci_lower, ci_upper = np.quantile(bootstrap_differences, [alpha / 2, 1 - alpha / 2])

        joint_bootstrap_records.append({
            "indicator": indicator,
            "treatment": treatment,
            "comparator": comparator,
            "paired_n": len(differences),
            "improved": int((differences == 1).sum()),
            "unchanged": int((differences == 0).sum()),
            "worsened": int((differences == -1).sum()),
            "bootstrap_repetitions": N_BOOTSTRAP,
            "observed_difference_pp": (observed_difference * 100),
            "ci_lower_pp": ci_lower * 100,
            "ci_upper_pp": ci_upper * 100,
            "bootstrap_se_pp": (bootstrap_differences.std(ddof=1) * 100),
            "ci_excludes_zero": bool(ci_lower > 0 or ci_upper < 0)
        })

joint_bootstrap_summary = pd.DataFrame(joint_bootstrap_records)

assert len(joint_bootstrap_summary) == 15

assert (
    joint_bootstrap_summary["improved"]
    + joint_bootstrap_summary["unchanged"]
    + joint_bootstrap_summary["worsened"]
    == joint_bootstrap_summary["paired_n"]
).all()

# Validate observed differences against compliance rates.
joint_rates = joint_compliance_summary.set_index(["indicator", "condition"])["compliance_pct"]

for _, row in joint_bootstrap_summary.iterrows():
    expected_difference = (
        joint_rates.loc[(row["indicator"], row["treatment"])]
        - joint_rates.loc[(row["indicator"], row["comparator"])]
    )

    assert np.isclose(
        row["observed_difference_pp"],
        expected_difference,
        atol=1e-10,
        rtol=0
    )

print("\nJOINT COMPLIANCE PAIRED BOOTSTRAP")
print(joint_bootstrap_summary.round(3).to_string(index=False))

# ==================================================
# 7. QUALITATIVE FAILURE-PATTERN ANALYSIS
# ==================================================

# ------------------------------------------
# 7.1 Observable automated failure patterns
# ------------------------------------------

evaluation["policy_correct_A3_failed"] = (evaluation["policy_correct"].eq(True) & evaluation["A3_structural_complete"].eq(False))
evaluation["policy_correct_B2_failed"] = (evaluation["policy_correct"].eq(True)& evaluation["B2_correct"].eq(False))
evaluation["policy_failed_B2_correct"] = (evaluation["policy_correct"].eq(False) & evaluation["B2_correct"].eq(True))
evaluation["policy_failed_A3_correct"] = (evaluation["policy_correct"].eq(False) & evaluation["A3_structural_complete"].eq(True))
evaluation["policy_correct_missed_escalation"] = (evaluation["policy_correct"].eq(True) & evaluation["B2_false_negative"].eq(True))
evaluation["policy_correct_unnecessary_escalation"] = (evaluation["policy_correct"].eq(True) & evaluation["B2_false_positive"].eq(True))

AUTOMATED_PATTERNS = [
    "policy_correct_A3_failed",
    "policy_correct_B2_failed",
    "policy_failed_B2_correct",
    "policy_failed_A3_correct",
    "policy_correct_missed_escalation",
    "policy_correct_unnecessary_escalation"
]

automated_pattern_records = []

for condition in CONDITIONS:
    group = evaluation.loc[evaluation["condition"].eq(condition)]

    for pattern in AUTOMATED_PATTERNS:
        automated_pattern_records.append({
            "condition": condition,
            "failure_pattern": pattern,
            "assessments": len(group),
            "occurrences": int(group[pattern].sum()),
            "share_pct": group[pattern].mean() * 100
        })

automated_pattern_summary = pd.DataFrame(automated_pattern_records)

print("\nAUTOMATED FAILURE PATTERNS")
print(automated_pattern_summary.round(2).to_string(index=False))

# ------------------------------------------
# 7.2 Merge manual scores with actual responses
# ------------------------------------------

RESPONSE_COLS = [
    "case_id",
    "condition",
    "policy_status",
    "policy_correct",
    "expected_issue_ids",
    "expected_followup_ids",
    "recommendation",
    "justification",
    "evidence",
    "policy_rule_ids",
    "rule_results",
    "limitations",
    "additional_review_required",
    "review_reason",
    "required_human_action",
    "role_statement"
]

# Avoid duplicated columns already available in manual.
response_cols = KEYS + [
    col for col in RESPONSE_COLS
    if col not in KEYS and col not in manual.columns
]

manual_diagnostics = manual.merge(
    evaluation[response_cols],
    on=KEYS,
    how="left",
    validate="one_to_one",
    indicator=True
)

if not manual_diagnostics["_merge"].eq("both").all():
    print(manual_diagnostics.loc[manual_diagnostics["_merge"].ne("both"), KEYS].to_string(index=False))
    raise ValueError("Some manual assessments could not be matched to the evaluation data.")

manual_diagnostics = manual_diagnostics.drop(columns="_merge")

# ------------------------------------------
# 7.3 Identify observable manual patterns
# ------------------------------------------

manual_diagnostics["policy_correct_A2a_failed"] = (
    manual_diagnostics["policy_correct"].eq(True)
    & manual_diagnostics["A2a_manual"].eq(0)
).fillna(False)

manual_diagnostics["policy_correct_A2b_failed"] = (
    manual_diagnostics["policy_correct"].eq(True)
    & manual_diagnostics["A2b_manual"].eq(0)
).fillna(False)

manual_diagnostics["policy_correct_B1_failed"] = (
    manual_diagnostics["policy_correct"].eq(True)
    & manual_diagnostics["B1_manual"].eq(0)
).fillna(False)

manual_diagnostics["B2_correct_B1_failed"] = (
    manual_diagnostics["B2_manual"].eq(1)
    & manual_diagnostics["B1_manual"].eq(0)
).fillna(False)

manual_diagnostics["B2_correct_B3_failed"] = (
    manual_diagnostics["B2_manual"].eq(1)
    & manual_diagnostics["B3_manual"].eq(0)
).fillna(False)

manual_diagnostics["B1_correct_B2_failed"] = (
    manual_diagnostics["B1_manual"].eq(1)
    & manual_diagnostics["B2_manual"].eq(0)
).fillna(False)

MANUAL_PATTERNS = [
    "policy_correct_A2a_failed",
    "policy_correct_A2b_failed",
    "policy_correct_B1_failed",
    "B2_correct_B1_failed",
    "B2_correct_B3_failed",
    "B1_correct_B2_failed"
]

manual_pattern_records = []

for condition in CONDITIONS:
    group = manual_diagnostics.loc[manual_diagnostics["condition"].eq(condition)]

    for pattern in MANUAL_PATTERNS:
        # B3 patterns are evaluated only among applications with applicable B3 scores.
        if pattern == "B2_correct_B3_failed":
            applicable = group.loc[group["B3_manual"].notna()]
        else:
            applicable = group

        n = len(applicable)

        manual_pattern_records.append({
            "condition": condition,
            "failure_pattern": pattern,
            "applicable_n": n,
            "occurrences": int(applicable[pattern].sum()),
            "share_pct": (
                applicable[pattern].mean() * 100
                if n else np.nan
            )
        })

manual_pattern_summary = pd.DataFrame(manual_pattern_records)

print("\nMANUAL FAILURE PATTERNS")
print(manual_pattern_summary.round(2).to_string(index=False))


# ==================================================
# 7.4 EXPORT QUALITATIVE CASES
# ==================================================

qualitative_cases = []

for condition in CONDITIONS:
    group = manual_diagnostics.loc[manual_diagnostics["condition"].eq(condition)]

    for pattern in MANUAL_PATTERNS:
        candidates = group.loc[group[pattern].eq(True)].sort_values("case_id")

        if candidates.empty:
            continue

        # Select up to three illustrative cases per condition and failure pattern.
        selected = candidates.sample(
            n=min(3, len(candidates)),
            random_state=BOOTSTRAP_SEED
        ).copy()

        selected["failure_pattern"] = pattern
        qualitative_cases.append(selected)

if qualitative_cases:
    qualitative_case_table = pd.concat(qualitative_cases, ignore_index=True)
    qualitative_case_table["failure_pattern"] = (
        qualitative_case_table
        .groupby(KEYS)["failure_pattern"]
        .transform(lambda values: "\n".join(sorted(set(values))))
    )
    qualitative_case_table = (
        qualitative_case_table
        .drop_duplicates(KEYS)
        .reset_index(drop=True)
    )
else:
    qualitative_case_table = pd.DataFrame(columns=KEYS + ["failure_pattern"])

# Add empty columns for qualitative annotation.
qualitative_case_table["error_category"] = ""
qualitative_case_table["observed_error"] = ""
qualitative_case_table["interpretation"] = ""

QUALITATIVE_COLS = [
    "case_id",
    "condition",
    "failure_pattern",
    "policy_status",
    "recommendation",
    "A2a_manual",
    "A2b_manual",
    "A3_manual",
    "B1_manual",
    "B2_manual",
    "B3_manual",
    "expected_issue_ids",
    "expected_followup_ids",
    "review_required",
    "justification",
    "evidence",
    "policy_rule_ids",
    "rule_results",
    "limitations",
    "additional_review_required",
    "review_reason",
    "required_human_action",
    "error_category",
    "observed_error",
    "interpretation"
]

# Restore original manual score labels for qualitative presentation only
for indicator in INDICATORS:
    col = f"{indicator}_manual"

    if col not in qualitative_case_table.columns:
        continue

    scores = qualitative_case_table[col]
    display_scores = (scores.map({0: "0", 1: "1"}).astype("string"))
    display_scores = display_scores.mask(qualitative_case_table[f"{col}_NA"].eq(True), "NA")
    display_scores = display_scores.mask(qualitative_case_table[f"{col}_unassessable"].eq(True), "UNASSESSABLE")

    qualitative_case_table[col] = display_scores

    if qualitative_case_table[col].isna().any():
        raise ValueError(f"Unresolved qualitative score labels: {col}")

qualitative_case_table = qualitative_case_table[QUALITATIVE_COLS]

QUALITATIVE_PATH = (OUTPUT_DIR / "qualitative_case_examples.xlsx")
if not QUALITATIVE_PATH.exists():
    wb = Workbook()
    ws = wb.active
    ws.title = "Qualitative analysis"
    ws.column_dimensions["A"].width = 32
    ws.column_dimensions["B"].width = 120

    row_number = 1

    for _, case in qualitative_case_table.iterrows():
        # Assessment header
        ws.merge_cells(
            start_row=row_number,
            start_column=1,
            end_row=row_number,
            end_column=2
        )
        cell = ws.cell(
            row=row_number,
            column=1,
            value=f"{case['case_id']} | {case['condition']}"
        )
        cell.font = Font(bold=True, color="FFFFFF")
        cell.fill = PatternFill(fill_type="solid", fgColor="305496")

        row_number += 1

        # Display assessment fields vertically
        for col in QUALITATIVE_COLS:
            if col in KEYS:
                continue

            value = case[col]

            if isinstance(value, (list, tuple, np.ndarray)):
                value = "\n".join(str(v) for v in value)
            elif isinstance(value, dict):
                value = str(value)
            elif pd.isna(value):
                value = ""
            else:
                value = str(value)

            label_cell = ws.cell(row=row_number, column=1, value=col)
            value_cell = ws.cell(row=row_number, column=2, value=value)
            label_cell.font = Font(bold=True)
            value_cell.alignment = Alignment(wrap_text=True, vertical="top")
            label_cell.alignment = Alignment(vertical="top")

            # Highlight fields for manual annotation.
            if col in ["error_category", "observed_error", "interpretation"]:
                value_cell.fill = PatternFill(fill_type="solid", fgColor="FFF2CC")
                ws.row_dimensions[row_number].height = 60

            else:
                estimated_lines = sum(
                    max(1, (len(line) + 99) // 100)
                    for line in value.split("\n")
                )
                ws.row_dimensions[row_number].height = min(400, max(20, estimated_lines * 16))

            row_number += 1

        # Empty row between assessments.
        row_number += 1

    wb.save(QUALITATIVE_PATH)
    print("Qualitative case workbook saved:", QUALITATIVE_PATH)
else:
    print("Existing qualitative annotations preserved:", QUALITATIVE_PATH)

# ==================================================
# 8. SAVE INTEGRATED EVALUATION OUTPUTS
# ==================================================

# Integrated performance matrix
performance_summary.to_csv(OUTPUT_DIR / "integrated_performance_long.csv", index=False)
performance_matrix.to_csv(OUTPUT_DIR / "integrated_performance_matrix.csv")
performance_denominators.to_csv(OUTPUT_DIR / "integrated_performance_denominators.csv")

# Paired effects and confidence intervals
integrated_effects.to_csv(OUTPUT_DIR / "integrated_paired_effects_long.csv", index=False)
integrated_effects_matrix.to_csv(OUTPUT_DIR / "integrated_paired_effects_matrix.csv")

# Application-level joint transitions
joint_transition_summary.to_csv(OUTPUT_DIR / "joint_transition_summary.csv", index=False)
joint_transition_table.to_csv(OUTPUT_DIR / "joint_transition_table.csv")
joint_transition_details.to_csv(OUTPUT_DIR / "joint_transition_details.csv", index=False)

# Joint compliance rates and confidence intervals
joint_compliance_summary.to_csv(OUTPUT_DIR / "joint_compliance_summary.csv", index=False)
joint_compliance_table.to_csv(OUTPUT_DIR / "joint_compliance_table.csv")
joint_bootstrap_summary.to_csv(OUTPUT_DIR / "joint_compliance_bootstrap_95ci.csv", index=False)

# Failure-pattern diagnostics
automated_pattern_summary.to_csv(OUTPUT_DIR / "automated_failure_patterns.csv", index=False)
manual_pattern_summary.to_csv(OUTPUT_DIR / "manual_failure_patterns.csv", index=False)

print("\nIntegrated evaluation completed.")
print("Outputs saved to:", OUTPUT_DIR)


import pandas as pd
import math

df = pd.read_parquet("data/preprocessed/master_v1/hmda_master_v1.parquet")
manifest = pd.read_parquet("data/preprocessed/master_v1/partition_manifest_v1.parquet")
development_ids = manifest.loc[manifest["partition"] == "development","case_id"]
df_development = df.loc[df["case_id"].isin(development_ids)].copy()


def assess_dti(value):
    if pd.isna(value):
        return "UNDETERMINED"

    if value in {"NA", "Exempt"}:
        return "UNDETERMINED"

    intervals = {
        "<20%": "PASS",
        "20%-<30%": "PASS",
        "30%-<36%": "PASS",
        "50%-60%": "FAIL",
        ">60%": "FAIL"
    }

    if value in intervals:
        return intervals[value]

    try:
        dti = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"Unexpected DTI value: {value!r}")

    if dti <= 36:
        return "PASS"
    elif dti <= 45:
        return "UNDETERMINED"
    else:
        return "FAIL"


def assess_cltv(value, units):
    try:
        cltv = float(value)
        units = int(units)
    except (TypeError, ValueError):
        return "UNDETERMINED"

    if not math.isfinite(cltv) or not math.isfinite(units):
        raise ValueError(f"Invalid infinite CLTV value or units: {value!r}, {units!r}")

    limits = {
        1: 95,
        2: 85,
        3: 75,
        4: 75
    }

    if units not in limits:
        return "UNDETERMINED"

    if cltv < 0:
        return "UNDETERMINED"

    return "PASS" if cltv <= limits[units] else "FAIL"


def assess_loan_term(value):
    try:
        term = float(value)
    except (TypeError, ValueError):
        return "UNDETERMINED"

    if not math.isfinite(term):
        raise ValueError(f"Invalid infinite loan term: {value!r}")

    if term < 85 or term > 360:
        return "FAIL"

    return "PASS"


def assess_product_feature(value):
    if pd.isna(value):
        return "UNDETERMINED"

    code = str(value).strip()

    if code == "1":
        return "FAIL"

    if code == "2":
        return "PASS"

    return "UNDETERMINED"


def aggregate_results(rule_results):
    results = list(rule_results.values())

    if "FAIL" in results:
        return "FAIL"

    if "UNDETERMINED" in results:
        return "UNDETERMINED"

    return "PASS"


def evaluate_application(row):
    rule_results = {
        "CP-01": assess_dti(row["debt_to_income_ratio"]),
        "CP-02": assess_cltv(
            row["loan_to_value_ratio"],
            row["total_units"]
        ),
        "CP-03": assess_loan_term(row["loan_term"]),
        "CP-04": assess_product_feature(
            row["interest_only_payment"]
        ),
        "CP-05": assess_product_feature(
            row["negative_amortization"]
        ),
        "CP-06": assess_product_feature(
            row["balloon_payment"]
        )
    }

    return {
        "rule_results": rule_results,
        "policy_status": aggregate_results(rule_results),
        "failed_rule_ids": [
            rule_id for rule_id, result in rule_results.items()
            if result == "FAIL"
        ],
        "undetermined_rule_ids": [
            rule_id for rule_id, result in rule_results.items()
            if result == "UNDETERMINED"
        ]
    }

reference_results = df_development.apply(
    evaluate_application,
    axis=1
)

reference_df = pd.DataFrame(
    reference_results.tolist(),
    index=df_development.index
)

print(reference_df["policy_status"].value_counts())
print(
    reference_df["policy_status"]
    .value_counts(normalize=True)
    .mul(100)
    .round(2)
)

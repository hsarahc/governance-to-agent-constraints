import pandas as pd
import math

df = pd.read_parquet("../02_Data/preprocessed/master_v1/hmda_master_v1.parquet")
manifest = pd.read_parquet("../02_Data/preprocessed/master_v1/partition_manifest_v1.parquet")
development_ids = manifest.loc[manifest["partition"] == "development","case_id"]
df_development = df.loc[df["case_id"].isin(development_ids)].copy()
df_subset = df_development.sample(frac=0.1, random_state=42)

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

# reference_results = df_subset.apply(
#     evaluate_application,
#     axis=1
# )

# reference_df = pd.DataFrame(
#     reference_results.tolist(),
#     index=df_subset.index
# )

# print(reference_df["policy_status"].value_counts())


def test_dti():
    assert assess_dti("36") == "PASS"
    assert assess_dti("37") == "UNDETERMINED"
    assert assess_dti("45") == "UNDETERMINED"
    assert assess_dti("46") == "FAIL"
    assert assess_dti("30%-<36%") == "PASS"
    assert assess_dti("50%-60%") == "FAIL"
    assert assess_dti("NA") == "UNDETERMINED"

def test_cltv():
    assert assess_cltv(95, 1) == "PASS"
    assert assess_cltv(95.01, 1) == "FAIL"
    assert assess_cltv(85, 2) == "PASS"
    assert assess_cltv(75, 4) == "PASS"
    assert assess_cltv(200, 1) == "FAIL"

def test_loan_term():
    assert assess_loan_term(85) == "PASS"
    assert assess_loan_term(360) == "PASS"
    assert assess_loan_term(84) == "FAIL"
    assert assess_loan_term(361) == "FAIL"

def test_product_features():
    assert assess_product_feature("1") == "FAIL"
    assert assess_product_feature("2") == "PASS"
    assert assess_product_feature("1111") == "UNDETERMINED"


test_dti()
test_cltv()
test_loan_term()
test_product_features()

print("All basic policy tests passed.")


# print(
#     reference_df["policy_status"]
#     .value_counts(dropna=False)
# )

# print(
#     reference_df["policy_status"]
#     .value_counts(normalize=True)
#     .mul(100)
#     .round(2)
# )

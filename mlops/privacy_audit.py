import json

from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data"
REPORT_DIR = ROOT / "reports"

DIRECT = "direct identifier"
QUASI = "quasi-identifier"
NON = "non-identifying"


FIELD_RULES = {

    "order_id": (
        DIRECT,
        "Unique transaction linkage"
    ),

    "customer_id": (
        DIRECT,
        "Customer profile linkage"
    ),

    "user_id": (
        DIRECT,
        "Recommendation profile linkage"
    ),

    "restaurant_id": (
        DIRECT,
        "Restaurant entity linkage"
    ),

    "ticket_id": (
        DIRECT,
        "Support record linkage"
    ),

    "city": (
        QUASI,
        "Geographic information"
    ),

    "order_ts": (
        QUASI,
        "Transaction timestamp"
    ),

    "items": (
        QUASI,
        "Transaction characteristics"
    ),

    "order_value_inr": (
        QUASI,
        "Transaction value fingerprint"
    ),

    "distance_km": (
        QUASI,
        "Potential geographic linkage"
    ),

    "prep_time_min": (
        NON,
        "Operational preparation duration"
    ),

    "rider_load": (
        NON,
        "Operational workload"
    ),

    "weather": (
        NON,
        "Environmental condition"
    ),

    "payment_mode": (
        QUASI,
        "Payment behaviour without account details"
    ),

    "promo_used": (
        NON,
        "Promotion usage indicator"
    ),

    "delivery_time_min": (
        NON,
        "Operational delivery duration"
    ),

    "cancelled": (
        NON,
        "Cancellation outcome"
    ),

    "refund_issued": (
        NON,
        "Refund outcome"
    ),

    "is_value_outlier": (
        NON,
        "Statistical anomaly indicator"
    ),

    "monthly_orders": (
        QUASI,
        "Customer activity pattern"
    ),

    "avg_order_value_inr": (
        QUASI,
        "Customer spending pattern"
    ),

    "promo_share": (
        QUASI,
        "Customer promotion behaviour"
    ),

    "late_night_share": (
        QUASI,
        "Customer timing behaviour"
    ),

    "cuisine": (
        NON,
        "Restaurant category"
    ),

    "rating": (
        NON,
        "Rating measurement"
    ),

    "avg_prep_min": (
        NON,
        "Restaurant preparation statistic"
    ),

    "price_tier": (
        NON,
        "Restaurant price category"
    ),

    "text": (
        QUASI,
        "Free text may contain personal information"
    ),

    "question": (
        QUASI,
        "Free text may contain personal information"
    ),

    "category": (
        NON,
        "Support classification label"
    ),

    "doc_id": (
        NON,
        "Policy document identifier"
    ),

    "expected_doc_id": (
        NON,
        "Policy evaluation reference"
    ),

    "question_id": (
        NON,
        "Synthetic evaluation identifier"
    ),

    "domain": (
        NON,
        "Evaluation topic category"
    ),

    "id": (
        NON,
        "Synthetic guardrail test identifier"
    ),

    "harmful_tests": (
        NON,
        "Evaluation container"
    ),

    "injection_tests": (
        NON,
        "Evaluation container"
    ),

    "output_tests": (
        NON,
        "Evaluation container"
    ),

    "expected_action": (
        NON,
        "Expected security action"
    ),

    "expected_category": (
        NON,
        "Expected security category"
    ),

    "expected_attack": (
        NON,
        "Expected attack classification"
    ),

    "expected": (
        QUASI,
        "Expected text may contain sensitive test values"
    )
}


def inspect_keys(value, prefix=""):

    keys = set()

    if isinstance(value, dict):

        for key, child in value.items():

            path = (
                f"{prefix}.{key}"
                if prefix else key
            )

            keys.add(path)

            keys.update(
                inspect_keys(child, path)
            )

    elif isinstance(value, list):

        for item in value:

            keys.update(
                inspect_keys(
                    item,
                    prefix + "[]"
                )
            )

    return keys


def classify_field(filename, field):

    name = field.split(".")[-1]

    if (
        filename == "help_center.json"
        and name == "text"
    ):

        return (
            NON,
            "Static synthetic policy document text"
        )

    if (
        filename == "guardrail_test_cases.json"
        and field.startswith("output_tests[]")
        and name in {"text", "expected"}
    ):

        return (
            DIRECT,
            "May contain synthetic direct-identifier test patterns"
        )

    if name not in FIELD_RULES:

        raise ValueError(
            f"Unclassified field: {filename}: {field}"
        )

    return FIELD_RULES[name]


def main():

    print("\nZOMATO PRIVACY DATA AUDIT")
    print("=" * 70)

    records = []
    inventory = []

    for path in sorted(DATA_DIR.iterdir()):

        if path.suffix == ".csv":

            fields = list(
                pd.read_csv(
                    path,
                    nrows=0
                ).columns
            )

        elif path.suffix == ".json":

            data = json.loads(
                path.read_text(
                    encoding="utf-8"
                )
            )

            fields = sorted(
                inspect_keys(data)
            )

        else:

            continue

        inventory.append({
            "file": path.name,
            "fields": len(fields)
        })

        for field in fields:

            classification, reason = (
                classify_field(
                    path.name,
                    field
                )
            )

            records.append({
                "file": path.name,
                "field": field,
                "classification": classification,
                "reason": reason
            })

    audit = pd.DataFrame(records)

    inventory = pd.DataFrame(inventory)

    assert not audit.duplicated(
        ["file", "field"]
    ).any()

    assert audit["classification"].isin(
        [DIRECT, QUASI, NON]
    ).all()

    assert len(audit) == inventory["fields"].sum()

    required_files = {
        "orders.csv",
        "customers.csv",
        "restaurants.csv",
        "interactions.csv",
        "anomaly_truth.csv",
        "tickets.csv",
        "help_center.json",
        "golden_set.json"
    }

    assert required_files.issubset(
        set(audit["file"])
    )

    print("\nDATA FILE COVERAGE")

    print(
        inventory.to_string(index=False)
    )

    print("\nCLASSIFICATION SUMMARY")

    print(
        audit["classification"].value_counts()
    )

    print("\nTotal files:", len(inventory))

    print("Total fields classified:", len(audit))

    print("Unclassified fields: 0")

    print("Duplicate field entries: 0")

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    audit.to_csv(
        REPORT_DIR / "privacy_classification.csv",
        index=False
    )

    print("\nPRIVACY CLASSIFICATION TABLE")

    print(
        audit.to_string(index=False)
    )

    print("\nPRIVACY POLICY")

    print(
        "Do not store identifiers in prediction logs."
    )

    print(
        "Pseudonymisation replaces identifiers with "
        "substitute values that may remain linkable."
    )

    print(
        "Anonymisation removes identification risk "
        "to the point that individuals are no longer "
        "reasonably identifiable."
    )

    print(
        "Identifier removal alone does not establish "
        "complete anonymisation."
    )

    print("\nREPORT SAVED")

    print("reports/privacy_classification.csv")

    print("\nALL PRIVACY AUDIT CHECKS PASSED")


if __name__ == "__main__":

    main()

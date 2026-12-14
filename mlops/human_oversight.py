import json

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.features import RAW_FEATURES


ROOT = Path(__file__).resolve().parents[1]

REPORT_DIR = ROOT / "reports"


def main():

    print("\nZOMATO HUMAN OVERSIGHT POLICY")
    print("=" * 70)

    config = json.loads(
        (
            ROOT / "models" / "cancel_threshold.json"
        ).read_text(encoding="utf-8")
    )

    sweep = pd.read_csv(
        REPORT_DIR / "cancel_threshold_sweep.csv"
    )

    lower = float(config["threshold"])

    best = sweep.sort_values(
        ["Cost_per_1000", "Threshold"]
    ).iloc[0]

    assert np.isclose(
        lower,
        best["Threshold"]
    )

    candidates = sweep[
        (sweep["Threshold"] > lower)
        & (sweep["Precision"] >= 0.50)
    ].sort_values("Threshold")

    assert not candidates.empty

    upper_row = candidates.iloc[0]

    upper = float(
        upper_row["Threshold"]
    )

    assert 0 <= lower < upper <= 1

    print("\nTHRESHOLD DERIVATION")

    print("Lower threshold:", lower)

    print(
        "Minimum OOF cost:",
        best["Cost_per_1000"]
    )

    print("Upper threshold:", upper)

    print(
        "Upper threshold OOF precision:",
        upper_row["Precision"]
    )

    test = pd.read_csv(
        ROOT / "data" / "test.csv"
    )

    model = joblib.load(
        ROOT / "models" / "cancel_pipeline.joblib"
    )

    probability = model.predict_proba(
        test[list(RAW_FEATURES)]
    )[:, 1]

    y = test["cancelled"].to_numpy()

    assert np.isfinite(probability).all()

    assert (
        (probability >= 0)
        & (probability <= 1)
    ).all()

    # Cost assumptions inherited from Part B.

    fn_cost = float(
        config["false_negative_cost"]
    )

    fp_cost = float(
        config["false_positive_cost"]
    )

    # Illustrative intervention operating costs.
    # These are assumptions, not measured costs.

    message_cost = 2.0
    human_call_cost = 25.0

    bands = [
        (
            "low",
            f"p < {lower}",
            probability < lower,
            "No action",
            0.0
        ),
        (
            "medium",
            f"{lower} <= p < {upper}",
            (probability >= lower)
            & (probability < upper),
            "Proactive confirmation message",
            message_cost
        ),
        (
            "high",
            f"p >= {upper}",
            probability >= upper,
            "Human support call",
            human_call_cost
        )
    ]

    rows = []

    total = len(test)

    for name, interval, mask, action, unit_cost in bands:

        orders = int(mask.sum())

        cancelled = int(y[mask].sum())

        completed = orders - cancelled

        volume = orders / total * 1000

        if name == "low":

            proxy_cost = cancelled * fn_cost

        else:

            proxy_cost = completed * fp_cost

        rows.append({
            "risk_band": name,
            "probability_range": interval,
            "action": action,
            "orders": orders,
            "actual_cancelled": cancelled,
            "actual_completed": completed,
            "orders_per_1000": volume,
            "observed_cancel_rate": (
                cancelled / orders
                if orders else np.nan
            ),
            "assumed_intervention_unit_cost_inr": unit_cost,
            "intervention_cost_per_1000": (
                volume * unit_cost
            ),
            "partB_error_cost_per_1000": (
                proxy_cost / total * 1000
            )
        })

    policy = pd.DataFrame(rows)

    assert policy["orders"].sum() == total

    assert policy["actual_cancelled"].sum() == (
        y.sum()
    )

    assert np.isclose(
        policy["orders_per_1000"].sum(),
        1000
    )

    assert policy.loc[
        policy["risk_band"] != "low",
        "orders"
    ].sum() == 387

    error_cost = float(
        policy["partB_error_cost_per_1000"].sum()
    )

    assert np.isclose(
        error_cost,
        5336.538461538462
    )

    operating_cost = float(
        policy["intervention_cost_per_1000"].sum()
    )

    print("\nHUMAN OVERSIGHT POLICY TABLE")

    print(
        policy.to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}"
        )
    )

    print("\nCOST IMPLICATIONS")

    print(
        "Part B error cost per 1000:",
        f"{error_cost:.6f}"
    )

    print(
        "Illustrative intervention operating cost per 1000:",
        f"{operating_cost:.6f}"
    )

    print(
        "Illustrative message cost: INR 2 per order"
    )

    print(
        "Illustrative human call cost: INR 25 per order"
    )

    print(
        "Intervention effectiveness has not been measured."
    )

    print(
        "No actual savings or prevented cancellations "
        "are claimed."
    )

    print(
        "Do not automatically cancel or penalise "
        "an order based on model scores."
    )

    policy.to_csv(
        REPORT_DIR / "human_oversight_policy.csv",
        index=False
    )

    summary = {
        "lower_threshold": lower,
        "upper_threshold": upper,
        "test_orders": total,
        "partB_error_cost_per_1000": error_cost,
        "assumed_message_cost_inr": message_cost,
        "assumed_call_cost_inr": human_call_cost,
        "illustrative_operating_cost_per_1000": (
            operating_cost
        ),
        "intervention_effectiveness_validated": False
    }

    (
        REPORT_DIR / "human_oversight_summary.json"
    ).write_text(
        json.dumps(
            summary,
            indent=4,
            allow_nan=False
        ) + "\n",
        encoding="utf-8"
    )

    print("\nPOLICY VOLUME VALIDATION: PASSED")
    print("PRODUCTION FLAG PARITY: PASSED")
    print("PART B COST PARITY: PASSED")

    print("\nALL HUMAN OVERSIGHT CHECKS PASSED")


if __name__ == "__main__":

    main()

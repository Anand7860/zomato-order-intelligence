import json

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    confusion_matrix,
    average_precision_score,
    roc_auc_score
)

from src.features import RAW_FEATURES


ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data" / "test.csv"

MODEL_PATH = (
    ROOT / "models" / "cancel_pipeline.joblib"
)

THRESHOLD_PATH = (
    ROOT / "models" / "cancel_threshold.json"
)

REPORT_DIR = ROOT / "reports"

EXPECTED_CITIES = {
    "Mumbai",
    "Delhi",
    "Bengaluru",
    "Hyderabad",
    "Pune"
}


# ============================================================
# SAFE DIVISION
# ============================================================

def safe_divide(numerator, denominator):

    if denominator == 0:
        return np.nan

    return float(numerator / denominator)


# ============================================================
# GROUP METRICS
# ============================================================

def calculate_group_metrics(group):

    y_true = group["cancelled"].to_numpy()
    y_pred = group["predicted_flag"].to_numpy()

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    ).ravel()

    total = len(group)

    return {
        "orders": int(total),
        "actual_positives": int(tp + fn),
        "actual_negatives": int(tn + fp),
        "flagged_orders": int(tp + fp),
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
        "actual_cancel_rate": safe_divide(
            tp + fn, total
        ),
        "selection_rate": safe_divide(
            tp + fp, total
        ),
        "true_positive_rate": safe_divide(
            tp, tp + fn
        ),
        "false_positive_rate": safe_divide(
            fp, fp + tn
        ),
        "precision": safe_divide(
            tp, tp + fp
        )
    }


# ============================================================
# FAIRNESS EVALUATION
# ============================================================

def evaluate_fairness(predictions):

    results = []

    for city, group in predictions.groupby(
        "city",
        sort=True
    ):

        metrics = calculate_group_metrics(group)

        results.append({
            "city": city,
            **metrics
        })

    fairness = pd.DataFrame(results)

    assert set(fairness["city"]) == EXPECTED_CITIES

    assert fairness["orders"].sum() == len(predictions)

    assert fairness["actual_positives"].sum() == (
        predictions["cancelled"].sum()
    )

    assert fairness["flagged_orders"].sum() == (
        predictions["predicted_flag"].sum()
    )

    required_metrics = [
        "selection_rate",
        "true_positive_rate",
        "false_positive_rate",
        "precision"
    ]

    if fairness[required_metrics].isna().any().any():

        raise ValueError(
            "Undefined fairness metric in a city"
        )

    selection = fairness["selection_rate"]

    tpr = fairness["true_positive_rate"]

    fpr = fairness["false_positive_rate"]

    selection_ratio = safe_divide(
        selection.min(),
        selection.max()
    )

    summary = {
        "demographic_parity_difference": float(
            selection.max() - selection.min()
        ),
        "equal_opportunity_difference": float(
            tpr.max() - tpr.min()
        ),
        "false_positive_rate_difference": float(
            fpr.max() - fpr.min()
        ),
        "selection_ratio": selection_ratio,
        "selection_ratio_threshold": 0.80,
        "selection_ratio_flagged": bool(
            selection_ratio < 0.80
        ),
        "lowest_selection_city": str(
            fairness.loc[
                selection.idxmin(), "city"
            ]
        ),
        "highest_selection_city": str(
            fairness.loc[
                selection.idxmax(), "city"
            ]
        ),
        "minimum_city_positives": int(
            fairness["actual_positives"].min()
        ),
        "maximum_city_positives": int(
            fairness["actual_positives"].max()
        )
    }

    return fairness, summary


# ============================================================
# MAIN EXECUTION
# ============================================================

def main():

    print("\nZOMATO RESPONSIBLE AI EVALUATION")
    print("=" * 70)

    test = pd.read_csv(DATA_PATH)

    model = joblib.load(MODEL_PATH)

    threshold_config = json.loads(
        THRESHOLD_PATH.read_text(
            encoding="utf-8"
        )
    )

    threshold = float(
        threshold_config["threshold"]
    )

    assert len(test) == 2392

    assert set(test["city"].unique()) == (
        EXPECTED_CITIES
    )

    assert set(test["cancelled"].unique()) == {
        0, 1
    }

    assert list(model.classes_) == [0, 1]

    assert 0 <= threshold <= 1

    print("\nDATA AND MODEL VALIDATION: PASSED")

    print("Test orders:", len(test))

    print(
        "Production estimator:",
        type(model.steps[-1][1]).__name__
    )

    print("Production threshold:", threshold)

    probabilities = model.predict_proba(
        test[list(RAW_FEATURES)]
    )[:, 1]

    assert np.isfinite(probabilities).all()

    assert (
        (probabilities >= 0)
        & (probabilities <= 1)
    ).all()

    predictions = pd.DataFrame({
        "city": test["city"],
        "cancelled": test["cancelled"],
        "cancel_probability": probabilities,
        "predicted_flag": (
            probabilities >= threshold
        ).astype(int)
    })

    overall = calculate_group_metrics(
        predictions
    )

    overall["threshold"] = threshold

    overall["pr_auc_average_precision"] = float(
        average_precision_score(
            predictions["cancelled"],
            probabilities
        )
    )

    overall["roc_auc"] = float(
        roc_auc_score(
            predictions["cancelled"],
            probabilities
        )
    )

    print("\nOVERALL PRODUCTION MODEL METRICS")

    print(json.dumps(
        overall,
        indent=4,
        allow_nan=False
    ))

    fairness, summary = evaluate_fairness(
        predictions
    )

    summary["threshold"] = threshold
    summary["test_orders"] = len(test)

    print("\nCITY-WISE FAIRNESS METRICS")
    print("=" * 70)

    display_columns = [
        "city",
        "orders",
        "actual_positives",
        "flagged_orders",
        "selection_rate",
        "true_positive_rate",
        "false_positive_rate",
        "precision"
    ]

    print(
        fairness[display_columns].to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}"
        )
    )

    print("\nCITY-WISE CONFUSION COUNTS")

    print(
        fairness[
            ["city", "tp", "fp", "tn", "fn"]
        ].to_string(index=False)
    )

    print("\nFAIRNESS SUMMARY")

    print(json.dumps(
        summary,
        indent=4,
        allow_nan=False
    ))

    print("\nSELECTION RATIO ASSESSMENT")

    if summary["selection_ratio_flagged"]:

        print(
            "FLAGGED: Selection ratio below 0.80"
        )

    else:

        print(
            "Selection ratio meets the 0.80 "
            "screening threshold"
        )

    print("\nINTERPRETATION LIMITATIONS")

    print(
        "City groups contain relatively few "
        "actual cancellation events."
    )

    print(
        "Observed disparities do not establish "
        "causal discrimination."
    )

    print(
        "Meeting the selection ratio threshold "
        "does not prove overall fairness."
    )

    # Verify consistency with the production
    # model evaluated in Part B.

    assert overall["orders"] == 2392
    assert overall["actual_positives"] == 157

    assert overall["tp"] == 88
    assert overall["fp"] == 299
    assert overall["tn"] == 1936
    assert overall["fn"] == 69

    assert fairness["tp"].sum() == overall["tp"]
    assert fairness["fp"].sum() == overall["fp"]
    assert fairness["tn"].sum() == overall["tn"]
    assert fairness["fn"].sum() == overall["fn"]

    print("\nPRODUCTION MODEL PARITY: PASSED")
    print("Five city groups: PASSED")
    print("Group count consistency: PASSED")
    print("Fairness metric validation: PASSED")

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    fairness.to_csv(
        REPORT_DIR / "fairness_city_metrics.csv",
        index=False
    )

    (REPORT_DIR / "fairness_summary.json").write_text(
        json.dumps(
            summary,
            indent=4,
            allow_nan=False
        ) + "\n",
        encoding="utf-8"
    )

    (REPORT_DIR / "fairness_overall.json").write_text(
        json.dumps(
            overall,
            indent=4,
            allow_nan=False
        ) + "\n",
        encoding="utf-8"
    )

    print("\nREPORTS SAVED")

    print("reports/fairness_city_metrics.csv")
    print("reports/fairness_summary.json")
    print("reports/fairness_overall.json")

    print("\nALL FAIRNESS EVALUATION CHECKS PASSED")


if __name__ == "__main__":

    main()

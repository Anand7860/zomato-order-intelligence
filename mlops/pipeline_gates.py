
import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    average_precision_score,
    mean_squared_error
)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.features import (
    RAW_FEATURES,
    NUMERIC_FEATURES,
    CATEGORICAL_FEATURES
)


# ==========================================================
# RELEASE CONFIGURATION
# ==========================================================

EXPECTED_DATA_COLUMNS = 17
EXPECTED_RAW_FEATURES = 11
EXPECTED_ENGINEERED_FEATURES = 18
EXPECTED_ENCODED_FEATURES = 25

MIN_MINORITY_SHARE = 0.05
MIN_ETA_IMPROVEMENT = 0.30
MIN_PR_AUC_MULTIPLIER = 2.0


# ==========================================================
# HELPER FUNCTIONS
# ==========================================================

def check(condition, message):
    passed = bool(condition)

    print(f"[{'PASS' if passed else 'FAIL'}] {message}")

    return passed


def to_dense(values):
    if hasattr(values, "toarray"):
        values = values.toarray()

    return np.asarray(values)


def print_heading(title):
    print("\n" + "=" * 65)
    print(title)
    print("=" * 65)


# ==========================================================
# GATE 1: DATA QUALITY
# ==========================================================

def data_quality_gate(
    train,
    eta_pipeline,
    cancel_pipeline,
    min_minority_share=MIN_MINORITY_SHARE
):
    print_heading("GATE 1: DATA QUALITY")

    checks = []

    checks.append(
        check(
            train.shape[1] == EXPECTED_DATA_COLUMNS,
            f"Dataset columns: {train.shape[1]} "
            f"(expected {EXPECTED_DATA_COLUMNS})"
        )
    )

    checks.append(
        check(
            len(RAW_FEATURES) == EXPECTED_RAW_FEATURES,
            f"Raw feature count: {len(RAW_FEATURES)} "
            f"(expected {EXPECTED_RAW_FEATURES})"
        )
    )

    required = set(RAW_FEATURES) | {"cancelled"}
    missing_columns = required - set(train.columns)

    checks.append(
        check(
            not missing_columns,
            f"Missing required columns: {sorted(missing_columns)}"
        )
    )

    if missing_columns or train.empty:
        print("[FAIL] Cannot validate incomplete or empty data.")
        return False

    engineered_count = (
        len(NUMERIC_FEATURES) +
        len(CATEGORICAL_FEATURES)
    )

    checks.append(
        check(
            engineered_count == EXPECTED_ENGINEERED_FEATURES,
            f"Engineered features: {engineered_count} "
            f"(expected {EXPECTED_ENGINEERED_FEATURES})"
        )
    )

    # Validate binary target
    target = train["cancelled"]
    target_values = set(target.dropna().unique())

    valid_target = (
        target.notna().all()
        and target_values == {0, 1}
    )

    checks.append(
        check(
            valid_target,
            f"Binary target values: {sorted(target_values)}"
        )
    )

    # Validate class imbalance
    minority_share = (
        target.value_counts(normalize=True).min()
        if valid_target else 0.0
    )

    checks.append(
        check(
            minority_share >= min_minority_share,
            f"Minority-class share: {minority_share:.4%} "
            f"(minimum {min_minority_share:.2%})"
        )
    )

    # Detect constant or entirely missing raw features
    constant_features = [
        col for col in RAW_FEATURES
        if train[col].nunique(dropna=True) <= 1
    ]

    checks.append(
        check(
            not constant_features,
            f"Constant raw features: {constant_features}"
        )
    )

    X = train[RAW_FEATURES]

    # Validate both saved preprocessing pipelines
    for name, pipeline in [
        ("ETA", eta_pipeline),
        ("Cancellation", cancel_pipeline)
    ]:
        engineered = pipeline.named_steps[
            "features"
        ].transform(X)

        expected_columns = (
            list(NUMERIC_FEATURES) +
            list(CATEGORICAL_FEATURES)
        )

        checks.append(
            check(
                list(engineered.columns) == expected_columns
                and engineered.shape[1] ==
                EXPECTED_ENGINEERED_FEATURES,
                f"{name} engineered shape: "
                f"{engineered.shape}"
            )
        )

        transformed = to_dense(
            pipeline[:-1].transform(X)
        )

        checks.append(
            check(
                transformed.shape ==
                (len(train), EXPECTED_ENCODED_FEATURES),
                f"{name} encoded shape: {transformed.shape}"
            )
        )

        missing_count = int(pd.isna(transformed).sum())

        checks.append(
            check(
                missing_count == 0,
                f"{name} missing values after imputation: "
                f"{missing_count}"
            )
        )

        checks.append(
            check(
                np.isfinite(transformed).all(),
                f"{name} transformed values are finite"
            )
        )

        constant_encoded = np.flatnonzero(
            np.all(
                transformed == transformed[0],
                axis=0
            )
        ).tolist()

        checks.append(
            check(
                not constant_encoded,
                f"{name} constant encoded feature indices: "
                f"{constant_encoded}"
            )
        )

    passed = all(checks)

    print(
        f"\nDATA QUALITY GATE: "
        f"{'PASS' if passed else 'FAIL'}"
    )

    return passed


# ==========================================================
# GATE 2: MODEL PERFORMANCE
# ==========================================================

def model_gate(
    train,
    test,
    eta_predictions,
    cancel_probabilities
):
    print_heading("GATE 2: MODEL PERFORMANCE")

    checks = []

    y_eta = test["delivery_time_min"].to_numpy()
    y_cancel = test["cancelled"].to_numpy()

    valid_eta = (
        eta_predictions.shape == y_eta.shape
        and np.isfinite(eta_predictions).all()
        and np.isfinite(y_eta).all()
    )

    valid_probabilities = (
        cancel_probabilities.shape == y_cancel.shape
        and np.isfinite(cancel_probabilities).all()
        and np.all(cancel_probabilities >= 0)
        and np.all(cancel_probabilities <= 1)
    )

    valid_target = (
        set(np.unique(y_cancel)) == {0, 1}
    )

    checks.append(
        check(
            valid_eta,
            "ETA predictions and targets are finite "
            "and correctly shaped"
        )
    )

    checks.append(
        check(
            valid_probabilities,
            "Cancellation probabilities contain no NaN "
            "and are within [0, 1]"
        )
    )

    checks.append(
        check(
            valid_target,
            "Test cancellation target contains both classes"
        )
    )

    if not all(checks):
        print("\nMODEL PERFORMANCE GATE: FAIL")
        return False

    # Mean baseline uses training data only
    baseline_mean = train["delivery_time_min"].mean()

    baseline_predictions = np.full(
        len(test),
        baseline_mean
    )

    baseline_rmse = np.sqrt(
        mean_squared_error(
            y_eta,
            baseline_predictions
        )
    )

    eta_rmse = np.sqrt(
        mean_squared_error(
            y_eta,
            eta_predictions
        )
    )

    if not np.isfinite(baseline_rmse) or baseline_rmse <= 0:
        print("[FAIL] Invalid baseline RMSE")
        return False

    improvement = 1 - (eta_rmse / baseline_rmse)

    print(f"\nBaseline test RMSE: {baseline_rmse:.6f}")
    print(f"ETA test RMSE:      {eta_rmse:.6f}")

    checks.append(
        check(
            improvement >= MIN_ETA_IMPROVEMENT,
            f"ETA RMSE improvement: {improvement:.4%} "
            f"(minimum {MIN_ETA_IMPROVEMENT:.0%})"
        )
    )

    # PR-AUC measured using average precision,
    # consistent with the classification evaluation.
    positive_rate = float(y_cancel.mean())

    pr_auc = average_precision_score(
        y_cancel,
        cancel_probabilities
    )

    required_pr_auc = (
        MIN_PR_AUC_MULTIPLIER * positive_rate
    )

    print(f"\nTest positive rate: {positive_rate:.6f}")
    print(f"Cancellation PR-AUC (AP): {pr_auc:.6f}")
    print(f"Required PR-AUC: {required_pr_auc:.6f}")

    checks.append(
        check(
            pr_auc >= required_pr_auc,
            "Cancellation PR-AUC is at least twice "
            "the positive rate"
        )
    )

    passed = all(checks)

    print(
        f"\nMODEL PERFORMANCE GATE: "
        f"{'PASS' if passed else 'FAIL'}"
    )

    return passed


# ==========================================================
# GATE 3: PREDICTION OUTPUT
# ==========================================================

def output_gate(
    eta_predictions,
    cancel_labels
):
    print_heading("GATE 3: PREDICTION OUTPUT")

    checks = []

    valid_eta = (
        eta_predictions.size > 0
        and np.isfinite(eta_predictions).all()
        and np.all(eta_predictions > 0)
    )

    checks.append(
        check(
            valid_eta,
            "All ETA predictions are finite and positive"
        )
    )

    if eta_predictions.size > 0:
        print(f"Minimum ETA: {eta_predictions.min():.6f}")
        print(f"Maximum ETA: {eta_predictions.max():.6f}")

    valid_labels = (
        cancel_labels.size > 0
        and np.isin(cancel_labels, [0, 1]).all()
    )

    checks.append(
        check(
            valid_labels,
            f"Cancellation labels: "
            f"{np.unique(cancel_labels).tolist()}"
        )
    )

    print(f"Flagged orders: {int(cancel_labels.sum())}")
    print(f"Total predictions: {len(cancel_labels)}")

    passed = all(checks)

    print(
        f"\nPREDICTION OUTPUT GATE: "
        f"{'PASS' if passed else 'FAIL'}"
    )

    return passed


# ==========================================================
# MAIN RELEASE PIPELINE
# ==========================================================

def main():
    parser = argparse.ArgumentParser(
        description="Automated ML release gates"
    )

    parser.add_argument(
        "--simulate-failure",
        action="store_true",
        help="Make the items feature constant in a data copy"
    )

    parser.add_argument(
        "--min-minority-share",
        type=float,
        default=MIN_MINORITY_SHARE
    )

    args = parser.parse_args()

    if not 0 < args.min_minority_share <= 0.5:
        parser.error(
            "Minority share must be greater than 0 "
            "and at most 0.5"
        )

    print_heading("ZOMATO AUTOMATED RELEASE GATES")

    train = pd.read_csv(ROOT / "data/train.csv")
    test = pd.read_csv(ROOT / "data/test.csv")

    eta_pipeline = joblib.load(
        ROOT / "models/eta_pipeline.joblib"
    )

    cancel_pipeline = joblib.load(
        ROOT / "models/cancel_pipeline.joblib"
    )

    with open(
        ROOT / "models/cancel_threshold.json",
        encoding="utf-8"
    ) as file:
        threshold = float(json.load(file)["threshold"])

    if not np.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("Invalid cancellation threshold")

    print(f"Training records: {len(train)}")
    print(f"Testing records: {len(test)}")
    print(f"Cancellation threshold: {threshold}")

    # Deliberate failure modifies only an in-memory copy.
    quality_data = train.copy(deep=True)

    if args.simulate_failure:
        print("\nMODE: DELIBERATE FAILURE TEST")
        print("Setting items = 1 for every training row.")

        quality_data["items"] = 1

    else:
        print("\nMODE: NORMAL RELEASE VALIDATION")

    quality_passed = data_quality_gate(
        quality_data,
        eta_pipeline,
        cancel_pipeline,
        args.min_minority_share
    )

    X_test = test[RAW_FEATURES]

    eta_predictions = np.asarray(
        eta_pipeline.predict(X_test),
        dtype=float
    )

    classes = cancel_pipeline.classes_

    if set(classes) != {0, 1}:
        raise ValueError("Invalid classifier classes")

    positive_index = list(classes).index(1)

    cancel_probabilities = np.asarray(
        cancel_pipeline.predict_proba(
            X_test
        )[:, positive_index],
        dtype=float
    )

    cancel_labels = (
        cancel_probabilities >= threshold
    ).astype(int)

    model_passed = model_gate(
        train,
        test,
        eta_predictions,
        cancel_probabilities
    )

    output_passed = output_gate(
        eta_predictions,
        cancel_labels
    )

    results = {
        "Data quality gate": quality_passed,
        "Model performance gate": model_passed,
        "Prediction output gate": output_passed
    }

    print_heading("FINAL RELEASE DECISION")

    for gate, passed in results.items():
        print(f"{gate}: {'PASS' if passed else 'FAIL'}")

    release_approved = all(results.values())

    print(
        "\nRELEASE STATUS:",
        "APPROVED" if release_approved else "BLOCKED"
    )

    print(f"Exit code: {0 if release_approved else 1}")

    return 0 if release_approved else 1


if __name__ == "__main__":
    try:
        exit_code = main()

    except Exception as exc:
        print(
            f"\n[FAIL] Release validation error: "
            f"{type(exc).__name__}: {exc}"
        )

        print("RELEASE STATUS: BLOCKED")
        exit_code = 1

    sys.exit(exit_code)

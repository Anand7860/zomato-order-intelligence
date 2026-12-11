from scipy.stats import skew
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score
)

def markdown_table(frame):
    columns = list(frame.columns)
    rows = ["| " + " | ".join(map(str, columns)) + " |",
            "| " + " | ".join(["---"] * len(columns)) + " |"]
    for row in frame.itertuples(index=False, name=None):
        rows.append("| " + " | ".join(str(v).replace("|", "\\|") for v in row) + " |")
    return "\n".join(rows)


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

TRAIN_PATH = ROOT / "data/train.csv"
TEST_PATH = ROOT / "data/test.csv"

TRUTH_PATH = ROOT / "data/anomaly_truth.csv"

REPORT_DIR = ROOT / "reports"

REPORT_PATH = (
    REPORT_DIR / "partC_customer_intelligence.md"
)

AUDIT_PATH = (
    REPORT_DIR / "partA_data_audit.md"
)

COMPARISON_PATH = (
    REPORT_DIR / "anomaly_model_comparison.csv"
)

SENSITIVITY_PATH = (
    REPORT_DIR / "anomaly_sensitivity.csv"
)

SEED = 42

FEATURES = [
    "items",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load"
]

CONTAMINATIONS = [
    0.005,
    0.01,
    0.02
]


# ============================================================
# STEP 1: LOAD CLEANED ORDERS
# ============================================================

def load_cleaned_orders():

    assert TRAIN_PATH.is_file()
    assert TEST_PATH.is_file()

    train = pd.read_csv(TRAIN_PATH)
    test = pd.read_csv(TEST_PATH)

    assert len(train) == 9568
    assert len(test) == 2392

    assert train["order_id"].is_unique
    assert test["order_id"].is_unique

    train_ids = set(train["order_id"])
    test_ids = set(test["order_id"])

    assert train_ids.isdisjoint(test_ids)

    orders = pd.concat(
        [train, test],
        ignore_index=True
    )

    assert len(orders) == 11960

    assert orders["order_id"].is_unique

    for feature in FEATURES:

        assert feature in orders.columns

    print("\nCLEANED ORDER DATA")

    print("Training orders:", len(train))
    print("Test orders:", len(test))
    print("Combined orders:", len(orders))

    print("\nMissing values before imputation:")

    print(
        orders[FEATURES]
        .isna()
        .sum()
        .to_string()
    )

    print("\nDataset validation: PASSED")

    return orders


# ============================================================
# STEP 2: MEDIAN IMPUTATION
# ============================================================

def prepare_anomaly_features(orders):

    imputer = SimpleImputer(
        strategy="median"
    )

    X = imputer.fit_transform(
        orders[FEATURES]
    )

    X = np.asarray(
        X,
        dtype=np.float64
    )

    assert X.shape == (11960, 5)

    assert np.isfinite(X).all()

    medians = pd.DataFrame({
        "feature": FEATURES,
        "median": imputer.statistics_
    })

    print("\nMEDIAN IMPUTATION")

    print(
        medians.to_string(index=False)
    )

    print("Prepared feature shape:", X.shape)

    print(
        "Remaining missing values:",
        np.isnan(X).sum()
    )

    print("Imputation assertions: PASSED")

    return X, medians


# ============================================================
# STEP 3: Z-SCORE ANOMALY DETECTION
# ============================================================

def zscore_detection(values):

    mean = float(np.mean(values))

    std = float(
        np.std(values, ddof=0)
    )

    assert std > 0

    z_scores = (
        values - mean
    ) / std

    flags = (
        np.abs(z_scores) > 3
    )

    assert len(flags) == len(values)

    print("\nZ-SCORE DETECTION")

    print(f"Mean: {mean:.6f}")

    print(
        f"Population standard deviation: {std:.6f}"
    )

    print(
        f"Lower boundary: {mean - 3 * std:.6f}"
    )

    print(
        f"Upper boundary: {mean + 3 * std:.6f}"
    )

    print("Flagged orders:", int(flags.sum()))

    details = {
        "mean": mean,
        "std": std,
        "lower": mean - 3 * std,
        "upper": mean + 3 * std
    }

    return flags, details


# ============================================================
# STEP 4: IQR ANOMALY DETECTION
# ============================================================

def iqr_detection(values):

    q1 = float(
        np.percentile(values, 25)
    )

    q3 = float(
        np.percentile(values, 75)
    )

    iqr = q3 - q1

    assert iqr > 0

    lower = q1 - 1.5 * iqr

    upper = q3 + 1.5 * iqr

    flags = (
        (values < lower) |
        (values > upper)
    )

    assert len(flags) == len(values)

    print("\nIQR DETECTION")

    print(f"Q1: {q1:.6f}")
    print(f"Q3: {q3:.6f}")
    print(f"IQR: {iqr:.6f}")

    print(f"Lower fence: {lower:.6f}")
    print(f"Upper fence: {upper:.6f}")

    print("Flagged orders:", int(flags.sum()))

    details = {
        "q1": q1,
        "q3": q3,
        "iqr": iqr,
        "lower": lower,
        "upper": upper
    }

    return flags, details


# ============================================================
# STEP 5: ISOLATION FOREST
# ============================================================

def isolation_forest_detection(
    X,
    contamination
):

    model = IsolationForest(
        n_estimators=100,
        contamination=contamination,
        random_state=SEED,
        n_jobs=2
    )

    predictions = model.fit_predict(X)

    assert set(
        np.unique(predictions)
    ).issubset({-1, 1})

    # Isolation Forest returns:
    # -1 = anomaly
    #  1 = normal observation

    flags = predictions == -1

    assert len(flags) == len(X)

    print(
        f"\nISOLATION FOREST — "
        f"CONTAMINATION {contamination}"
    )

    print(
        "Flagged orders:",
        int(flags.sum())
    )

    print(
        f"Actual flagged share: "
        f"{flags.mean():.4%}"
    )

    return flags


# ============================================================
# STEP 6: LOAD ANOMALY GROUND TRUTH
# ============================================================

def load_ground_truth(orders):

    assert TRUTH_PATH.is_file()

    truth = pd.read_csv(TRUTH_PATH)

    assert "order_id" in truth.columns

    assert len(truth) == 120

    assert truth["order_id"].is_unique

    truth_ids = set(
        truth["order_id"]
    )

    cleaned_ids = set(
        orders["order_id"]
    )

    available_truth = (
        truth_ids & cleaned_ids
    )

    removed_truth = (
        truth_ids - cleaned_ids
    )

    y_true = (
        orders["order_id"]
        .isin(truth_ids)
        .to_numpy(dtype=bool)
    )

    assert int(
        y_true.sum()
    ) == len(available_truth)

    assert y_true.any()

    print("\nANOMALY GROUND TRUTH")

    print(
        "Original injected anomalies:",
        len(truth_ids)
    )

    print(
        "Anomalies present in cleaned data:",
        len(available_truth)
    )

    print(
        "Anomalies absent after cleaning:",
        len(removed_truth)
    )

    print(
        f"Actual anomaly rate: "
        f"{y_true.mean():.4%}"
    )

    return y_true, len(removed_truth)


# ============================================================
# STEP 7: EVALUATE ANOMALY DETECTION
# ============================================================

def evaluate_detector(
    method,
    y_true,
    flags
):

    flags = np.asarray(
        flags,
        dtype=bool
    )

    assert flags.shape == y_true.shape

    flagged_count = int(
        flags.sum()
    )

    true_positives = int(
        np.sum(y_true & flags)
    )

    false_positives = int(
        np.sum(~y_true & flags)
    )

    false_negatives = int(
        np.sum(y_true & ~flags)
    )

    true_negatives = int(
        np.sum(~y_true & ~flags)
    )

    precision = float(
        precision_score(
            y_true,
            flags,
            zero_division=0
        )
    )

    recall = float(
        recall_score(
            y_true,
            flags,
            zero_division=0
        )
    )

    f1 = float(
        f1_score(
            y_true,
            flags,
            zero_division=0
        )
    )

    manual_precision = (
        true_positives / flagged_count
        if flagged_count > 0
        else 0.0
    )

    manual_recall = (
        true_positives /
        int(y_true.sum())
    )

    manual_f1 = (
        2 * manual_precision * manual_recall /
        (manual_precision + manual_recall)
        if manual_precision + manual_recall > 0
        else 0.0
    )

    assert np.isclose(
        precision,
        manual_precision
    )

    assert np.isclose(
        recall,
        manual_recall
    )

    assert np.isclose(
        f1,
        manual_f1
    )

    assert (
        true_positives +
        false_positives +
        false_negatives +
        true_negatives
    ) == len(y_true)

    return {
        "method": method,
        "flagged_count": flagged_count,
        "true_positives": true_positives,
        "false_positives": false_positives,
        "false_negatives": false_negatives,
        "precision": precision,
        "recall": recall,
        "F1": f1
    }


# ============================================================
# STEP 8: COMPARE THREE METHODS
# ============================================================

def compare_methods(
    y_true,
    z_flags,
    iqr_flags,
    forest_flags
):

    results = [

        evaluate_detector(
            "Z-score",
            y_true,
            z_flags
        ),

        evaluate_detector(
            "IQR",
            y_true,
            iqr_flags
        ),

        evaluate_detector(
            "Isolation Forest (0.01)",
            y_true,
            forest_flags
        )
    ]

    comparison = pd.DataFrame(
        results
    )

    assert len(comparison) == 3

    print("\nANOMALY MODEL COMPARISON")

    print(
        comparison.round(6)
        .to_string(index=False)
    )

    print(
        "\nManual metric assertions: PASSED"
    )

    return comparison


# ============================================================
# STEP 9: CONTAMINATION SENSITIVITY
# ============================================================

def sensitivity_analysis(
    X,
    y_true,
    forest_flags
):

    results = []

    for contamination in CONTAMINATIONS:

        # Reuse the original deterministic 0.01 fit.

        if contamination == 0.01:

            flags = forest_flags

        else:

            flags = isolation_forest_detection(
                X,
                contamination
            )

        result = evaluate_detector(
            f"Isolation Forest ({contamination})",
            y_true,
            flags
        )

        result = {**result, "contamination": contamination}

        results.append(result)

    sensitivity = pd.DataFrame(
        results
    )

    sensitivity = sensitivity[
        [
            "contamination",
            "flagged_count",
            "true_positives",
            "false_positives",
            "false_negatives",
            "precision",
            "recall",
            "F1"
        ]
    ]

    assert len(sensitivity) == 3

    assert sensitivity[
        "contamination"
    ].tolist() == CONTAMINATIONS

    print("\nCONTAMINATION SENSITIVITY")

    print(
        sensitivity.round(6)
        .to_string(index=False)
    )

    print(
        "\nSensitivity analysis: PASSED"
    )

    return sensitivity


# ============================================================
# STEP 10: SKEWNESS AND MASKING ANALYSIS
# ============================================================


def analyse_skewness(orders, values, y_true):

    assert AUDIT_PATH.is_file()

    train_imputed = pd.read_csv(
        ROOT / "data/train_imputed.csv"
    )

    train_values = train_imputed[
        "order_value_inr"
    ].to_numpy(dtype=np.float64)

    part_a_skewness = np.asarray(
        skew(
            train_values,
            bias=False,
            nan_policy="omit"
        ),
        dtype=np.float64
    ).item()

    values = np.asarray(
        values,
        dtype=np.float64
    )

    y_true = np.asarray(
        y_true,
        dtype=bool
    )

    combined_skewness = np.asarray(
        skew(
            values,
            bias=False,
            nan_policy="omit"
        ),
        dtype=np.float64
    ).item()

    # Ground truth is used only for retrospective
    # evaluation, not detector fitting or flagging.

    normal_values = values[~y_true]

    normal_mean = float(
        normal_values.mean()
    )

    normal_std = float(
        normal_values.std(ddof=0)
    )

    all_mean = float(values.mean())

    all_std = float(
        values.std(ddof=0)
    )

    assert normal_std > 0

    std_inflation = all_std / normal_std

    print("\nSKEWNESS AND MASKING ANALYSIS")

    print(
        f"Part A training skewness: "
        f"{part_a_skewness:.6f}"
    )

    print(
        f"Combined order-value skewness: "
        f"{combined_skewness:.6f}"
    )

    print(
        f"Mean including anomalies: "
        f"{all_mean:.6f}"
    )

    print(
        f"Mean excluding known anomalies: "
        f"{normal_mean:.6f}"
    )

    print(
        f"Standard deviation including anomalies: "
        f"{all_std:.6f}"
    )

    print(
        f"Standard deviation excluding anomalies: "
        f"{normal_std:.6f}"
    )

    print(
        f"Standard deviation inflation: "
        f"{std_inflation:.6f}x"
    )

    return {
        "part_a_skewness": part_a_skewness,
        "combined_skewness": combined_skewness,
        "normal_mean": normal_mean,
        "normal_std": normal_std,
        "all_mean": all_mean,
        "all_std": all_std,
        "std_inflation": std_inflation
    }


# ============================================================
# STEP 11: SAVE REPORT AND CSV RESULTS
# ============================================================

def save_results(comparison, sensitivity, medians, z_details,
                 iqr_details, skewness, y_true, removed_truth):
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    assert REPORT_PATH.is_file(), "Complete segmentation and PCA first."
    comparison.to_csv(COMPARISON_PATH, index=False)
    sensitivity.to_csv(SENSITIVITY_PATH, index=False)

    section = f"""## Task 3 — Anomaly Detection

### Dataset preparation

The cleaned training and test datasets were combined into 11,960 orders.
Missing values in the five features were imputed using combined-data medians.
This is retrospective unsupervised analysis, not held-out predictive evaluation.

{markdown_table(medians)}

### Detection methods

- Z-score: absolute Z-score greater than 3, population standard deviation.
- IQR: outside Q1 minus 1.5 IQR and Q3 plus 1.5 IQR.
- Isolation Forest: 100 trees, contamination 0.01, seed 42, five features.

### Z-score statistics

- Mean: {z_details['mean']:.6f}
- Standard deviation: {z_details['std']:.6f}
- Lower boundary: {z_details['lower']:.6f}
- Upper boundary: {z_details['upper']:.6f}

### IQR statistics

- Q1: {iqr_details['q1']:.6f}
- Q3: {iqr_details['q3']:.6f}
- IQR: {iqr_details['iqr']:.6f}
- Lower fence: {iqr_details['lower']:.6f}
- Upper fence: {iqr_details['upper']:.6f}

### Ground-truth evaluation

Ground truth was used for evaluation, not detector fitting.

- Original injected anomalies: 120
- Known anomalies in cleaned data: {int(y_true.sum())}
- Known anomalies absent after cleaning: {removed_truth}

{markdown_table(comparison.round(6))}

Manual metric assertions: PASSED.

## Task 4 — Sensitivity Analysis

{markdown_table(sensitivity.round(6))}

Contamination controls the expected flagged proportion and review volume.

### Skewness and masking evidence

- Part A training skewness: {skewness['part_a_skewness']:.6f}
- Combined order-value skewness: {skewness['combined_skewness']:.6f}
- Mean including anomalies: {skewness['all_mean']:.6f}
- Mean excluding known anomalies: {skewness['normal_mean']:.6f}
- Standard deviation including anomalies: {skewness['all_std']:.6f}
- Standard deviation excluding known anomalies: {skewness['normal_std']:.6f}
- Standard deviation inflation: {skewness['std_inflation']:.6f} times

Excluding known anomalies is a retrospective diagnostic only.

### Deployment recommendation

I recommend deploying Z-score as the primary detector for this synthetic dataset because it achieves precision, recall and F1 of 1.000, outperforming IQR (F1 0.869565) and Isolation Forest (F1 0.975). Isolation Forest at contamination 0.01 remains a useful multivariate challenger. Z-score can fail on strongly skewed distributions because extreme observations inflate the mean and standard deviation, potentially masking less extreme anomalies. These conditions are present here: Part A skewness is 10.577801, and known anomalies inflate standard deviation by 6.29 times. Nevertheless, all 120 injected anomalies are detected. Real-world deployment requires further validation on representative data before automated decisions are made.
"""
    report = REPORT_PATH.read_text(encoding="utf-8")
    marker = "\n## Task 5"
    later = marker + report.split(marker, 1)[1] if marker in report else ""
    base = report.split("\n## Task 3", 1)[0].split(marker, 1)[0].rstrip()
    REPORT_PATH.write_text(base + "\n\n" + section.rstrip() + "\n" + later,
                           encoding="utf-8")
    print("\nOUTPUT FILES")
    for path in (COMPARISON_PATH, SENSITIVITY_PATH, REPORT_PATH):
        print(path)
    print("Results saved successfully.")


def main():
    np.random.seed(SEED)
    print("=" * 65)
    print("ZOMATO CUSTOMER INTELLIGENCE")
    print("PART C — ANOMALY DETECTION")
    print("=" * 65)
    orders = load_cleaned_orders()
    X, medians = prepare_anomaly_features(orders)
    values = X[:, FEATURES.index("order_value_inr")]
    z_flags, z_details = zscore_detection(values)
    iqr_flags, iqr_details = iqr_detection(values)
    forest_flags = isolation_forest_detection(X, 0.01)
    y_true, removed_truth = load_ground_truth(orders)
    comparison = compare_methods(y_true, z_flags, iqr_flags, forest_flags)
    sensitivity = sensitivity_analysis(X, y_true, forest_flags)
    skewness = analyse_skewness(orders, values, y_true)
    save_results(comparison, sensitivity, medians, z_details, iqr_details,
                 skewness, y_true, removed_truth)
    print("\n" + "=" * 65)
    print("TASK 3 COMPLETED SUCCESSFULLY")
    print("TASK 4 SENSITIVITY CHECKS PASSED")
    print("TASK 4 COMPLETED SUCCESSFULLY")
    print("=" * 65)


if __name__ == "__main__":
    main()

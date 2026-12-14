import math

from pathlib import Path

import numpy as np
import pandas as pd

from scipy.stats import ks_2samp


ROOT = Path(__file__).resolve().parents[1]

TRAIN_PATH = ROOT / "data" / "train.csv"
TEST_PATH = ROOT / "data" / "test.csv"
REPORT_DIR = ROOT / "reports"

SEED = 42
EPSILON = 1e-4
N_BINS = 10

NUMERIC_INPUTS = [
    "items",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load",
    "promo_used"
]

WEATHER_CATEGORIES = [
    "clear",
    "rain",
    "heavy_rain",
    "missing"
]


# ============================================================
# PSI CALCULATION
# ============================================================

def calculate_psi(expected, actual):

    expected = np.asarray(expected, dtype=float)
    actual = np.asarray(actual, dtype=float)

    if expected.shape != actual.shape:
        raise ValueError("Distribution shapes differ")

    if expected.sum() <= 0 or actual.sum() <= 0:
        raise ValueError("Empty distribution")

    expected = expected / expected.sum()
    actual = actual / actual.sum()

    expected = np.where(
        expected == 0,
        EPSILON,
        expected
    )

    actual = np.where(
        actual == 0,
        EPSILON,
        actual
    )

    psi = np.sum(
        (actual - expected)
        * np.log(actual / expected)
    )

    return float(psi)


# ============================================================
# NUMERIC PSI
# ============================================================

def numeric_psi(reference, current):

    reference = np.asarray(
        reference.dropna(),
        dtype=float
    )

    current = np.asarray(
        current.dropna(),
        dtype=float
    )

    if len(reference) == 0 or len(current) == 0:
        raise ValueError("Empty numeric input")

    if not np.isfinite(reference).all():
        raise ValueError("Non-finite reference input")

    if not np.isfinite(current).all():
        raise ValueError("Non-finite current input")

    quantiles = np.linspace(
        0,
        1,
        N_BINS + 1
    )

    edges = np.unique(
        np.quantile(reference, quantiles)
    )

    # A constant or binary reference can collapse
    # to one effective quantile bin.

    if len(edges) <= 2:
        return 0.0, 1

    # Include values outside the reference range.

    edges[0] = -np.inf
    edges[-1] = np.inf

    expected_counts = np.histogram(
        reference,
        bins=edges
    )[0]

    actual_counts = np.histogram(
        current,
        bins=edges
    )[0]

    assert expected_counts.sum() == len(reference)
    assert actual_counts.sum() == len(current)

    psi = calculate_psi(
        expected_counts,
        actual_counts
    )

    return psi, len(edges) - 1


# ============================================================
# WEATHER PSI
# ============================================================

def weather_distribution(series):

    values = series.fillna("missing")

    unexpected = (
        set(values.unique())
        - set(WEATHER_CATEGORIES)
    )

    if unexpected:
        raise ValueError(
            f"Unexpected weather categories: {unexpected}"
        )

    return values.value_counts().reindex(
        WEATHER_CATEGORIES,
        fill_value=0
    )


def weather_psi(reference, current):

    expected_counts = weather_distribution(
        reference
    )

    actual_counts = weather_distribution(
        current
    )

    return calculate_psi(
        expected_counts.values,
        actual_counts.values
    )


# ============================================================
# DRIFT CLASSIFICATION
# ============================================================

def classify_drift(psi):

    if not math.isfinite(psi):
        raise ValueError("Non-finite PSI")

    if psi < 0.1:
        return "no drift"

    if psi <= 0.2:
        return "monitor"

    return "significant drift"


# ============================================================
# SHIFTED TEST DATA
# ============================================================

def create_shifted_test(test):

    shifted = test.copy(deep=True)

    shifted["distance_km"] = (
        shifted["distance_km"] + 4.0
    )

    target_count = round(
        len(shifted) * 0.25
    )

    heavy_rain_mask = (
        shifted["weather"]
        .eq("heavy_rain")
        .fillna(False)
    )

    original_count = int(
        heavy_rain_mask.sum()
    )

    additional_count = (
        target_count - original_count
    )

    candidates = shifted.index[
        ~heavy_rain_mask
    ].to_numpy()

    if not 0 <= additional_count <= len(candidates):
        raise ValueError(
            "Cannot achieve target weather distribution"
        )

    rng = np.random.default_rng(SEED)

    selected = rng.choice(
        candidates,
        size=additional_count,
        replace=False
    )

    shifted.loc[
        selected,
        "weather"
    ] = "heavy_rain"

    final_count = int(
        shifted["weather"]
        .eq("heavy_rain")
        .sum()
    )

    assert final_count == target_count

    print("\nSHIFT SIMULATION")
    print("Distance increase: 4 km")
    print("Original heavy rain:", original_count)
    print("Relabelled rows:", additional_count)
    print("Shifted heavy rain:", final_count)
    print(
        "Shifted heavy rain share:",
        final_count / len(shifted)
    )

    return shifted


# ============================================================
# DRIFT REPORT
# ============================================================

def compare_distributions(reference, current):

    results = []

    for feature in NUMERIC_INPUTS:

        expected = reference[feature].dropna()
        actual = current[feature].dropna()

        ks = ks_2samp(
            expected,
            actual,
            alternative="two-sided",
            method="auto"
        )

        psi, bins = numeric_psi(
            reference[feature],
            current[feature]
        )

        results.append({
            "feature": feature,
            "feature_type": "numeric",
            "model_feature": "yes",
            "reference_count": len(expected),
            "current_count": len(actual),
            "reference_missing": int(
                reference[feature].isna().sum()
            ),
            "current_missing": int(
                current[feature].isna().sum()
            ),
            "bins": bins,
            "ks_statistic": float(ks.statistic),
            "ks_pvalue": float(ks.pvalue),
            "psi": psi,
            "drift_status": classify_drift(psi)
        })

    psi = weather_psi(
        reference["weather"],
        current["weather"]
    )

    results.append({
        "feature": "weather",
        "feature_type": "categorical",
        "model_feature": "yes",
        "reference_count": len(reference),
        "current_count": len(current),
        "reference_missing": int(
            reference["weather"].isna().sum()
        ),
        "current_missing": int(
            current["weather"].isna().sum()
        ),
        "bins": len(WEATHER_CATEGORIES),
        "ks_statistic": np.nan,
        "ks_pvalue": np.nan,
        "psi": psi,
        "drift_status": classify_drift(psi)
    })

    return pd.DataFrame(results)


# ============================================================
# MAIN EXECUTION
# ============================================================

def main():

    print("\nZOMATO DATA DRIFT DETECTION")
    print("=" * 70)

    train = pd.read_csv(TRAIN_PATH)
    test = pd.read_csv(TEST_PATH)

    original_test = test.copy(deep=True)

    print("Reference dataset:", train.shape)
    print("Test dataset:", test.shape)

    assert len(train) == 9568
    assert len(test) == 2392

    required = NUMERIC_INPUTS + ["weather"]

    assert set(required).issubset(train.columns)
    assert set(required).issubset(test.columns)

    print("\nDATA VALIDATION: PASSED")

    print("\nREFERENCE WEATHER DISTRIBUTION")
    print(weather_distribution(train["weather"]))

    print("\nORIGINAL TEST WEATHER DISTRIBUTION")
    print(weather_distribution(test["weather"]))

    assert train["weather"].isna().sum() == 193
    assert test["weather"].isna().sum() == 46

    shifted = create_shifted_test(test)

    pd.testing.assert_frame_equal(
        test,
        original_test
    )

    unchanged_columns = [
        column for column in test.columns
        if column not in [
            "distance_km",
            "weather"
        ]
    ]

    pd.testing.assert_frame_equal(
        test[unchanged_columns],
        shifted[unchanged_columns]
    )

    np.testing.assert_allclose(
        shifted["distance_km"].to_numpy(),
        test["distance_km"].to_numpy() + 4.0,
        equal_nan=True
    )

    print("\nORIGINAL DATA PRESERVATION: PASSED")

    print("\nSHIFTED WEATHER DISTRIBUTION")
    print(weather_distribution(shifted["weather"]))

    normal_report = compare_distributions(
        train,
        test
    )

    shifted_report = compare_distributions(
        train,
        shifted
    )

    display_columns = [
        "feature",
        "bins",
        "ks_statistic",
        "ks_pvalue",
        "psi",
        "drift_status"
    ]

    print("\nTABLE 1: TRAIN VS ORIGINAL TEST")
    print("=" * 70)

    print(
        normal_report[display_columns].to_string(
            index=False,
            float_format=lambda x: f"{x:.6g}"
        )
    )

    print("\nTABLE 2: TRAIN VS SHIFTED TEST")
    print("=" * 70)

    print(
        shifted_report[display_columns].to_string(
            index=False,
            float_format=lambda x: f"{x:.6g}"
        )
    )

    weather_table = pd.DataFrame({
        "category": WEATHER_CATEGORIES,
        "reference_count": weather_distribution(
            train["weather"]
        ).values,
        "normal_test_count": weather_distribution(
            test["weather"]
        ).values,
        "shifted_test_count": weather_distribution(
            shifted["weather"]
        ).values
    })

    weather_table["reference_share"] = (
        weather_table["reference_count"] / len(train)
    )

    weather_table["normal_test_share"] = (
        weather_table["normal_test_count"] / len(test)
    )

    weather_table["shifted_test_share"] = (
        weather_table["shifted_test_count"] / len(shifted)
    )

    print("\nTABLE 3: WEATHER CATEGORY DISTRIBUTIONS")

    print(
        weather_table.to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}"
        )
    )

    # Verify assignment acceptance criteria.

    assert len(normal_report) == 7
    assert len(shifted_report) == 7

    assert np.isfinite(normal_report["psi"]).all()
    assert np.isfinite(shifted_report["psi"]).all()

    assert (
        normal_report["psi"] <= 0.2
    ).all(), "Unexpected significant unshifted drift"

    distance_psi = shifted_report.loc[
        shifted_report["feature"] == "distance_km",
        "psi"
    ].iloc[0]

    assert distance_psi > 0.2, (
        "Shifted distance drift was not detected"
    )

    for report in [normal_report, shifted_report]:

        promo = report.loc[
            report["feature"] == "promo_used"
        ].iloc[0]

        assert promo["bins"] == 1
        assert promo["psi"] == 0.0

    print("\nACCEPTANCE CRITERIA")

    print("All seven inputs monitored: PASS")
    print("Unshifted PSI values <= 0.2: PASS")
    print("Shifted distance PSI > 0.2: PASS")
    print("Promo single-bin PSI: PASS")
    print("Weather missing category: PASS")
    print("Original dataset unchanged: PASS")

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    normal_report.to_csv(
        REPORT_DIR / "drift_normal.csv",
        index=False
    )

    shifted_report.to_csv(
        REPORT_DIR / "drift_shifted.csv",
        index=False
    )

    weather_table.to_csv(
        REPORT_DIR / "drift_weather_distribution.csv",
        index=False
    )

    print("\nRETRAINING RULE")

    print(
        "Investigate significant PSI drift above 0.2 "
        "and initiate retraining if it persists for "
        "three consecutive daily monitoring windows "
        "or is accompanied by degraded model performance."
    )

    print(
        "Promote a retrained model only after it passes "
        "data, model, output and fairness validation "
        "against the current production model."
    )

    print("\nREPORTS SAVED")
    print("reports/drift_normal.csv")
    print("reports/drift_shifted.csv")
    print("reports/drift_weather_distribution.csv")

    print("\nALL DRIFT DETECTION CHECKS PASSED")


if __name__ == "__main__":

    main()

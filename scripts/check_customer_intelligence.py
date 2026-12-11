
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split


ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"


def check_files():

    required = [
        "customer_kmeans_metrics.csv",
        "customer_segment_profiles.csv",
        "customer_pca_variance.csv",
        "customer_pca_centroids.csv",
        "anomaly_model_comparison.csv",
        "anomaly_sensitivity.csv",
        "recommendation_metrics.csv",
        "recommendation_test_predictions.csv",
        "restaurant_recommendations.csv",
        "partC_customer_intelligence.md"
    ]

    for filename in required:

        path = REPORTS / filename

        assert path.is_file(), f"Missing: {filename}"
        assert path.stat().st_size > 0

    print("Required files: PASSED")


def check_segmentation():

    metrics = pd.read_csv(
        REPORTS / "customer_kmeans_metrics.csv"
    )

    assert metrics["K"].tolist() == list(range(2, 8))

    wcss = metrics["WCSS"].to_numpy(dtype=float)

    assert (np.diff(wcss) < 0).all()

    dunn = metrics["Dunn_Index"].to_numpy(dtype=float)

    k_values = metrics["K"].to_numpy(dtype=int)

    best_k = int(k_values[np.argmax(dunn)])

    assert best_k == 3

    elbow = metrics["Elbow_Distance"].to_numpy(
        dtype=float
    )

    assert int(k_values[np.argmax(elbow)]) == 3

    profiles = pd.read_csv(
        REPORTS / "customer_segment_profiles.csv"
    )

    assert len(profiles) == 3

    counts = profiles[
        "customer_count"
    ].to_numpy(dtype=int)

    assert counts.sum() == 1800

    assert sorted(counts.tolist()) == [338, 620, 842]

    customers = pd.read_csv(
        ROOT / "data/customers.csv"
    )

    features = [
        "monthly_orders",
        "avg_order_value_inr",
        "promo_share",
        "late_night_share"
    ]

    for feature in features:

        segment_means = profiles[
            feature
        ].to_numpy(dtype=float)

        weighted_mean = np.average(
            segment_means,
            weights=counts
        )

        population_mean = customers[
            feature
        ].to_numpy(dtype=float).mean()

        assert np.isclose(
            weighted_mean,
            population_mean,
            atol=1e-5,
            rtol=0
        )

    print("\nSEGMENTATION VERIFICATION")

    print("Selected K:", best_k)

    print("Total customers:", counts.sum())

    print("Cluster sizes:", counts.tolist())

    print("Elbow and Dunn index: PASSED")

    print("Weighted population means: PASSED")


def check_pca():

    variance = pd.read_csv(
        REPORTS / "customer_pca_variance.csv"
    )

    ratios = variance[
        "explained_variance_ratio"
    ].to_numpy(dtype=float)

    assert len(ratios) == 4

    assert (ratios >= 0).all()

    assert np.isclose(
        ratios.sum(),
        1.0,
        atol=1e-6,
        rtol=0
    )

    components = int(
        np.searchsorted(
            np.cumsum(ratios),
            0.95
        ) + 1
    )

    assert components == 3

    centroids = pd.read_csv(
        REPORTS / "customer_pca_centroids.csv"
    )

    assert len(centroids) == 3

    assert np.isfinite(
        centroids[["PC1", "PC2"]].to_numpy(dtype=float)
    ).all()

    print("\nPCA VERIFICATION")

    print(
        f"Total explained variance: "
        f"{ratios.sum():.8f}"
    )

    print("Components for 95% variance:", components)

    print(
        f"Two-component variance: "
        f"{ratios[:2].sum():.4%}"
    )

    print("PCA checks: PASSED")


def verify_anomaly_metrics(table, truth_count):

    for row in table.to_dict("records"):

        tp = int(row["true_positives"])

        fp = int(row["false_positives"])

        fn = int(row["false_negatives"])

        assert tp + fn == truth_count

        assert tp + fp == int(row["flagged_count"])

        precision = tp / (tp + fp) if tp + fp else 0.0

        recall = tp / (tp + fn) if tp + fn else 0.0

        f1 = (
            2 * precision * recall
            / (precision + recall)
            if precision + recall
            else 0.0
        )

        for actual, expected in [
            (row["precision"], precision),
            (row["recall"], recall),
            (row["F1"], f1)
        ]:

            assert np.isclose(
                float(actual),
                expected,
                atol=1e-6,
                rtol=0
            )


def check_anomalies():

    comparison = pd.read_csv(
        REPORTS / "anomaly_model_comparison.csv"
    )

    sensitivity = pd.read_csv(
        REPORTS / "anomaly_sensitivity.csv"
    )

    truth = pd.read_csv(
        ROOT / "data/anomaly_truth.csv"
    )

    train = pd.read_csv(ROOT / "data/train.csv")

    test = pd.read_csv(ROOT / "data/test.csv")

    cleaned_ids = set(train["order_id"]) | set(
        test["order_id"]
    )

    truth_count = len(
        set(truth["order_id"]) & cleaned_ids
    )

    assert truth_count == 120

    assert len(comparison) == 3

    assert len(sensitivity) == 3

    verify_anomaly_metrics(comparison, truth_count)

    verify_anomaly_metrics(sensitivity, truth_count)

    f1 = comparison["F1"].to_numpy(dtype=float)

    best = comparison.iloc[int(np.argmax(f1))]

    assert best["method"] == "Z-score"

    assert np.isclose(float(f1.max()), 1.0)

    contamination = sensitivity[
        "contamination"
    ].to_numpy(dtype=float)

    np.testing.assert_allclose(
        contamination,
        [0.005, 0.01, 0.02]
    )

    sensitivity_f1 = sensitivity[
        "F1"
    ].to_numpy(dtype=float)

    best_contamination = contamination[
        np.argmax(sensitivity_f1)
    ]

    assert np.isclose(best_contamination, 0.01)

    print("\nANOMALY DETECTION VERIFICATION")

    print("Known anomalies:", truth_count)

    print("Best detector:", best["method"])

    print(f"Best F1: {f1.max():.6f}")

    print(
        "Best Isolation Forest contamination:",
        best_contamination
    )

    print("Anomaly metric arithmetic: PASSED")

    print("Sensitivity checks: PASSED")


def check_recommendations():

    ratings = pd.read_csv(
        ROOT / "data/interactions.csv"
    )

    metrics = pd.read_csv(
        REPORTS / "recommendation_metrics.csv"
    )

    predictions = pd.read_csv(
        REPORTS / "recommendation_test_predictions.csv"
    )

    recommendations = pd.read_csv(
        REPORTS / "restaurant_recommendations.csv"
    )

    train, test = train_test_split(
        ratings,
        test_size=0.20,
        random_state=42,
        shuffle=True
    )

    columns = [
        "user_id",
        "restaurant_id",
        "rating"
    ]

    pd.testing.assert_frame_equal(
        predictions[columns].reset_index(drop=True),
        test[columns].reset_index(drop=True),
        check_dtype=False
    )

    assert len(train) == 15755

    assert len(predictions) == 3939

    actual = predictions[
        "rating"
    ].to_numpy(dtype=float)

    baseline = predictions[
        "baseline_prediction"
    ].to_numpy(dtype=float)

    item = predictions[
        "item_prediction"
    ].to_numpy(dtype=float)

    train_mean = train[
        "rating"
    ].to_numpy(dtype=float).mean()

    np.testing.assert_allclose(
        baseline,
        train_mean,
        atol=1e-9,
        rtol=0
    )

    assert np.isfinite(item).all()

    baseline_rmse = float(
        np.sqrt(np.mean((actual - baseline) ** 2))
    )

    item_rmse = float(
        np.sqrt(np.mean((actual - item) ** 2))
    )

    assert item_rmse < baseline_rmse

    assert 0.85 <= item_rmse <= 1.05

    np.testing.assert_allclose(
        metrics["test_RMSE"].to_numpy(dtype=float),
        [baseline_rmse, item_rmse],
        atol=1e-6,
        rtol=0
    )

    expected = {
        1: [71, 58, 56, 46, 6],
        2: [42, 68, 10, 8, 59],
        3: [1, 11, 12, 13, 14]
    }

    assert len(recommendations) == 15

    for user_id, expected_ids in expected.items():

        rows = recommendations.loc[
            recommendations["user_id"] == user_id
        ].sort_values("rank")

        assert rows["rank"].tolist() == [1, 2, 3, 4, 5]

        actual_ids = rows["restaurant_id"].tolist()

        assert actual_ids == expected_ids

        known = set(
            ratings.loc[
                ratings["user_id"] == user_id,
                "restaurant_id"
            ].tolist()
        )

        assert set(actual_ids).isdisjoint(known)

        scores = rows[
            "predicted_rating"
        ].to_numpy(dtype=float)

        pairs = list(zip(actual_ids, scores.tolist()))

        assert pairs == sorted(
            pairs,
            key=lambda row: (-round(row[1], 6), row[0])
        )

        if user_id == 3:

            np.testing.assert_allclose(
                scores,
                4.0,
                atol=1e-6,
                rtol=0
            )

    possible = (
        ratings["user_id"].nunique()
        * ratings["restaurant_id"].nunique()
    )

    sparsity = 1 - len(ratings) / possible

    improvement = (
        1 - item_rmse / baseline_rmse
    ) * 100

    print("\nRECOMMENDER VERIFICATION")

    print(f"Matrix sparsity: {sparsity:.6%}")

    print(f"Baseline RMSE: {baseline_rmse:.6f}")

    print(f"Item-based RMSE: {item_rmse:.6f}")

    print(f"RMSE improvement: {improvement:.2f}%")

    print("Test split verification: PASSED")

    print("Training baseline verification: PASSED")

    print("Independent RMSE calculation: PASSED")

    print("Reference lists: PASSED")

    print("Previously rated item exclusion: PASSED")

    print("Recommendation ranking: PASSED")


def check_report():

    report = (
        REPORTS / "partC_customer_intelligence.md"
    ).read_text(encoding="utf-8").lower()

    for keyword in [
        "dunn",
        "pca",
        "isolation forest",
        "contamination",
        "skewness",
        "collaborative filtering",
        "sparsity",
        "rmse"
    ]:

        assert keyword in report, (
            f"Missing report topic: {keyword}"
        )

    assert "pending review" not in report

    print("\nMarkdown report topic checks: PASSED")


def main():

    print("=" * 65)

    print("INDEPENDENT PART C VERIFICATION")

    print("=" * 65)

    check_files()

    check_segmentation()

    check_pca()

    check_anomalies()

    check_recommendations()

    check_report()

    print("\n" + "=" * 65)

    print("ALL PART C VERIFICATION CHECKS PASSED")

    print("=" * 65)


if __name__ == "__main__":

    main()

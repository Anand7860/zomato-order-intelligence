

from pathlib import Path

import numpy as np
import pandas as pd

from scipy.spatial.distance import cdist

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# ============================================================
# CONFIGURATION
# ============================================================


ROOT = Path(__file__).resolve().parents[1]

CUSTOMER_PATH = ROOT / "data/customers.csv"

REPORT_DIR = ROOT / "reports"

REPORT_PATH = (
    REPORT_DIR / "partC_customer_intelligence.md"
)

METRICS_PATH = (
    REPORT_DIR / "customer_kmeans_metrics.csv"
)

PROFILES_PATH = (
    REPORT_DIR / "customer_segment_profiles.csv"
)

PCA_VARIANCE_PATH = (
    REPORT_DIR / "customer_pca_variance.csv"
)

PCA_CENTROIDS_PATH = (
    REPORT_DIR / "customer_pca_centroids.csv"
)

SEED = 42

SELECTED_K = 3

FEATURES = [
    "monthly_orders",
    "avg_order_value_inr",
    "promo_share",
    "late_night_share"
]

K_VALUES = range(2, 8)

# ============================================================
# STEP 1: LOAD AND VALIDATE CUSTOMER DATA
# ============================================================

def load_customer_data():

    assert CUSTOMER_PATH.is_file(), (
        f"Missing dataset: {CUSTOMER_PATH}"
    )

    customers = pd.read_csv(CUSTOMER_PATH)

    assert len(customers) == 1800

    assert customers["customer_id"].is_unique

    for feature in FEATURES:

        assert feature in customers.columns

    X = customers[FEATURES].to_numpy(
        dtype=np.float64
    )

    assert X.shape == (1800, 4)

    assert np.isfinite(X).all()

    assert (X[:, :2] >= 0).all()

    assert (
        (X[:, 2:] >= 0) &
        (X[:, 2:] <= 1)
    ).all()

    print("\nCUSTOMER DATA VALIDATION")

    print("Total customers:", len(customers))
    print("Feature shape:", X.shape)
    print("Missing values:", np.isnan(X).sum())

    print("\nOriginal feature statistics:")

    print(
        customers[FEATURES]
        .describe()
        .round(6)
        .to_string()
    )

    print("\nCustomer validation: PASSED")

    return customers, X


# ============================================================
# STEP 2: FEATURE STANDARDISATION
# ============================================================

def standardise_features(X):

    scaler = StandardScaler()

    X_scaled = scaler.fit_transform(X)

    means = np.mean(X_scaled, axis=0)

    standard_deviations = np.std(
        X_scaled,
        axis=0,
        ddof=0
    )

    np.testing.assert_allclose(
        means,
        np.zeros(len(FEATURES)),
        atol=1e-10
    )

    np.testing.assert_allclose(
        standard_deviations,
        np.ones(len(FEATURES)),
        atol=1e-10
    )

    statistics = pd.DataFrame({
        "feature": FEATURES,
        "original_mean": np.mean(X, axis=0),
        "original_std": np.std(X, axis=0),
        "scaled_mean": means,
        "scaled_std": standard_deviations
    })

    print("\nFEATURE STANDARDISATION")

    print(
        statistics.round(6).to_string(index=False)
    )

    print("\nStandardisation assertions: PASSED")

    return X_scaled, scaler


# ============================================================
# STEP 3: DUNN INDEX FROM MATHEMATICAL DEFINITION
# ============================================================

def calculate_dunn_index(
    distance_matrix: np.ndarray,
    labels: np.ndarray
) -> float:

    unique_labels = np.unique(labels)

    assert len(unique_labels) >= 2

    min_intercluster_distance = float("inf")

    max_intracluster_diameter = 0.0

    # Calculate maximum distance between points
    # belonging to the same cluster.

    for label in unique_labels:

        indices = np.flatnonzero(
            labels == label
        )

        within_distances = distance_matrix[
            np.ix_(indices, indices)
        ]

        diameter = float(
            np.max(within_distances)
        )

        max_intracluster_diameter = max(
            max_intracluster_diameter,
            diameter
        )

    # Calculate minimum distance between points
    # belonging to different clusters.

    for i, label_a in enumerate(unique_labels):

        indices_a = np.flatnonzero(
            labels == label_a
        )

        for label_b in unique_labels[i + 1:]:

            indices_b = np.flatnonzero(
                labels == label_b
            )

            between_distances = distance_matrix[
                np.ix_(indices_a, indices_b)
            ]

            minimum_distance = float(
                np.min(between_distances)
            )

            min_intercluster_distance = min(
                min_intercluster_distance,
                minimum_distance
            )

    assert max_intracluster_diameter > 0

    dunn_index = (
        min_intercluster_distance /
        max_intracluster_diameter
    )

    assert np.isfinite(dunn_index)

    assert dunn_index >= 0

    return float(dunn_index)


# ============================================================
# STEP 4: VERIFY DUNN INDEX IMPLEMENTATION
# ============================================================

def verify_dunn_index():

    sample = np.array([
        [0.0, 0.0],
        [1.0, 0.0],
        [4.0, 0.0],
        [5.0, 0.0]
    ])

    labels = np.array([0, 0, 1, 1])

    distances = cdist(
        sample,
        sample,
        metric="euclidean"
    )

    result = calculate_dunn_index(
        distances,
        labels
    )

    # Minimum intercluster distance = 3
    # Maximum intracluster diameter = 1
    # Expected Dunn index = 3 / 1 = 3

    assert np.isclose(result, 3.0)

    print("\nDUNN INDEX VERIFICATION")

    print("Expected Dunn index: 3.0")
    print("Calculated Dunn index:", result)

    print("Dunn index assertion: PASSED")


# ============================================================
# STEP 5: K-MEANS EXPERIMENTS
# ============================================================

def run_kmeans_experiments(X_scaled):

    # Compute pairwise distances once and reuse
    # them for all six K-Means experiments.

    distance_matrix = cdist(
        X_scaled,
        X_scaled,
        metric="euclidean"
    )

    assert distance_matrix.shape == (
        len(X_scaled),
        len(X_scaled)
    )

    np.testing.assert_allclose(
        np.diag(distance_matrix),
        0.0,
        atol=1e-10
    )

    results = []

    print("\nK-MEANS EXPERIMENTS")

    print(
        "K | WCSS | Dunn index | "
        "Minimum cluster size | Maximum cluster size"
    )

    for k in K_VALUES:

        model = KMeans(
            n_clusters=k,
            n_init=10,
            random_state=SEED,
            algorithm="lloyd"
        )

        labels = model.fit_predict(X_scaled)

        wcss = float(model.inertia_)

        dunn = calculate_dunn_index(
            distance_matrix,
            labels
        )

        counts = np.bincount(
            labels,
            minlength=k
        )

        assert len(np.unique(labels)) == k

        assert int(counts.sum()) == len(X_scaled)

        assert (counts > 0).all()

        # Independently verify WCSS.

        assigned_centroids = (
            model.cluster_centers_[labels]
        )

        manual_wcss = float(
            np.sum(
                (X_scaled - assigned_centroids) ** 2
            )
        )

        assert np.isclose(
            wcss,
            manual_wcss,
            rtol=1e-9,
            atol=1e-9
        )

        results.append({
            "K": k,
            "WCSS": wcss,
            "Dunn_Index": dunn,
            "Min_Cluster_Size": int(counts.min()),
            "Max_Cluster_Size": int(counts.max())
        })

        print(
            f"{k} | "
            f"{wcss:.6f} | "
            f"{dunn:.6f} | "
            f"{counts.min()} | "
            f"{counts.max()}"
        )

    metrics = pd.DataFrame(results)

    assert len(metrics) == 6

    assert metrics["K"].tolist() == list(
        K_VALUES
    )

    print("\nAll six K-Means experiments completed.")

    print("WCSS verification: PASSED")

    return metrics


# ============================================================
# STEP 6: ELBOW AND DUNN INDEX ANALYSIS
# ============================================================

def analyse_cluster_metrics(metrics):

    metrics = metrics.copy()

    k_values = metrics["K"].to_numpy(
        dtype=np.int64
    )

    wcss = metrics["WCSS"].to_numpy(
        dtype=np.float64
    )

    dunn = metrics["Dunn_Index"].to_numpy(
        dtype=np.float64
    )

    # Percentage reduction from the previous K.

    reductions = np.zeros(
        len(metrics),
        dtype=np.float64
    )

    reductions[0] = np.nan

    reductions[1:] = (
        (wcss[:-1] - wcss[1:]) /
        wcss[:-1]
    ) * 100

    metrics["WCSS_Reduction_Pct"] = reductions

    # Normalised distance from the line connecting
    # the first and last WCSS points.
    # This provides a numerical elbow candidate.

    k_normalised = (
        (k_values - k_values.min()) /
        (k_values.max() - k_values.min())
    )

    wcss_range = wcss.max() - wcss.min()

    assert wcss_range > 0

    wcss_normalised = (
        (wcss - wcss.min()) /
        wcss_range
    )

    elbow_distances = np.abs(
        k_normalised + wcss_normalised - 1
    ) / np.sqrt(2)

    metrics["Elbow_Distance"] = elbow_distances

    elbow_index = int(
        np.argmax(elbow_distances)
    )

    dunn_index = int(
        np.argmax(dunn)
    )

    elbow_k = int(k_values[elbow_index])

    best_dunn_k = int(k_values[dunn_index])

    print("\nCOMPLETE K-MEANS LEADERBOARD")

    print(
        metrics.round(6).to_string(index=False)
    )

    print("\nELBOW AND DUNN ANALYSIS")

    print("Numerical elbow candidate:", elbow_k)

    print("Highest Dunn index K:", best_dunn_k)

    print(
        "Highest Dunn index:",
        f"{dunn[dunn_index]:.6f}"
    )

    if elbow_k == best_dunn_k:

        print(
            "Both evaluation methods support "
            f"K={elbow_k}."
        )

    else:

        print(
            "The two evaluation methods suggest "
            "different candidates."
        )

        print(
            "Review both metrics before selecting K."
        )

    return metrics, elbow_k, best_dunn_k


# ============================================================
# STEP 7: MARKDOWN TABLE UTILITY
# ============================================================

def markdown_table(df):

    columns = [str(col) for col in df.columns]

    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join(
            ["---"] * len(columns)
        ) + " |"
    ]

    for row in df.itertuples(
        index=False,
        name=None
    ):

        values = []

        for value in row:

            if pd.isna(value):

                values.append("N/A")

            elif isinstance(
                value,
                (float, np.floating)
            ):

                values.append(
                    f"{float(value):.6f}"
                )

            else:

                values.append(str(value))

        lines.append(
            "| " + " | ".join(values) + " |"
        )

    return "\n".join(lines)


# ============================================================
# STEP 8: SAVE TASK 1 RESULTS
# ============================================================

def save_segmentation_results(
    metrics,
    elbow_k,
    best_dunn_k
):

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    metrics.to_csv(
        METRICS_PATH,
        index=False
    )

    section = f"""## Task 1 — Customer Segmentation

### Dataset and preprocessing

The customer dataset contains 1,800 customers and
four behavioural features: monthly orders, average
order value, promotion share and late-night share.

All four features were standardised using
StandardScaler. Assertions verified zero means
and unit population standard deviations.

### K-Means configuration

- K values: 2 to 7
- Initialisations: 10
- Random seed: 42
- Distance metric: Euclidean
- Algorithm: Lloyd

### Evaluation metrics

WCSS measures the sum of squared distances between
each observation and its assigned cluster centroid.

The Dunn index is calculated as the minimum
distance between points in different clusters
divided by the maximum distance between two points
in the same cluster.

The Dunn implementation was independently tested
on a four-point example with an expected value of 3.

WCSS was independently recomputed from the assigned
centroids for all six experiments.

### K-Means results

{markdown_table(metrics)}

### Elbow and Dunn index analysis

- Numerical elbow candidate: K = {elbow_k}
- Maximum Dunn index candidate: K = {best_dunn_k}

The numerical elbow candidate uses the perpendicular
distance from the line joining the normalised
first and last WCSS observations.

Final K selection and business justification:
pending review of the actual metrics.
"""

    heading = "# Part C — Customer Intelligence"

    # Preserve later task sections on reruns.

    if REPORT_PATH.exists():

        previous = REPORT_PATH.read_text(
            encoding="utf-8"
        )

        marker = "\n## Task 2"

        if marker in previous:

            later_sections = (
                marker +
                previous.split(marker, 1)[1]
            )

        else:

            later_sections = ""

    else:

        later_sections = ""

    REPORT_PATH.write_text(
        heading + "\n\n" +
        section.rstrip() + "\n" +
        later_sections,
        encoding="utf-8"
    )

    print("\nOUTPUT FILES")

    print(METRICS_PATH)
    print(REPORT_PATH)

    print("Segmentation results saved successfully.")


# ============================================================
# STEP 9: FINAL CLUSTER SELECTION
# ============================================================

def select_final_k(metrics, elbow_k, best_dunn_k):

    assert elbow_k == SELECTED_K

    assert best_dunn_k == SELECTED_K

    selected = metrics.loc[
        metrics["K"] == SELECTED_K
    ].iloc[0]

    print("\nFINAL CLUSTER SELECTION")

    print("Selected K:", SELECTED_K)

    print(
        f"Selected WCSS: "
        f"{float(selected['WCSS']):.6f}"
    )

    print(
        f"Selected Dunn index: "
        f"{float(selected['Dunn_Index']):.6f}"
    )

    print(
        f"WCSS reduction: "
        f"{float(selected['WCSS_Reduction_Pct']):.2f}%"
    )

    justification = (
        f"K={SELECTED_K} was selected because WCSS "
        f"decreases by "
        f"{float(selected['WCSS_Reduction_Pct']):.2f}% "
        f"relative to K=2, followed by substantially "
        f"smaller improvements at higher K. "
        f"K={SELECTED_K} also achieves the highest "
        f"Dunn index of "
        f"{float(selected['Dunn_Index']):.6f}. "
        f"Both the elbow method and Dunn index "
        f"therefore support three customer segments."
    )

    print("\nSelection justification:")
    print(justification)

    report = REPORT_PATH.read_text(
        encoding="utf-8"
    )

    pending_text = (
        "Final K selection and business justification:\n"
        "pending review of the actual metrics."
    )

    assert pending_text in report

    report = report.replace(
        pending_text,
        "### Final K selection\n\n" + justification
    )

    REPORT_PATH.write_text(
        report,
        encoding="utf-8"
    )

    print("\nTASK 1 COMPLETED SUCCESSFULLY")

    return SELECTED_K


# ============================================================
# STEP 10: FIT FINAL K-MEANS MODEL
# ============================================================

def fit_final_kmeans(X_scaled, selected_k):

    model = KMeans(
        n_clusters=selected_k,
        n_init=10,
        random_state=SEED,
        algorithm="lloyd"
    )

    labels = model.fit_predict(X_scaled)

    assert len(labels) == len(X_scaled)

    assert len(np.unique(labels)) == selected_k

    counts = np.bincount(
        labels,
        minlength=selected_k
    )

    assert int(counts.sum()) == 1800

    assert sorted(counts.tolist()) == [
        338, 620, 842
    ]

    assert np.isclose(
        model.inertia_,
        900.642647,
        atol=1e-5,
        rtol=0
    )

    print("\nFINAL K-MEANS MODEL")

    print("Selected K:", selected_k)

    print(
        "Cluster sizes:",
        counts.tolist()
    )

    print(
        f"Final WCSS: {model.inertia_:.6f}"
    )

    print("Final model assertions: PASSED")

    return model, labels


# ============================================================
# STEP 11: CUSTOMER SEGMENT PROFILES
# ============================================================

def create_segment_profiles(customers, labels):

    segmented = customers.copy()

    segmented["cluster"] = labels

    profiles = (
        segmented.groupby("cluster")
        .agg(
            customer_count=("customer_id", "size"),
            monthly_orders=("monthly_orders", "mean"),
            avg_order_value_inr=(
                "avg_order_value_inr", "mean"
            ),
            promo_share=("promo_share", "mean"),
            late_night_share=(
                "late_night_share", "mean"
            )
        )
        .reset_index()
    )

    profiles["customer_share_pct"] = (
        profiles["customer_count"] /
        len(customers)
    ) * 100

    assert len(profiles) == SELECTED_K

    assert int(
        profiles["customer_count"].sum()
    ) == len(customers)

    assert np.isclose(
        profiles["customer_share_pct"].sum(),
        100.0
    )

    # Verify weighted cluster means reproduce
    # the original customer population means.

    weights = profiles[
        "customer_count"
    ].to_numpy(dtype=float)

    for feature in FEATURES:

        cluster_means = profiles[
            feature
        ].to_numpy(dtype=float)

        weighted_mean = np.average(
            cluster_means,
            weights=weights
        )

        original_mean = float(
            customers[feature].mean()
        )

        assert np.isclose(
            weighted_mean,
            original_mean,
            atol=1e-9,
            rtol=0
        )

    print("\nORIGINAL CUSTOMER SEGMENT PROFILES")

    print(
        profiles.round(6).to_string(index=False)
    )

    print(
        "\nWeighted population mean assertions: PASSED"
    )

    return profiles


# ============================================================
# STEP 12: BUSINESS NAMES AND MARKETING ACTIONS
# ============================================================

def assign_business_profiles(profiles):

    profiles = profiles.copy()

    cluster_ids = profiles[
        "cluster"
    ].to_numpy(dtype=int)

    order_values = profiles[
        "avg_order_value_inr"
    ].to_numpy(dtype=float)

    promo_values = profiles[
        "promo_share"
    ].to_numpy(dtype=float)

    late_night_values = profiles[
        "late_night_share"
    ].to_numpy(dtype=float)

    order_frequency = profiles[
        "monthly_orders"
    ].to_numpy(dtype=float)

    premium_index = int(
        np.argmax(order_values)
    )

    promo_index = int(
        np.argmax(promo_values)
    )

    premium_cluster = int(
        cluster_ids[premium_index]
    )

    promo_cluster = int(
        cluster_ids[promo_index]
    )

    # Validate the intended business descriptions
    # against the actual cluster profiles.

    assert premium_cluster != promo_cluster

    assert premium_index == int(
        np.argmax(late_night_values)
    )

    assert promo_index == int(
        np.argmax(order_frequency)
    )

    remaining_clusters = [
        int(cluster_id)
        for cluster_id in cluster_ids
        if int(cluster_id) not in [
            premium_cluster,
            promo_cluster
        ]
    ]

    assert len(remaining_clusters) == 1

    casual_cluster = remaining_clusters[0]

    casual_index = int(
        np.flatnonzero(
            cluster_ids == casual_cluster
        )[0]
    )

    assert casual_index == int(
        np.argmin(order_frequency)
    )

    names = {
        premium_cluster:
            "Premium Late-Night Customers",

        promo_cluster:
            "Frequent Promotion Seekers",

        casual_cluster:
            "Occasional Customers"
    }

    actions = {
        premium_cluster:
            "Increase late-night availability of "
            "premium restaurants and offer curated "
            "high-value meal recommendations.",

        promo_cluster:
            "Offer targeted loyalty coupons with "
            "minimum basket values to encourage "
            "repeat purchases while protecting margins.",

        casual_cluster:
            "Run a personalised re-engagement campaign "
            "with recommendations from affordable "
            "restaurants to increase order frequency."
    }

    profiles["segment_name"] = profiles[
        "cluster"
    ].map(names)

    profiles["recommended_action"] = profiles[
        "cluster"
    ].map(actions)

    assert profiles[
        "segment_name"
    ].notna().all()

    assert profiles[
        "recommended_action"
    ].notna().all()

    assert profiles[
        "segment_name"
    ].is_unique

    profiles = profiles[
        [
            "cluster",
            "segment_name",
            "customer_count",
            "customer_share_pct",
            "monthly_orders",
            "avg_order_value_inr",
            "promo_share",
            "late_night_share",
            "recommended_action"
        ]
    ]

    print("\nBUSINESS SEGMENT PROFILES")

    for row in profiles.itertuples(index=False):

        print("\nCluster:", row.cluster)

        print("Segment:", row.segment_name)

        print("Customers:", row.customer_count)

        print(
            f"Customer share: "
            f"{row.customer_share_pct:.2f}%"
        )

        print(
            f"Monthly orders: "
            f"{row.monthly_orders:.4f}"
        )

        print(
            f"Average order value: "
            f"INR {row.avg_order_value_inr:.2f}"
        )

        print(
            f"Promotion share: "
            f"{row.promo_share:.2%}"
        )

        print(
            f"Late-night share: "
            f"{row.late_night_share:.2%}"
        )

        print(
            "Recommended action:",
            row.recommended_action
        )

    print("\nBusiness profile assertions: PASSED")

    return profiles


# ============================================================
# STEP 13: PCA DIMENSIONALITY REDUCTION
# ============================================================

def perform_pca(X_scaled, model, labels, profiles):

    pca = PCA(
        n_components=4,
        svd_solver="full",
        random_state=SEED
    )

    X_pca = pca.fit_transform(X_scaled)

    assert X_pca.shape == (1800, 4)

    assert np.isfinite(X_pca).all()

    explained_variance = np.asarray(
        pca.explained_variance_ratio_,
        dtype=np.float64
    )

    cumulative_variance = np.cumsum(
        explained_variance
    )

    assert np.isclose(
        explained_variance.sum(),
        1.0,
        atol=1e-6,
        rtol=0
    )

    components_95 = int(
        np.searchsorted(
            cumulative_variance,
            0.95
        ) + 1
    )

    assert 1 <= components_95 <= 4

    assert (
        cumulative_variance[components_95 - 1]
        >= 0.95
    )

    if components_95 > 1:

        assert (
            cumulative_variance[components_95 - 2]
            < 0.95
        )

    variance_table = pd.DataFrame({
        "component": [
            "PC1", "PC2", "PC3", "PC4"
        ],
        "explained_variance_ratio":
            explained_variance,
        "cumulative_variance_ratio":
            cumulative_variance,
        "explained_variance_pct":
            explained_variance * 100
    })

    print("\nPCA EXPLAINED VARIANCE")

    print(
        variance_table.round(6)
        .to_string(index=False)
    )

    print(
        "\nSum of explained variance ratios:",
        f"{explained_variance.sum():.10f}"
    )

    print(
        "Components required for 95% variance:",
        components_95
    )

    print(
        "Variance retained by first two components:",
        f"{cumulative_variance[1]:.2%}"
    )

    # Transform original standardised K-Means
    # centroids into the same fitted PCA space.

    transformed_centroids = pca.transform(
        model.cluster_centers_
    )

    assert transformed_centroids.shape == (
        SELECTED_K, 4
    )

    centroid_table = pd.DataFrame({
        "cluster": np.arange(SELECTED_K),
        "PC1": transformed_centroids[:, 0],
        "PC2": transformed_centroids[:, 1]
    })

    # Verify transformed centroids match the
    # mean PCA coordinates of assigned customers.

    for cluster in range(SELECTED_K):

        cluster_pca = X_pca[
            labels == cluster
        ]

        actual_centroid = np.mean(
            cluster_pca,
            axis=0
        )

        np.testing.assert_allclose(
            actual_centroid,
            transformed_centroids[cluster],
            atol=1e-8,
            rtol=0
        )

    centroid_table = centroid_table.merge(
        profiles[
            ["cluster", "segment_name"]
        ],
        on="cluster",
        how="left",
        validate="one_to_one"
    )

    centroid_table = centroid_table[
        [
            "cluster",
            "segment_name",
            "PC1",
            "PC2"
        ]
    ]

    print("\nTWO-DIMENSIONAL PCA CENTROIDS")

    print(
        centroid_table.round(6)
        .to_string(index=False)
    )

    print(
        "\nExplained variance assertion: PASSED"
    )

    print(
        "PCA centroid assertion: PASSED"
    )

    return (
        variance_table,
        centroid_table,
        components_95
    )


# ============================================================
# STEP 14: SAVE TASK 2 RESULTS
# ============================================================

def save_task2_results(
    profiles,
    variance_table,
    centroid_table,
    components_95
):

    profiles.to_csv(
        PROFILES_PATH,
        index=False
    )

    variance_table.to_csv(
        PCA_VARIANCE_PATH,
        index=False
    )

    centroid_table.to_csv(
        PCA_CENTROIDS_PATH,
        index=False
    )

    retained_variance = float(
        variance_table[
            "cumulative_variance_ratio"
        ].iloc[components_95 - 1]
    )

    two_component_variance = float(
        variance_table[
            "cumulative_variance_ratio"
        ].iloc[1]
    )

    section = f"""## Task 2 — Segment Profiles and PCA

### Customer segment profiles

Three customer segments were identified using
K-Means on four standardised behavioural features.

The following table reports customer counts,
population shares and means in their original
unscaled units.

Promotion share and late-night share are
represented as proportions between zero and one.

{markdown_table(profiles)}

### Business interpretation

Segment names and recommended actions are based
on the observed original feature means.

The premium segment has the highest average
order value and late-night share.

The promotion-seeking segment has the highest
ordering frequency and promotion share.

The occasional segment has the lowest ordering
frequency.

These marketing actions are proposed strategies,
not experimentally validated causal effects.

### Principal component analysis

PCA was fitted on the four standardised customer
features using the full SVD solver.

{markdown_table(variance_table)}

- Total explained variance ratio: 1.0
- Components required for 95% variance: {components_95}
- Variance retained by those components: {retained_variance:.2%}
- Variance retained by PC1 and PC2: {two_component_variance:.2%}

### Two-dimensional cluster centroid coordinates

The fitted K-Means centroids were transformed
using the same fitted PCA model.

{markdown_table(centroid_table)}

The transformed centroids were independently
verified against the mean PCA coordinates of
customers assigned to each cluster.

### PCA limitations

PCA captures linear variance rather than business
importance, so a low-variance customer behaviour
may still be commercially valuable.

The first two components retain
{two_component_variance:.2%} of total variance,
so the two-dimensional representation can lose
information and obscure some customer differences.

### Verification

- Customer count assertion: PASSED
- Weighted original feature means: PASSED
- Business profile assertions: PASSED
- Explained variance sum assertion: PASSED
- PCA centroid assertion: PASSED
"""

    report = REPORT_PATH.read_text(
        encoding="utf-8"
    )

    task2_marker = "\n## Task 2"

    task3_marker = "\n## Task 3"

    if task3_marker in report:

        later_sections = (
            task3_marker +
            report.split(task3_marker, 1)[1]
        )

    else:

        later_sections = ""

    # Remove previous Task 2 content on reruns.

    base_report = report.split(
        task2_marker,
        1
    )[0]

    base_report = base_report.split(
        task3_marker,
        1
    )[0].rstrip()

    REPORT_PATH.write_text(
        base_report +
        "\n\n" +
        section.rstrip() +
        "\n" +
        later_sections,
        encoding="utf-8"
    )

    print("\nTASK 2 OUTPUT FILES")

    print(PROFILES_PATH)
    print(PCA_VARIANCE_PATH)
    print(PCA_CENTROIDS_PATH)
    print(REPORT_PATH)

    print("\nTASK 2 COMPLETED SUCCESSFULLY")

# ============================================================
# MAIN EXECUTION
# ============================================================


# ============================================================
# MAIN EXECUTION
# ============================================================

def main():

    np.random.seed(SEED)

    print("=" * 65)

    print("ZOMATO CUSTOMER INTELLIGENCE")

    print("PART C — SEGMENTATION AND PCA")

    print("=" * 65)

    # Task 1: Customer segmentation

    customers, X = load_customer_data()

    X_scaled, scaler = standardise_features(X)

    verify_dunn_index()

    metrics = run_kmeans_experiments(
        X_scaled
    )

    metrics, elbow_k, best_dunn_k = (
        analyse_cluster_metrics(metrics)
    )

    save_segmentation_results(
        metrics,
        elbow_k,
        best_dunn_k
    )

    selected_k = select_final_k(
        metrics,
        elbow_k,
        best_dunn_k
    )

    # Task 2: Customer profiles and PCA

    model, labels = fit_final_kmeans(
        X_scaled,
        selected_k
    )

    profiles = create_segment_profiles(
        customers,
        labels
    )

    profiles = assign_business_profiles(
        profiles
    )

    (
        variance_table,
        centroid_table,
        components_95
    ) = perform_pca(
        X_scaled,
        model,
        labels,
        profiles
    )

    save_task2_results(
        profiles,
        variance_table,
        centroid_table,
        components_95
    )

    print("\n" + "=" * 65)

    print("PART C TASKS 1 AND 2 COMPLETED SUCCESSFULLY")

    print("Selected K:", selected_k)

    print("Total customers:", len(customers))

    print(
        "PCA components for 95% variance:",
        components_95
    )

    print("=" * 65)


if __name__ == "__main__":

    main()


from sklearn.decomposition import PCA
SELECTED_K = 3

PROFILES_PATH = (
    REPORT_DIR / "customer_segment_profiles.csv"
)

PCA_VARIANCE_PATH = (
    REPORT_DIR / "customer_pca_variance.csv"
)

PCA_CENTROIDS_PATH = (
    REPORT_DIR / "customer_pca_centroids.csv"
)

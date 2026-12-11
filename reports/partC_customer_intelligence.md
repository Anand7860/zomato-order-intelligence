# Part C — Customer Intelligence

## Task 1 — Customer Segmentation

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

| K | WCSS | Dunn_Index | Min_Cluster_Size | Max_Cluster_Size | WCSS_Reduction_Pct | Elbow_Distance |
| --- | --- | --- | --- | --- | --- | --- |
| 2 | 3587.042519 | 0.174048 | 842 | 958 | N/A | 0.000000 |
| 3 | 900.642647 | 0.334182 | 338 | 842 | 74.891777 | 0.509155 |
| 4 | 811.790502 | 0.010842 | 338 | 620 | 9.865416 | 0.389251 |
| 5 | 741.751326 | 0.013770 | 296 | 433 | 8.627740 | 0.264791 |
| 6 | 702.148664 | 0.028165 | 235 | 338 | 5.339075 | 0.132961 |
| 7 | 667.213076 | 0.028165 | 171 | 340 | 4.975526 | 0.000000 |

### Elbow and Dunn index analysis

- Numerical elbow candidate: K = 3
- Maximum Dunn index candidate: K = 3

The numerical elbow candidate uses the perpendicular
distance from the line joining the normalised
first and last WCSS observations.

### Final K selection

K=3 was selected because WCSS decreases by 74.89% relative to K=2, followed by substantially smaller improvements at higher K. K=3 also achieves the highest Dunn index of 0.334182. Both the elbow method and Dunn index therefore support three customer segments.

## Task 2 — Segment Profiles and PCA

### Customer segment profiles

Three customer segments were identified using
K-Means on four standardised behavioural features.

The following table reports customer counts,
population shares and means in their original
unscaled units.

Promotion share and late-night share are
represented as proportions between zero and one.

| cluster | segment_name | customer_count | customer_share_pct | monthly_orders | avg_order_value_inr | promo_share | late_night_share | recommended_action |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | Premium Late-Night Customers | 338 | 18.777778 | 5.075976 | 647.267929 | 0.150118 | 0.401598 | Increase late-night availability of premium restaurants and offer curated high-value meal recommendations. |
| 1 | Occasional Customers | 842 | 46.777778 | 3.063040 | 280.618480 | 0.100843 | 0.054454 | Run a personalised re-engagement campaign with recommendations from affordable restaurants to increase order frequency. |
| 2 | Frequent Promotion Seekers | 620 | 34.444444 | 9.007887 | 421.313806 | 0.450790 | 0.097419 | Offer targeted loyalty coupons with minimum basket values to encourage repeat purchases while protecting margins. |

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

| component | explained_variance_ratio | cumulative_variance_ratio | explained_variance_pct |
| --- | --- | --- | --- |
| PC1 | 0.534105 | 0.534105 | 53.410529 |
| PC2 | 0.404573 | 0.938679 | 40.457350 |
| PC3 | 0.033699 | 0.972378 | 3.369914 |
| PC4 | 0.027622 | 1.000000 | 2.762207 |

- Total explained variance ratio: 1.0
- Components required for 95% variance: 3
- Variance retained by those components: 97.24%
- Variance retained by PC1 and PC2: 93.87%

### Two-dimensional cluster centroid coordinates

The fitted K-Means centroids were transformed
using the same fitted PCA model.

| cluster | segment_name | PC1 | PC2 |
| --- | --- | --- | --- |
| 0 | Premium Late-Night Customers | 1.433960 | 2.230463 |
| 1 | Occasional Customers | -1.510578 | 0.039807 |
| 2 | Frequent Promotion Seekers | 1.269723 | -1.270023 |

The transformed centroids were independently
verified against the mean PCA coordinates of
customers assigned to each cluster.

### PCA limitations

PCA captures linear variance rather than business
importance, so a low-variance customer behaviour
may still be commercially valuable.

The first two components retain
93.87% of total variance,
so the two-dimensional representation can lose
information and obscure some customer differences.

### Verification

- Customer count assertion: PASSED
- Weighted original feature means: PASSED
- Business profile assertions: PASSED
- Explained variance sum assertion: PASSED
- PCA centroid assertion: PASSED

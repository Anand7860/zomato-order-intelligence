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

## Task 3 — Anomaly Detection

### Dataset preparation

The cleaned training and test datasets were combined into 11,960 orders.
Missing values in the five features were imputed using combined-data medians.
This is retrospective unsupervised analysis, not held-out predictive evaluation.

| feature | median |
| --- | --- |
| items | 4.0 |
| order_value_inr | 710.0 |
| distance_km | 3.55 |
| prep_time_min | 18.2 |
| rider_load | 2.0 |

### Detection methods

- Z-score: absolute Z-score greater than 3, population standard deviation.
- IQR: outside Q1 minus 1.5 IQR and Q3 plus 1.5 IQR.
- Isolation Forest: 100 trees, contamination 0.01, seed 42, five features.

### Z-score statistics

- Mean: 1019.227759
- Standard deviation: 2721.371324
- Lower boundary: -7144.886212
- Upper boundary: 9183.341730

### IQR statistics

- Q1: 405.000000
- Q3: 1064.000000
- IQR: 659.000000
- Lower fence: -583.500000
- Upper fence: 2052.500000

### Ground-truth evaluation

Ground truth was used for evaluation, not detector fitting.

- Original injected anomalies: 120
- Known anomalies in cleaned data: 120
- Known anomalies absent after cleaning: 0

| method | flagged_count | true_positives | false_positives | false_negatives | precision | recall | F1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Z-score | 120 | 120 | 0 | 0 | 1.0 | 1.0 | 1.0 |
| IQR | 156 | 120 | 36 | 0 | 0.769231 | 1.0 | 0.869565 |
| Isolation Forest (0.01) | 120 | 117 | 3 | 3 | 0.975 | 0.975 | 0.975 |

Manual metric assertions: PASSED.

## Task 4 — Sensitivity Analysis

| contamination | flagged_count | true_positives | false_positives | false_negatives | precision | recall | F1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.005 | 60 | 60 | 0 | 60 | 1.0 | 0.5 | 0.666667 |
| 0.01 | 120 | 117 | 3 | 3 | 0.975 | 0.975 | 0.975 |
| 0.02 | 240 | 120 | 120 | 0 | 0.5 | 1.0 | 0.666667 |

Contamination controls the expected flagged proportion and review volume.

### Skewness and masking evidence

- Part A training skewness: 10.577801
- Combined order-value skewness: 10.456630
- Mean including anomalies: 1019.227759
- Mean excluding known anomalies: 758.640541
- Standard deviation including anomalies: 2721.371324
- Standard deviation excluding known anomalies: 432.478557
- Standard deviation inflation: 6.292500 times

Excluding known anomalies is a retrospective diagnostic only.

### Deployment recommendation

I recommend deploying Z-score as the primary detector for this synthetic dataset because it achieves precision, recall and F1 of 1.000, outperforming IQR (F1 0.869565) and Isolation Forest (F1 0.975). Isolation Forest at contamination 0.01 remains a useful multivariate challenger. Z-score can fail on strongly skewed distributions because extreme observations inflate the mean and standard deviation, potentially masking less extreme anomalies. These conditions are present here: Part A skewness is 10.577801, and known anomalies inflate standard deviation by 6.29 times. Nevertheless, all 120 injected anomalies are detected. Real-world deployment requires further validation on representative data before automated decisions are made.

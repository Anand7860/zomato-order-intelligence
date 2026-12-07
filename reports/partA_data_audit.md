# Part A - Data Foundation and Statistical Audit

## 1. Data Cleaning Audit

| Step | Rows | Missing cells |
|---|---:|---:|
| Raw data | 12400 | 1245 |
| Remove duplicates | 12000 | 1200 |
| Standardise strings | 12000 | 1440 |
| Correct data types | 12000 | 1440 |
| Remove impossible values | 11960 | 1437 |
| Training after outlier flag | 9568 | 1148 |
| Testing after outlier flag | 2392 | 289 |
| Training after imputation | 9568 | 0 |
| Testing after imputation | 2392 | 0 |

## 2. Train-Test Split

- Split: 80% training, 20% testing.
- Random seed: 42.
- Stratification: cancelled.
- Training records: 9568.
- Testing records: 2392.
- Training cancellation rate: 0.065426.
- Testing cancellation rate: 0.065635.

## 3. Outlier Detection

- Q1: 404.0000
- Q3: 1066.0000
- IQR: 662.0000
- Lower fence: -589.0000
- Upper fence: 2059.0000
- Training outliers: 124
- Testing outliers: 30
- No outliers were removed or capped.
- Fences learned from training data only.

## 4. Missing Value Imputation

| Column | Method | Training value |
|---|---|---:|
| distance_km | Median | 3.56 |
| prep_time_min | Median | 18.2 |
| rider_load | Median | 2.0 |
| weather | Mode | clear |

All imputation values were learned from training data only.

- Training missing values after imputation: 0
- Testing missing values after imputation: 0

All cleaning and validation assertions passed.

## 5. Pandas Merging and Aggregation

Both left joins passed; no unmatched rows. Merged records: 9568.

### City and weather performance

| city | weather | mean_delivery_time | order_count | cancellation_rate |
| --- | --- | --- | --- | --- |
| Bengaluru | clear | 51.683033 | 1332 | 0.059309 |
| Bengaluru | heavy_rain | 65.616429 | 140 | 0.164286 |
| Bengaluru | rain | 57.987857 | 420 | 0.052381 |
| Delhi | clear | 51.387730 | 1304 | 0.052147 |
| Delhi | heavy_rain | 64.714094 | 149 | 0.134228 |
| Delhi | rain | 57.213203 | 409 | 0.046455 |
| Hyderabad | clear | 51.418014 | 1249 | 0.056845 |
| Hyderabad | heavy_rain | 65.838655 | 119 | 0.117647 |
| Hyderabad | rain | 56.650411 | 365 | 0.063014 |
| Mumbai | clear | 51.495473 | 1502 | 0.073236 |
| Mumbai | heavy_rain | 64.611290 | 186 | 0.134409 |
| Mumbai | rain | 58.149884 | 431 | 0.074246 |
| Pune | clear | 51.621429 | 1372 | 0.051020 |
| Pune | heavy_rain | 67.693827 | 162 | 0.160494 |
| Pune | rain | 57.215187 | 428 | 0.056075 |

### Percentage above 60 minutes

| city | above_60_pct |
| --- | --- |
| Bengaluru | 30.285412 |
| Delhi | 30.719656 |
| Hyderabad | 29.197923 |
| Mumbai | 30.108542 |
| Pune | 30.020387 |


## 6. NumPy Vectorised Analysis

| city | above_60_pct |
| --- | --- |
| Bengaluru | 30.285412 |
| Mumbai | 30.108542 |
| Delhi | 30.719656 |
| Hyderabad | 29.197923 |
| Pune | 30.020387 |

| city | clear | rain | heavy_rain |
| --- | --- | --- | --- |
| Bengaluru | 51.683033 | 57.987857 | 65.616429 |
| Mumbai | 51.495473 | 58.149884 | 64.611290 |
| Delhi | 51.387730 | 57.213203 | 64.714094 |
| Hyderabad | 51.418014 | 56.650411 | 65.838655 |
| Pune | 51.621429 | 57.215187 | 67.693827 |

Maximum percentage difference: 0.000000000000e+00.

Maximum matrix difference: 1.065814103640e-13.

Both passed tolerance 1e-6; no row loops used.

## 7. Exploratory Data Analysis

### Skewness before and after log1p

| Feature | Original skewness | Log transformed skewness |
| --- | --- | --- |
| delivery_time_min | 0.717260 | -0.073006 |
| order_value_inr | 10.577801 | 0.674052 |

### Top three Pearson correlations

| Feature | Pearson correlation |
| --- | --- |
| distance_km | 0.782005 |
| prep_time_min | 0.370282 |
| rider_load | 0.191450 |

Ranked by absolute correlation; identifiers and outcome variables excluded. Correlation is not causation. Log transformation is for analysis only.

## 8. Data Quality Assessment

Counts use deduplicated raw orders, once per row per dimension.

| Dimension | Defect | Affected rows | Resolution |
| --- | --- | --- | --- |
| Accuracy | Zero items or negative distance | 40 | Cleaning step 4 |
| Completeness | Missing cells or weather NA | 1382 | Step 2 and train-only imputation |
| Consistency | City variants, alternate dates or formatted values | 4408 | Cleaning steps 2 and 3 |
| Timeliness | Timestamp outside window or future | 0 | Timestamp validation; investigate failures |


## 9. Hypothesis Testing

All tests use imputed training data; alpha = 0.05.

### Test 1A: Shapiro-Wilk

H0: Delivery times are normally distributed. H1: They are not normally distributed.

| Weather | Sample size | Shapiro W | p-value | Decision |
| --- | --- | --- | --- | --- |
| clear | 500 | 0.965823 | 2.174667e-09 | Reject H0 |
| rain | 500 | 0.982344 | 9.231738e-06 | Reject H0 |

### Test 1B: Weather and delivery time

- Test: Mann-Whitney U test
- H0: Equal distributions
- H1: Different distributions
- Statistic: 5216525.000000
- p-value: 3.269917e-65
- Alpha: 0.05
- Selection: At least one Shapiro-Wilk test rejected normality.
- Clear mean: 51.5229
- Rain mean: 57.4687
- Reject H0: Consider weather in ETA planning.

### Test 2: City and delivery time

- Test: Kruskal-Wallis
- H0: All city distributions equal
- H1: At least one city distribution differs
- Statistic: 2.993592
- p-value: 5.588984e-01
- Alpha: 0.05
- Selection: Prior normality checks argue against the parametric approach.
- Fail to reject H0: Insufficient evidence of city differences.

### Test 3: Chi-square independence

- H0: Payment mode and cancellation are independent.
- H1: They are associated.
- Statistic: 182.224912
- p-value: 2.917233e-39
- Degrees of freedom: 3
- Alpha: 0.05

#### Observed frequencies

| payment_mode | 0 | 1 |
| --- | --- | --- |
| card | 1841 | 96 |
| cod | 1574 | 247 |
| upi | 4653 | 245 |
| wallet | 874 | 38 |

#### Expected frequencies

| payment_mode | 0 | 1 |
| --- | --- | --- |
| card | 1810.269022 | 126.730978 |
| cod | 1701.858487 | 119.141513 |
| upi | 4577.541388 | 320.458612 |
| wallet | 852.331104 | 59.668896 |

Minimum expected frequency: 59.6689.

Reject H0: Investigate payment-specific cancellation patterns.

Association does not establish causation.

### Test 4: 95% confidence interval

| Sample size | Mean | SD | SE | Lower 95% | Upper 95% |
| --- | --- | --- | --- | --- | --- |
| 9568 | 53.916607 | 14.557477 | 0.148825 | 53.624911 | 54.208304 |

Formula: sample mean +/- 1.96 * SE. In repeated sampling, approximately 95% of intervals constructed this way would contain the true population mean. No hypothesis or p-value is required for this interval.

### Type I and Type II errors

- Type I: Concluding clear and rainy delivery times differ when H0 is true.
- Type II: Failing to detect a real difference.

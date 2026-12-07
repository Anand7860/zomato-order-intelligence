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

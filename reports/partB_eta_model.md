# Part B — Stage 1: Delivery-Time (ETA) Regression

## 1. Problem Framing

The business objective is to provide customers with reliable estimated delivery times.

- Target variable: `delivery_time_min`
- Problem type: Supervised machine learning — regression
- Primary evaluation metric: RMSE in minutes
- Secondary metrics: MAE and R-squared
- Baseline: Mean delivery time calculated from training data
- Success criterion: At least 30% reduction in test RMSE

### Final Results

| Metric | Value |
|---|---:|
| Training records | 9,568 |
| Test records | 2,392 |
| Training mean delivery time | 53.92 minutes |
| Baseline test RMSE | 14.749624 |
| Final test RMSE | 4.919966 |
| Final test MAE | 3.534684 |
| Final test R² | 0.888725 |
| RMSE reduction | 66.643445% |

**Success criterion: PASSED.**

## 2. Feature Engineering and Leakage Prevention

Feature engineering is implemented in `src/features.py`.

The pipeline joins restaurant information, extracts temporal features, frequency-encodes restaurants and creates interaction and binned features.

### Engineered Features

| Feature | Description |
|---|---|
| hour | Hour extracted from order timestamp |
| is_peak_hour | Indicates orders between 19:00 and 21:59 |
| hour_sin | Cyclical hour sine transformation |
| hour_cos | Cyclical hour cosine transformation |
| restaurant_frequency | Restaurant order count from training data |
| distance_rain_interaction | Interaction between distance and rainy weather |
| distance_band | Short, medium or long distance |
| avg_prep_min | Restaurant average preparation time |
| price_tier | Restaurant price category |

Restaurant frequencies are computed once using training data and stored inside the pipeline's FunctionTransformer. Unseen restaurants receive a frequency of zero. Computing these counts on the full training set is acceptable because they do not use target information.

### Preprocessing

- Numerical missing values: Median imputation.
- Categorical missing values: Most-frequent imputation.
- Numerical scaling: StandardScaler.
- Categorical encoding: OneHotEncoder with unknown categories ignored.
- Linear-family models use `drop="first"` to prevent exact dummy-variable multicollinearity.
- Preprocessing is fitted within the training pipeline.

### Preprocessing Verification

| Check | Result |
|---|---:|
| Engineered features | 18 |
| Linear-family transformed features | 25 |
| Remaining missing values | 0 |
| Design matrix rank including intercept | 26 |
| Expected rank | 26 |

Full column rank assertion: PASSED.

### Leakage Register

| Variable | Decision | Reason |
|---|---|---|
| delivery_time_min | Excluded | Prediction target |
| cancelled | Excluded | Post-order outcome |
| refund_issued | Excluded | Post-order outcome |
| order_id | Excluded | Identifier without meaningful predictive interpretation |
| customer_id | Excluded | Raw customer identifier |
| restaurant_id | Transformed | Training-only frequency encoding |
| order_ts | Transformed | Temporal feature extraction |
| is_value_outlier | Excluded | Audit-only feature |
| prep_time_min | Conditionally included | Must represent a preparation estimate available at prediction time |
| rider_load | Conditionally included | Must be available at prediction time |

If preparation time represents an actual future outcome rather than an available estimate, it must be excluded and the model retrained.

## 3. Linear Regression and KNN

### Linear Regression Results

- CV RMSE: 4.792436
- CV standard deviation: 0.146702
- Validation RMSE: 4.785611

### Top Three Coefficients

| Feature | Coefficient |
|---|---:|
| Heavy rain | +14.074153 |
| Standardised distance | +10.989430 |
| Rain | +6.008768 |

Holding other transformed features constant, heavy rain and rain have positive coefficients relative to clear weather. The distance coefficient represents a one-standard-deviation increase, not a one-kilometre increase. The distance-rain interaction contributes separately.

Reference categories:

- City: Bengaluru
- Weather: Clear
- Payment mode: Card
- Distance band: Long

### KNN Hyperparameter Search

| K | CV RMSE | CV Std |
|---:|---:|---:|
| 3 | 7.301458 | 0.215918 |
| 5 | 6.912472 | 0.231695 |
| 7 | 6.824671 | 0.239851 |
| 9 | 6.766833 | 0.231993 |
| 11 | 6.727337 | 0.248494 |
| 13 | 6.708624 | 0.243985 |
| 15 | 6.712464 | 0.231871 |
| 17 | 6.726148 | 0.225651 |
| 19 | 6.743659 | 0.232271 |
| 21 | 6.757927 | 0.230956 |
| 23 | 6.774579 | 0.229056 |
| 25 | 6.799234 | 0.229056 |
| 27 | 6.810936 | 0.229279 |
| 29 | 6.823168 | 0.225661 |
| 31 | 6.840076 | 0.230003 |

The optimal K is 13, with CV RMSE of 6.708624. KNN performs worse than the linear-family models.

## 4. Regularisation

Eight logarithmically spaced alpha values between 0.0001 and 100 were evaluated.

| Model | Best Alpha | CV RMSE |
|---|---:|---:|
| Ridge | 1.930697729 | 4.792424 |
| Lasso | 0.005179475 | 4.791172 |
| ElasticNet | 0.000719686 | 4.792202 |

The optimal ElasticNet l1_ratio is 0.8.

Ridge uses an L2 penalty, Lasso uses an L1 penalty, and ElasticNet combines both penalties.

### Lasso Feature Selection

- Total coefficients: 25
- Non-zero coefficients: 22
- Zero coefficients: 3
- Percentage zeroed: 12%

Zeroed features:

1. `num__hour_sin`
2. `num__hour_cos`
3. `cat__city_Mumbai`

Lasso achieves marginally better performance while producing a sparser model. The small differences between linear-family models do not establish statistically significant superiority.

## 5. Tree-Based Ensemble Models

### Random Forest

Configuration:

- Number of trees: 150
- Maximum depth: 12
- Minimum samples per leaf: 10
- Bootstrap: Enabled
- OOB scoring: Enabled
- Random seed: 42

| Metric | Value |
|---|---:|
| CV RMSE | 5.355903 |
| Validation RMSE | 5.310047 |
| OOB R² | 0.865890 |
| Validation R² | 0.862266 |

The OOB and validation R² scores differ by only 0.003624, suggesting consistent performance.

### Impurity-Based Feature Importance

| Feature | Importance |
|---|---:|
| distance_km | 0.680862 |
| prep_time_min | 0.150653 |
| distance_rain_interaction | 0.059655 |
| rider_load | 0.024694 |
| is_peak_hour | 0.023526 |

### Permutation Importance

| Feature | RMSE Increase | Std |
|---|---:|---:|
| distance_km | 10.178895 | 0.097962 |
| prep_time_min | 3.357713 | 0.095058 |
| distance_rain_interaction | 1.563719 | 0.065708 |
| is_peak_hour | 0.713072 | 0.046008 |
| rider_load | 0.676739 | 0.050298 |

Both methods identify distance, preparation time and distance-rain interaction as the leading predictors.

Impurity importance may favour continuous features, while permutation importance can be affected by correlated predictors. Neither method establishes causality.

### XGBoost

Twenty random hyperparameter configurations were evaluated using five-fold cross-validation.

| Parameter | Best Value |
|---|---:|
| n_estimators | 300 |
| max_depth | 2 |
| learning_rate | 0.05 |
| subsample | 1.0 |
| colsample_bytree | 1.0 |
| reg_lambda | 5 |

- Best CV RMSE: 4.916239
- Validation RMSE: 4.889976

### Early Stopping

- Maximum trees: 1,000
- Patience: 30 rounds
- Best iteration (zero-based): 431
- Best number of trees: 432
- Early stopping validation RMSE: 4.873545

Early stopping was conducted separately using the fixed training-validation split. It was not performed inside cross-validation and did not use the test dataset.

## 6. Hyperparameter Tuning and Experiment Tracking

### Validation Protocol

- Five-fold cross-validation.
- Shuffling enabled.
- Random seed: 42.
- Fixed training-validation split: 80/20.
- Fitting subset: 7,654 orders.
- Validation subset: 1,914 orders.
- Test dataset reserved for final reporting.

### Model Comparison

| Model | CV RMSE | Validation RMSE |
|---|---:|---:|
| Lasso | 4.791172 | 4.780213 |
| ElasticNet | 4.792202 | 4.784520 |
| Ridge | 4.792424 | 4.784868 |
| Linear Regression | 4.792436 | 4.785611 |
| XGBoost | 4.916239 | 4.889976 |
| Random Forest | 5.355903 | 5.310047 |
| KNN | 6.708624 | 6.674914 |
| Mean Baseline | 14.555099 | 14.309301 |

Lasso was selected using minimum cross-validation RMSE before final test evaluation.

### Experiment Log

| Experiment | Count |
|---|---:|
| Mean Baseline | 1 |
| Linear Regression | 1 |
| KNN | 15 |
| Ridge | 8 |
| Lasso | 8 |
| ElasticNet | 24 |
| Random Forest | 1 |
| XGBoost | 20 |
| XGBoost Early Stopping | 1 |
| FINAL | 1 |
| Total | 80 |

Experiment log: `experiments/experiment_log.csv`

Only the FINAL record contains final test metrics. The early-stopping diagnostic has no cross-validation score because it uses a separate validation procedure.

Training dataset SHA-256:

`00e17bb4d25310fac693d2bebc54a64cba72cacb88742595b17b18d3ea43919d`

## 7. Residual and Segment Analysis

Residuals are calculated as actual delivery time minus predicted delivery time.

| Metric | Value |
|---|---:|
| Residual mean | -0.044564 |
| Residual sample standard deviation | 4.920793 |
| Residual widening with distance | True |

The residual mean is close to zero, indicating minimal average prediction bias.

### City-Wise Performance

| City | Count | RMSE | MAE | Residual Std |
|---|---:|---:|---:|---:|
| Bengaluru | 518 | 4.619979 | 3.469539 | 4.624342 |
| Delhi | 450 | 4.741489 | 3.365768 | 4.744828 |
| Hyderabad | 426 | 4.931256 | 3.418612 | 4.936631 |
| Mumbai | 525 | 4.829503 | 3.565838 | 4.834091 |
| Pune | 473 | 5.464383 | 3.836690 | 5.459291 |

Pune has the highest city-level RMSE, while Bengaluru has the lowest.

### Distance-Wise Performance

| Distance Band | Count | RMSE | MAE | Residual Std |
|---|---:|---:|---:|---:|
| Short (≤3 km) | 950 | 3.588617 | 2.816521 | 3.590506 |
| Medium (>3 to 7 km) | 1,021 | 4.198776 | 3.342873 | 4.193682 |
| Long (>7 km) | 330 | 5.593739 | 4.350117 | 5.598374 |
| Missing | 91 | 13.804378 | 10.227002 | 13.854038 |

Residual spread increases across the three known-distance bands, indicating distance-dependent uncertainty.

Missing-distance orders have substantially worse performance, despite imputation.

### Business Interpretation

The average absolute delivery-time prediction error is approximately 3.53 minutes. Customers should receive estimated rather than guaranteed delivery times.

Long-distance deliveries may require wider uncertainty ranges. Missing distance information should trigger additional validation or a lower-confidence ETA.

### Limitations

- The dataset is synthetic and may not represent real-world delivery behaviour.
- Actual traffic conditions are not explicitly represented.
- Missing distance information substantially reduces prediction reliability.
- Preparation time and rider load must be available at inference time.
- Real-world deployment requires additional prospective validation and monitoring.

## 8. Model Artefact and Verification

| Property | Value |
|---|---|
| Selected model | Lasso Regression |
| Alpha | 0.005179474679231213 |
| Model path | models/eta_pipeline.joblib |
| File size | 3,317 bytes |
| Maximum permitted size | 25 MB |
| Size check | PASSED |
| Independent model loading | PASSED |
| Five-order prediction check | PASSED |

Model SHA-256:

`2240501c27cb24620d45435af94a34c8b2c25355664d341b3e93a9b4c8784cc3`

### Saved Model Predictions

| Order ID | Actual ETA | Predicted ETA |
|---|---:|---:|
| 100376 | 44.0 | 49.764359 |
| 105045 | 60.5 | 57.252174 |
| 105272 | 57.0 | 58.907638 |
| 104708 | 38.6 | 35.241058 |
| 101619 | 58.0 | 58.505123 |

The complete preprocessing and prediction pipeline can be loaded without retraining. Joblib artefacts must only be loaded from trusted sources.

## Conclusion

The selected Lasso model reduces test RMSE by 66.64%, exceeding the required 30% improvement target. It achieves test RMSE of 4.92 minutes, MAE of 3.53 minutes and R² of 0.8887.

The model is suitable for integration into the capstone's FastAPI demonstration, subject to the stated feature availability assumptions and deployment validation.

## Part B — Stage 1: ETA Regression

Eight regression approaches were evaluated using five-fold cross-validation, grid search and randomised hyperparameter search.

### Results

| Metric | Result |
|---|---:|
| Selected model | Lasso Regression |
| Baseline test RMSE | 14.7496 |
| Final test RMSE | 4.9200 |
| Test MAE | 3.5347 |
| Test R² | 0.8887 |
| RMSE improvement | 66.64% |
| Total experiment records | 80 |
| Model size | 3,317 bytes |

The model exceeded the required 30% RMSE improvement target.

### Reproduce Model Training

```bash
PYTHONPATH=. python scripts/partB_eta_regression.py
```

### Verify Saved Model

```bash
PYTHONPATH=. python scripts/check_eta_model.py
```

### Generated Artefacts

- `src/features.py`
- `scripts/partB_eta_regression.py`
- `scripts/check_eta_model.py`
- `models/eta_pipeline.joblib`
- `experiments/experiment_log.csv`
- `reports/partB_eta_model.md`
- `reports/eta_evaluation.json`
- `reports/eta_city_metrics.csv`
- `reports/eta_distance_metrics.csv`

Status: ETA regression implementation completed, achieving a 66.64% reduction in test RMSE.
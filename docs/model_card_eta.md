# Model Card - Delivery ETA Prediction

## 1. Model Details

- Project: Zomato Order Intelligence Platform
- Developer: Anand Mukharjee
- Model version: 1.0.0
- Algorithm: Lasso Regression
- Artifact: models/eta_pipeline.joblib
- Regularisation alpha: 0.005179474679231213
- Framework: scikit-learn
- Task: Supervised regression
- Output: Estimated delivery time in minutes

## 2. Intended Use

Estimate food delivery duration using order,
restaurant, workload and environmental features.

Support delivery planning and customer-facing
estimated arrival times.

The prediction is an estimate, not a guaranteed
delivery commitment.

## 3. Out-of-Scope Use

- Rider performance penalties
- Customer eligibility decisions
- Guaranteed delivery commitments
- Predictions for unvalidated markets
- Safety-critical autonomous decisions

## 4. Training and Evaluation Data

The project uses synthetic order data.

- Training orders: 9568
- Held-out test orders: 2392
- Random seed: 42
- Target: delivery_time_min
- Raw model inputs: 11
- Engineered numeric features: 14
- Engineered categorical features: 4

Customer identifiers and target-derived outcome
fields are excluded from model inputs.

The saved pipeline includes feature engineering,
missing-value imputation, scaling and encoding.

Preparation time must represent information
available at prediction time, not future outcomes.

## 5. Model Selection

Candidate models included a mean baseline,
Linear Regression, Ridge, Lasso, ElasticNet
and K-Nearest Neighbours.

Lasso was selected using cross-validation RMSE.

## 6. Overall Evaluation

| Metric | Result |
|---|---:|
| Baseline test RMSE | 14.749624 |
| Cross-validation RMSE | 4.791172 |
| Cross-validation RMSE standard deviation | 0.148265 |
| Validation RMSE | 4.780213 |
| Test RMSE | 4.919966 |
| Test MAE | 3.534684 |
| Test R-squared | 0.888725 |
| Test RMSE improvement over baseline | 66.643445% |

RMSE and MAE are measured in minutes.

## 7. City-Level Evaluation

| City | Orders | RMSE | MAE |
|---|---:|---:|---:|
| Bengaluru | 518 | 4.619979 | 3.469539 |
| Delhi | 450 | 4.741489 | 3.365768 |
| Hyderabad | 426 | 4.931256 | 3.418612 |
| Mumbai | 525 | 4.829503 | 3.565838 |
| Pune | 473 | 5.464383 | 3.836690 |

Pune has the highest observed city-level RMSE.

## 8. Distance-Level Evaluation

| Distance band | Orders | RMSE | MAE |
|---|---:|---:|---:|
| Short | 950 | 3.588617 | 2.816521 |
| Medium | 1021 | 4.198776 | 3.342873 |
| Long | 330 | 5.593739 | 4.350117 |
| Missing | 91 | 13.804378 | 10.227002 |

Orders with missing distance values have
substantially higher prediction errors.

## 9. Limitations

- Training and evaluation data are synthetic.
- Real traffic and road conditions are not
  comprehensively represented.
- Missing distance reduces prediction reliability.
- Extreme weather may cause distribution drift.
- The model does not produce calibrated
  prediction intervals.
- Production ETA confidence is logged as null
  because uncertainty is not calibrated.
- The API requires complete validated inputs,
  although offline preprocessing handles missing data.

## 10. Ethical Considerations

Do not use ETA predictions to penalise delivery
partners or pressure them into unsafe behaviour.

Communicate estimates as uncertain predictions.

Monitor prediction errors across geographic
regions and distance groups.

Avoid exposing customer identifiers or raw
request bodies in prediction logs.

## 11. Monitoring and Maintenance

- Validate input schemas.
- Monitor prediction latency and errors.
- Monitor feature drift using KS and PSI.
- Investigate PSI above 0.2.
- Evaluate retraining when drift persists or
  model performance deteriorates.
- Require release gate validation before promotion.

## 12. Reproduction and Evidence

- scripts/partB_eta_regression.py
- reports/eta_evaluation.json
- reports/eta_city_metrics.csv
- reports/eta_distance_metrics.csv
- experiments/experiment_log.csv
- tests/api_checks.py


# Model Card - Cancellation Risk Prediction

## 1. Model Details

- Project: Zomato Order Intelligence Platform
- Developer: Anand Mukharjee
- Model version: 1.0.0
- Algorithm: Logistic Regression
- Framework: scikit-learn
- Artifact: models/cancel_pipeline.joblib
- Threshold configuration: models/cancel_threshold.json
- Production threshold: 0.11
- Task: Binary classification
- Output: Cancellation probability and risk flag

## 2. Intended Use

Identify orders with elevated cancellation risk
to support proactive confirmation and human
customer support prioritisation.

The model is a decision-support system and
does not have autonomous cancellation authority.

## 3. Out-of-Scope Use

- Automatic order cancellation
- Customer penalties
- Account suspension
- Payment restrictions
- Discriminatory service prioritisation
- Unvalidated geographic markets

## 4. Training and Evaluation Data

The project uses synthetic order data.

| Dataset | Orders | Cancelled | Completed |
|---|---:|---:|---:|
| Training | 9568 | 626 | 8942 |
| Testing | 2392 | 157 | 2235 |

Training cancellation rate: 6.5426%.

Test cancellation rate: 6.5635%.

The dataset exhibits substantial class imbalance.

Customer identifiers and outcome-derived fields
are excluded from model inputs.

## 5. Model Selection

Candidate models included:

- Dummy baseline
- Logistic Regression
- Class-weighted Logistic Regression
- SMOTE Logistic Regression
- Random Forest
- XGBoost
- PyTorch neural network challenger

Logistic Regression was retained as the
production model based on the completed
model-selection and cost evaluation.

The production threshold was selected using
training out-of-fold predictions.

## 6. Overall Test Evaluation

| Metric | Result |
|---|---:|
| PR-AUC (average precision) | 0.339363 |
| ROC-AUC | 0.811023 |
| Precision | 0.227390 |
| Recall | 0.560510 |
| False-positive rate | 0.133781 |
| Selection rate | 0.161789 |
| True positives | 88 |
| False positives | 299 |
| True negatives | 1936 |
| False negatives | 69 |

## 7. Cost-Sensitive Evaluation

Assumed false-negative cost: INR 120.

Assumed false-positive cost: INR 15.

| Policy | Threshold | Cost per 1000 INR |
|---|---:|---:|
| Default | 0.50 | 7267.976589 |
| Optimised | 0.11 | 5336.538462 |

Modeled error cost reduction: approximately 26.57%.

These are synthetic evaluation costs rather
than measured business savings.

## 8. City-Level Evaluation

| City | Orders | Selection rate | TPR | FPR | Precision |
|---|---:|---:|---:|---:|---:|
| Bengaluru | 518 | 0.164093 | 0.484848 | 0.142268 | 0.188235 |
| Delhi | 450 | 0.133333 | 0.520000 | 0.110588 | 0.216667 |
| Hyderabad | 426 | 0.154930 | 0.655172 | 0.118388 | 0.287879 |
| Mumbai | 525 | 0.203810 | 0.620690 | 0.179435 | 0.168224 |
| Pune | 473 | 0.145877 | 0.536585 | 0.108796 | 0.318841 |

## 9. Fairness Assessment

- Demographic parity difference: 0.070476
- Equal-opportunity difference: 0.170324
- False-positive rate difference: 0.070639
- Selection ratio: 0.654206
- Screening threshold: 0.80
- Fairness screening status: FLAGGED

Mumbai has the highest selection rate and
false-positive rate.

Delhi has the lowest selection rate.

City groups contain only 25 to 41 actual
cancellations, limiting statistical reliability.

Proposed mitigation: evaluate training sample
reweighting and compare fairness, predictive
performance and intervention cost on validation data.

Mitigation has not been implemented or validated.

## 10. Human Oversight

| Risk band | Probability | Action |
|---|---|---|
| Low | Below 0.11 | No additional action |
| Medium | 0.11 to below 0.41 | Confirmation message |
| High | At least 0.41 | Human support review and call |

Expected intervention volumes per 1000 orders:

- No action: 838.21
- Confirmation message: 145.48
- Human support call: 16.30

Illustrative operating cost: INR 698.58 per
1000 orders.

The upper threshold is derived from training
OOF precision, not from measured call effectiveness.

Human agents retain final decision authority.

## 11. Limitations

- Synthetic data cannot establish real-world
  predictive performance or fairness.
- Class imbalance limits minority-class precision.
- Geographic fairness screening is flagged.
- Probability calibration has not been established.
- False positives may create unnecessary contacts.
- False negatives may miss cancellation risks.
- Intervention effectiveness is unvalidated.
- Input and concept drift may degrade performance.

## 12. Ethical Considerations

Never automatically cancel an order or penalise
a customer based solely on model predictions.

Minimise unnecessary customer contact.

Monitor intervention burden across cities.

Do not expose identifiers or raw request bodies
in structured prediction logs.

Provide human review and override mechanisms.

## 13. Monitoring and Maintenance

Monitor prediction counts, errors, latency,
rolling cancellation flag rate and feature drift.

Reassess fairness and model performance before
promoting any retrained model.

Investigate the existing fairness disparity
before real-world deployment.

## 14. Reproduction and Evidence

- scripts/partB_cancel_risk.py
- reports/cancel_cv_summary.csv
- reports/cancel_threshold_sweep.csv
- reports/cancel_threshold_test.csv
- reports/fairness_city_metrics.csv
- reports/fairness_summary.json
- reports/human_oversight_policy.csv
- mlops/responsible_ai.py
- mlops/human_oversight.py


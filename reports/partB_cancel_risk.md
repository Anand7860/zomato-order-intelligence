# Part B — Stage 2: Cancellation Risk Classification

## 1. Problem Framing

The objective is to estimate the probability that an order
will be cancelled before its final outcome is known.

The target is `cancelled`, where 1 represents cancellation
and 0 represents completion.

This is an imbalanced binary classification problem.
Accuracy alone is insufficient because a model predicting
every order as completed can achieve high accuracy while
failing to identify cancellations.

PR-AUC, precision, recall, F1, ROC-AUC and asymmetric
business costs are used for evaluation.

## 2. Dataset and Class Imbalance

| Dataset | Orders | Completed | Cancelled | Cancellation rate |
|---|---:|---:|---:|---:|
| Training | 9568 | 8942 | 626 | 6.5426% |
| Testing | 2392 | 2235 | 157 | 6.5635% |

The training imbalance ratio is approximately
14.28:1.

The no-skill test PR-AUC reference is
0.065635.

An always-completed classifier achieves accuracy
93.4365%, but cancellation
recall is zero.

## 3. Feature Engineering and Leakage Prevention

The cancellation model uses the reusable feature
engineering implementation in `src/features.py`.

The saved pipeline begins with `build_features`.

The pipeline uses 11 raw input fields, 18 engineered
features and 25 encoded features.

Order identifiers, customer identifiers, delivery
outcomes, cancellation outcomes and refund outcomes
are excluded from the model inputs.

Training-derived restaurant frequency counts are
preserved inside the fitted pipeline.

Imputation and encoding are incorporated into the
model preprocessing workflow.

Preparation time must represent information available
at prediction time, such as an estimated preparation
duration, rather than a future observed outcome.

## 4. Logistic Regression and Imbalance Handling

Five classification approaches were evaluated using
stratified cross-validation:

- Default Logistic Regression
- SMOTE Logistic Regression
- Class-weighted Logistic Regression
- Balanced Random Forest
- XGBoost

Default Logistic Regression achieved the highest mean
cross-validation PR-AUC.

### Cross-validation results

| Model                  |   Precision |   Recall |       F1 |   PR_AUC |   ROC_AUC |   PR_AUC_STD |
|:-----------------------|------------:|---------:|---------:|---------:|----------:|-------------:|
| Default Logistic       |    0.521859 | 0.052673 | 0.094857 | 0.262764 |  0.781521 |     0.032057 |
| SMOTE Logistic         |    0.155585 | 0.694959 | 0.254210 | 0.251449 |  0.778638 |     0.026648 |
| Balanced Logistic      |    0.154115 | 0.686933 | 0.251666 | 0.250638 |  0.779727 |     0.026415 |
| Balanced Random Forest |    0.380912 | 0.111784 | 0.171446 | 0.223574 |  0.753597 |     0.013361 |
| XGBoost                |    0.256367 | 0.222057 | 0.237719 | 0.191988 |  0.704380 |     0.030221 |

Class weighting and SMOTE improved recall at the
evaluated classification threshold, but did not improve
mean PR-AUC over Default Logistic Regression.

Model selection therefore favoured Default Logistic
Regression, followed by separate threshold optimisation.

Detailed fold-level results are available in
`cancel_cv_folds.csv`.

## 5. Decision Tree and Pruning

Decision trees were evaluated before and after pruning.

| Model    |   Train_PR_AUC |   Test_PR_AUC |      Gap |   Depth |   Leaves |   Manual_Gini |   Root_Gini |
|:---------|---------------:|--------------:|---------:|--------:|---------:|--------------:|------------:|
| Unpruned |       1.000000 |      0.084252 | 0.915748 |      22 |      778 |      0.122292 |    0.122292 |
| Pruned   |       0.211708 |      0.207935 | 0.003773 |       4 |       15 |      0.122292 |    0.122292 |

The unpruned tree achieved perfect training PR-AUC
but poor test PR-AUC, indicating severe overfitting.

Pruning reduced tree depth from 22 to 4 and the
number of leaves from 778 to 15.

The train-test PR-AUC gap decreased from approximately
0.915748 to 0.003773.

Manual root Gini impurity and the fitted tree's root
impurity agree to floating-point precision.

The complete pruned tree rules are stored in
`cancel_tree_rules.txt`.

Tree thresholds apply to preprocessed feature values.
They must not be interpreted directly as original
distance, currency or rider-load units.

## 6. Cost-Sensitive Threshold Optimisation

The assumed error costs are:

- False negative: INR 120
- False positive: INR 15

Cost per 1,000 orders is calculated as:

    1000 * (120 * FN + 15 * FP) / N

Threshold selection was based on training out-of-fold
predictions, not the independent test set.

Selected threshold: 0.11

Selection method: minimum training OOF cost per 1000 orders

Tie-break rule: lower threshold

Training OOF cost per 1,000 orders:
INR 5676.73.

The full threshold sweep is available in
`cancel_threshold_sweep.csv`.

### Independent test results

| Policy    |   Threshold |   TN |   FP |   FN |   TP |   Precision |   Recall |   Cost_per_1000 |
|:----------|------------:|-----:|-----:|-----:|-----:|------------:|---------:|----------------:|
| Default   |    0.500000 | 2228 |    7 |  144 |   13 |    0.650000 | 0.082803 |     7267.976589 |
| Optimised |    0.110000 | 1936 |  299 |   69 |   88 |    0.227390 | 0.560510 |     5336.538462 |

The optimised threshold increases cancellation recall
while reducing precision.

Estimated error-cost reduction compared with the
default 0.50 threshold is 26.57%.

Estimated error-cost difference is INR 1931.44
per 1,000 orders.

The always-completed baseline costs
INR 7876.25 per 1,000 orders.

The optimised policy reduces estimated error cost
by 32.25% relative to that baseline.

These figures represent assumed error costs, not
measured operational savings.

## 7. Explainability Using SHAP

SHAP explanations were generated for the XGBoost
challenger, not the production Logistic Regression
model.

### Global feature importance

| Feature               |   Mean_Absolute_SHAP |
|:----------------------|---------------------:|
| num__distance_km      |             0.848893 |
| num__order_value_inr  |             0.789527 |
| num__rider_load       |             0.605282 |
| cat__payment_mode_cod |             0.488362 |
| num__prep_time_min    |             0.440611 |

Distance, basket value, rider load, cash-on-delivery
payment and preparation time were the five most
important features in the reported SHAP analysis.

Mean absolute SHAP values indicate contribution
magnitude, not whether a feature always increases risk.

### Local explanations


#### Highest risk example

- Synthetic order ID: 101619
- XGBoost probability: 99.479467%
- Base raw margin: -0.024088
- Model raw margin: 5.252863
- Reconstructed margin: 5.252863

| Feature | SHAP contribution |
|---|---:|
| num__rider_load | 4.500241 |
| cat__payment_mode_cod | 1.693721 |
| num__distance_km | -0.704532 |

The XGBoost model estimates 99.4795% cancellation risk; the observed rider load raised risk, the observed payment mode cod raised risk, the observed distance km lowered risk relative to its baseline.


#### Median risk example

- Synthetic order ID: 103072
- XGBoost probability: 3.263870%
- Base raw margin: -0.024088
- Model raw margin: -3.389073
- Reconstructed margin: -3.389073

| Feature | SHAP contribution |
|---|---:|
| num__distance_km | -0.764995 |
| cat__payment_mode_cod | -0.655049 |
| cat__payment_mode_wallet | -0.611214 |

The XGBoost model estimates 3.2639% cancellation risk; the observed distance km lowered risk, the observed payment mode cod lowered risk, the observed payment mode wallet lowered risk relative to its baseline.


#### Lowest risk example

- Synthetic order ID: 103898
- XGBoost probability: 0.002753%
- Base raw margin: -0.024088
- Model raw margin: -10.500297
- Reconstructed margin: -10.500295

| Feature | SHAP contribution |
|---|---:|
| num__rider_load | -2.062845 |
| num__distance_km | -1.988455 |
| num__order_value_inr | -1.245553 |

The XGBoost model estimates 0.0028% cancellation risk; the observed rider load lowered risk, the observed distance km lowered risk, the observed order value inr lowered risk relative to its baseline.


SHAP contributions are expressed on the XGBoost raw
margin scale. These are model explanations rather
than causal estimates.

The detailed local explanations and reconstruction
values are available in `cancel_shap_local.csv`.

## 8. Final Production Model

| Metric | Result |
|---|---:|
| Selected model | Logistic Regression |
| Mean CV PR-AUC | 0.262764 |
| Test PR-AUC | 0.339363 |
| Test ROC-AUC | 0.811023 |
| Production threshold | 0.11 |
| Test precision | 0.227390 |
| Test recall | 0.560510 |
| Error cost per 1,000 orders | INR 5336.54 |
| Model size | 3398 bytes |

### Confusion matrix

Rows represent actual classes and columns represent
predicted classes.

| Actual / Predicted | Completed | Cancelled |
|---|---:|---:|
| Completed | 1936 | 299 |
| Cancelled | 69 | 88 |

The selected model is retained for production serving.

The PyTorch challenger is evaluated separately in
`partB_neural_challenger.md`.

## 9. Independent Model Verification

The saved model was independently verified again on
14 December 2026 without retraining.

Verified results:

- Required model files: PASSED
- Feature transformer: PASSED
- Training frequency counts: PASSED
- Saved threshold: 0.11
- Test PR-AUC: 0.339363
- Test ROC-AUC: 0.811023
- Test cost per 1,000 orders: INR 5336.54
- Verification exit code: 0

### Sample saved-model predictions

| Synthetic order ID | Probability | Risk flag |
|---|---:|---:|
| 100376 | 0.016312 | 0 |
| 105045 | 0.243113 | 1 |
| 105272 | 0.010852 | 0 |
| 104708 | 0.007792 | 0 |
| 101619 | 0.525559 | 1 |

Model SHA256:

    3b99491994b81142f660f3422e67ac935e38e2864594aa78bf01050234384db2

Independent verification result:

    ALL MODEL VERIFICATION CHECKS PASSED

## 10. Business Interpretation and Limitations

The optimised policy identifies more cancellations
than the default threshold but generates additional
false-positive alerts.

Predicted probabilities have not been independently
validated for calibration.

The data is synthetic and the observed performance
does not establish real-world generalisation.

Geographic fairness screening identifies disparities
requiring investigation before operational deployment.

The proposed intervention policy requires human
oversight. Automatic cancellation and customer
penalties are not recommended.

The assumed costs do not establish that interventions
will prevent cancellations.

SHAP explanations describe the XGBoost challenger
and should not be attributed to Logistic Regression.

See `../docs/model_card_cancel_risk.md` and
`partE_serving_and_responsible_ai.md` for additional
limitations and oversight analysis.

## 11. Reproduction

Run commands from the repository root.

Training and evaluation:

```bash
PYTHONPATH=. python -u scripts/partB_cancel_risk.py
```

Expected result: cancellation evaluation artifacts,
the selected model and threshold configuration.

Independent verification without retraining:

```bash
PYTHONPATH=. python scripts/check_cancel_model.py
```

Expected result:

    ALL MODEL VERIFICATION CHECKS PASSED

## 12. Saved Artifacts

- `../models/cancel_pipeline.joblib`
- `../models/cancel_threshold.json`
- `cancel_cv_summary.csv`
- `cancel_cv_folds.csv`
- `cancel_threshold_sweep.csv`
- `cancel_threshold_test.csv`
- `cancel_tree_comparison.csv`
- `cancel_tree_rules.txt`
- `cancel_shap_global.csv`
- `cancel_shap_local.csv`

## Documentation Provenance

This standalone report was reconstructed on
14 December 2026 using existing evaluation artifacts,
saved model configuration and independent verification.

No model was retrained or modified during this
documentation correction.

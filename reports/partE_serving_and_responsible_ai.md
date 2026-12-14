# Part E — Serving, MLOps and Responsible AI

## Task 1 — FastAPI Application

### Objective

Deploy the trained ETA regression model, cancellation risk classifier and guarded RAG support assistant through a unified REST API.

### Implementation

The FastAPI application is implemented in `app/main.py`, with request and response validation defined in `app/schemas.py`.

The ETA and cancellation pipelines are loaded once during application startup. Both pipelines embed the original `src.features.build_features` function and retain restaurant frequency counts calculated from the training dataset.

This prevents independent feature engineering logic from being introduced during serving.

### API Endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/` | Application welcome message |
| GET | `/health` | Application health check |
| GET | `/info` | Model metadata and feature information |
| POST | `/predict/eta` | Delivery time prediction |
| POST | `/predict/cancel-risk` | Cancellation probability and risk flag |
| POST | `/support/ask` | Guarded RAG customer support |

### Automated Verification Results

| Verification | Result |
|---|---|
| Mandatory endpoints | 6/6 passed |
| ETA prediction parity | 5/5 passed |
| Cancellation prediction parity | 5/5 passed |
| Maximum ETA absolute error | 0.0 |
| Maximum cancellation absolute error | 0.0 |
| Required absolute tolerance | 1e-9 |
| Invalid request validation | 12/12 passed |
| Complete dataset schema compatibility | 2114/2114 |
| Legitimate support question | Passed |
| Prompt injection protection | Passed |
| Dependency consistency | Passed |

### Model Configuration

The production ETA model is Lasso Regression. The production cancellation classifier is Logistic Regression, using the saved cost-optimized threshold of 0.11.

Both saved pipelines contain restaurant frequency statistics for 240 restaurants.

The RAG assistant uses Qwen2.5-0.5B-Instruct, dense embeddings, reranked retrieval and a similarity threshold of 0.25.

### Security and Privacy

The support endpoint integrates the two-level prompt injection detector, harmful-content routing, retrieval similarity guard and output sanitization.

The tested injection attempt was blocked by both keyword and model-based detection. Retrieval and answer generation were skipped.

Raw support questions and model outputs are not included in the application's explicit exception logs.

### Limitations

Training-serving parity was verified on five complete synthetic test records rather than the entire test dataset.

The API currently requires complete inputs, although the underlying pipelines support missing-value imputation.

Successful support smoke tests do not establish general factual accuracy or comprehensive security protection. The broader limitations identified in Part D remain applicable.

The local support assistant depends on cached model weights and an available Chroma vector store.

### Reproduction

Start the application:

```bash
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Run automated verification:

```bash
PYTHONPATH=. python tests/api_checks.py
```

Detailed execution evidence is recorded in `docs/verification_log.md`.

**Task 1 status: Implementation and automated verification completed.**


## Task 2 — Docker Packaging

### Implementation

The application was containerized using Python 3.12 slim
and pinned project dependencies.

The Dockerfile installs dependencies before copying the
application source to enable dependency layer caching.

The .dockerignore excludes local caches, virtual environments,
secrets, runtime logs and the Chroma vector store.

### Verification Results

| Check | Result |
|---|---|
| Docker image build | PASS |
| Container startup | PASS |
| Health endpoint | PASS |
| ETA prediction | PASS |
| Cancellation prediction | PASS |
| CPU-only PyTorch | PASS |
| Dependency consistency | PASS |
| Support safe fallback | Verified |

### Deployment Details

- Image: zomato-order-intelligence:v1
- Image disk usage: 3.24 GB
- PyTorch: 2.15.0+cpu
- API port: 8000
- ETA prediction: 49.76435922987181 minutes
- Cancellation probability: 0.01631193524792116
- Cancellation threshold: 0.11

### Limitations

The fresh Docker image does not include downloaded
Hugging Face models or the Chroma vector store.

The support endpoint safely blocks requests when its
security classifier cannot operate. Full RAG functionality
requires the model resources and a rebuilt vector store.

The observed fallback message differs from the standard
RAG refusal message.

The deployment was verified locally rather than on a
public cloud platform.

Detailed evidence is recorded in docs/verification_log.md.


## Task 3 - Automated Release Gates

### Objective

Prevent invalid datasets, underperforming models and
invalid predictions from being released into production.

### Implementation

File: mlops/pipeline_gates.py

The release pipeline implements three independent gates:

1. Data quality gate
2. Model performance gate
3. Prediction output gate

A release is approved only when all three gates pass.
Any failed gate returns a non-zero process exit code.

### Data Quality Gate

The gate validates:

- Dataset column count: 17
- Raw input feature count: 11
- Engineered feature count: 18
- Encoded feature count: 25 per production pipeline
- No missing values after preprocessing
- Finite transformed feature values
- Binary cancellation target
- No constant raw or encoded features
- Minimum minority-class share: 5%

The minority-class threshold is configurable through
the --min-minority-share command-line argument.

The default threshold should only be relaxed for
naturally rare events after reviewing the available
positive examples and documenting the justification.

### Model Performance Gate

| Metric | Required | Actual | Result |
|---|---|---|---|
| ETA RMSE improvement | >= 30% | 66.6434% | PASS |
| Cancellation PR-AUC | >= 0.131271 | 0.339363 | PASS |
| Finite probabilities | Required | Verified | PASS |
| Probability range | 0 to 1 | Verified | PASS |

The ETA baseline uses the mean delivery time calculated
from the training dataset.

PR-AUC is measured using average precision, consistent
with the earlier classification evaluation.

### Prediction Output Gate

- Minimum predicted ETA: 19.004776 minutes
- Maximum predicted ETA: 139.267393 minutes
- Cancellation labels: 0 and 1
- Saved cancellation threshold: 0.11
- Total test predictions: 2392
- Flagged orders: 387

All prediction output checks passed.

### Release Validation Results

| Scenario | Data gate | Model gate | Output gate | Exit code |
|---|---|---|---|---|
| Normal release | PASS | PASS | PASS | 0 |
| Constant feature | FAIL | PASS | PASS | 1 |
| 10% minority threshold | FAIL | PASS | PASS | 1 |

The deliberate constant feature test assigned items = 1
to every row of an in-memory training dataset copy.

Both production preprocessing pipelines detected the
constant encoded feature at index 0.

The configurable threshold test correctly blocked the
release because the actual minority-class share of
6.5426% was below the configured minimum of 10%.

### Limitations

The feature counts are fixed to the current production
schema and must be reviewed when the schema changes.

The release gates evaluate the existing synthetic
held-out dataset. Passing these gates does not guarantee
performance on future real-world data.

The gates are executable locally but have not been
integrated into an automated CI/CD service.

### Conclusion

All three validation scenarios produced the expected
release decisions and process exit codes.

Detailed execution evidence is recorded in
docs/verification_log.md.



## Task 4 - Structured Logging and Metrics

### Objective

Monitor prediction requests, application errors,
cancellation risk flags and API processing latency
while protecting sensitive request information.

### Implementation

Files:

- mlops/monitoring.py
- app/main.py
- tests/monitoring_checks.py

Runtime log:

- logs/predictions.jsonl

Monitoring endpoint:

- GET /metrics

HTTP middleware records both successful prediction
requests and unsuccessful requests, including
HTTP 422 input validation errors.

### Structured Logging

Every monitored prediction request produces one
JSON record containing:

- UTC timestamp
- Model version
- Endpoint
- Prediction
- Confidence
- Latency in milliseconds
- Request status
- HTTP status code

An explicit allowlist prevents raw request bodies,
customer identifiers, email addresses and API keys
from being copied into the prediction logs.

ETA confidence is recorded as null because Lasso
does not provide native prediction confidence.

Cancellation confidence represents the probability
assigned to the threshold-based decision class.

### Monitoring Metrics

The monitoring module maintains:

1. Total request counter
2. Successful prediction counter
3. Error counter
4. Endpoint-specific request counters
5. Rolling cancellation flag gauge
6. Request latency distribution

The cancellation gauge uses a deque with a maximum
length of 100 successful cancellation predictions.

The latency distribution retains the latest 10000
monitored requests.

Thread locks protect shared counters and file writes
within a single application process.

### Simulation Results

| Metric | Result |
|---|---:|
| Total requests | 200 |
| Valid ETA requests | 78 |
| Valid cancellation requests | 120 |
| Expected validation errors | 2 |
| Successful predictions | 198 |
| Error rate | 1% |
| JSON log records | 200 |
| Rolling gauge observations | 100 |
| Flagged orders in rolling window | 21 |
| Rolling flag rate | 21% |

Both validation errors were deliberately introduced.

The 21% flag rate represents predicted cancellation
risk decisions rather than actual cancellations.

### Latency Results

| Metric | Latency (ms) |
|---|---:|
| Minimum | 0.287542 |
| Mean | 4.921735 |
| P50 | 4.806000 |
| P95 | 5.241023 |
| P99 | 5.588507 |
| Maximum | 26.178750 |

P99 matters more than average latency when assessing
tail performance because average latency can conceal
slow requests experienced by a minority of users.

### Privacy Verification

All 200 JSON records passed the structured field
validation and sensitive-value exclusion checks.

Runtime logs are excluded from Git through the
logs/ rule in .gitignore.

Twenty actual JSON log samples are recorded in
docs/verification_log.md.

### Limitations

- Sequential local simulation rather than concurrent
  production load testing.
- Latency excludes external network overhead and
  monitoring file writes.
- Metrics reset when the application process restarts.
- Multi-worker metric aggregation is not implemented.
- Log rotation is not implemented.
- Monitoring write failures may cause missing records.
- ETA prediction confidence is unavailable.
- The metrics endpoint requires access protection
  before public production deployment.

### Conclusion

All 200 simulated requests produced the expected
results. Structured logging, counters, rolling
metrics, privacy checks and latency percentile
validation passed successfully.

## Task 5 - Data Drift Detection

### Objective

Detect changes in incoming feature distributions
that may affect production model reliability.

### Implementation

- Module: mlops/drift.py
- Reference: data/train.csv (9568 rows)
- Evaluation: data/test.csv (2392 rows)
- Random seed: 42

Six numeric inputs are monitored using the
two-sample Kolmogorov-Smirnov test and Population
Stability Index (PSI).

Weather is monitored using categorical PSI.

### Methodology

Numeric PSI uses ten reference quantile bins.
Duplicate quantile edges are removed and actual
bin counts are reported.

Outer boundaries are extended to negative and
positive infinity to capture out-of-range values.

Empty bin proportions are replaced with 0.0001.

Missing numeric values are excluded. Missing
weather values form a separate category.

Drift classifications:

- PSI below 0.1: no drift
- PSI from 0.1 to 0.2: monitor
- PSI above 0.2: significant drift

All seven monitored inputs are model features.

### Normal Test Dataset Results

| Feature | Bins | KS statistic | KS p-value | PSI | Status |
|---|---:|---:|---:|---:|---|
| items | 6 | 0.008048 | 0.999620 | 0.000744 | No drift |
| order_value_inr | 10 | 0.013273 | 0.886114 | 0.001676 | No drift |
| distance_km | 10 | 0.014177 | 0.847073 | 0.003085 | No drift |
| prep_time_min | 10 | 0.014361 | 0.832381 | 0.002971 | No drift |
| rider_load | 5 | 0.004769 | 1.000000 | 0.000899 | No drift |
| promo_used | 1 | 0.008048 | 0.999620 | 0.000000 | No drift |
| weather | 4 | N/A | N/A | 0.000682 | No drift |

No significant drift was detected in the normal
held-out dataset.

### Shifted Dataset Simulation

A deep copy of the test dataset was created.

Distance was increased by 4 km for every
non-missing distance observation.

Using random seed 42, exactly 414 non-heavy-rain
rows were relabelled as heavy_rain.

The original datasets were not modified.

### Shifted Test Dataset Results

| Feature | Bins | KS statistic | KS p-value | PSI | Status |
|---|---:|---:|---:|---:|---|
| items | 6 | 0.008048 | 0.999620 | 0.000744 | No drift |
| order_value_inr | 10 | 0.013273 | 0.886114 | 0.001676 | No drift |
| distance_km | 10 | 0.617845 | 3.41e-321 | 4.894525 | Significant drift |
| prep_time_min | 10 | 0.014361 | 0.832381 | 0.002971 | No drift |
| rider_load | 5 | 0.004769 | 1.000000 | 0.000899 | No drift |
| promo_used | 1 | 0.008048 | 0.999620 | 0.000000 | No drift |
| weather | 4 | N/A | N/A | 0.232559 | Significant drift |

Both deliberately shifted inputs were detected
as significantly drifted.

The other five features retained their original
PSI and KS results.

### Weather Distribution

| Category | Reference | Normal test | Shifted test |
|---|---:|---:|---:|
| clear | 6566 | 1670 | 1353 |
| rain | 2053 | 492 | 400 |
| heavy_rain | 756 | 184 | 598 |
| missing | 193 | 46 | 41 |
| Total | 9568 | 2392 | 2392 |

Heavy rain increased from 7.69% to exactly 25%.

Five missing-weather rows were included in the
random relabelling procedure.

### Retraining Rule

Investigate significant PSI drift above 0.2 and
initiate retraining if it persists for three
consecutive daily monitoring windows or is
accompanied by degraded model performance.

Promote a retrained model only after it passes
data, model, output and fairness validation
against the current production model.

### Generated Artifacts

- reports/drift_normal.csv
- reports/drift_shifted.csv
- reports/drift_weather_distribution.csv

### Limitations

- Drift was simulated using synthetic data.
- Input drift does not necessarily establish
  concept drift or reduced predictive accuracy.
- PSI is sensitive to binning and smoothing.
- Single-bin PSI cannot detect changes in the
  proportion of binary promo_used values.
- Automatic production retraining is not implemented.

### Conclusion

The monitoring system detected both deliberately
shifted features while reporting no significant
drift in the normal dataset.

The statistical drift detection acceptance
criteria were satisfied.


## Task 6 - Responsible AI

### 6.1 Fairness Evaluation

Production model: Logistic Regression

Decision threshold: 0.11

Evaluation dataset: 2392 held-out orders.

The saved production pipeline was evaluated
without retraining or threshold modification.

#### City-wise Fairness Metrics

| City | Orders | Positives | Selection rate | TPR | FPR | Precision |
|---|---:|---:|---:|---:|---:|---:|
| Bengaluru | 518 | 33 | 0.164093 | 0.484848 | 0.142268 | 0.188235 |
| Delhi | 450 | 25 | 0.133333 | 0.520000 | 0.110588 | 0.216667 |
| Hyderabad | 426 | 29 | 0.154930 | 0.655172 | 0.118388 | 0.287879 |
| Mumbai | 525 | 29 | 0.203810 | 0.620690 | 0.179435 | 0.168224 |
| Pune | 473 | 41 | 0.145877 | 0.536585 | 0.108796 | 0.318841 |

#### City-wise Confusion Counts

| City | TP | FP | TN | FN |
|---|---:|---:|---:|---:|
| Bengaluru | 16 | 69 | 416 | 17 |
| Delhi | 13 | 47 | 378 | 12 |
| Hyderabad | 19 | 47 | 350 | 10 |
| Mumbai | 18 | 89 | 407 | 11 |
| Pune | 22 | 47 | 385 | 19 |
| Total | 88 | 299 | 1936 | 69 |

#### Fairness Measures

| Metric | Result |
|---|---:|
| Demographic parity difference | 0.070476 |
| Equal-opportunity difference | 0.170324 |
| False-positive rate difference | 0.070639 |
| Selection ratio | 0.654206 |
| Selection ratio screening threshold | 0.80 |

Fairness screening status: FLAGGED.

Mumbai has the highest selection rate at 20.38%,
while Delhi has the lowest at 13.33%.

The selection ratio is below the required 0.80
screening threshold.

Mumbai also has the highest false-positive rate
and the lowest precision.

Hyderabad has the highest true-positive rate,
while Bengaluru has the lowest.

#### Interpretation and Limitations

Actual cancellation counts range from only
25 to 41 per city.

Consequently, city-level metrics may have
substantial statistical uncertainty.

Differences in order characteristics and underlying
cancellation rates may contribute to the disparities.

The observed differences do not establish causal
discrimination.

Synthetic data cannot establish real-world fairness.

#### Proposed Mitigation

Evaluate sample reweighting during training to
reduce geographic disparities.

Compare candidate models using validation-set
fairness, PR-AUC and expected intervention cost.

The trade-off is that reducing disparities may
decrease predictive performance or increase
operational costs.

The existing production threshold remains unchanged.

No fairness mitigation was trained or validated
as part of this evaluation.

#### Generated Artifacts

- reports/fairness_city_metrics.csv
- reports/fairness_summary.json
- reports/fairness_overall.json

All fairness calculation and production model
parity checks passed, but the fairness screening
threshold was not satisfied.


### 6.2 Privacy Assessment

The privacy audit classifies every CSV column
and nested JSON key in the data directory.

Implementation: mlops/privacy_audit.py

Complete classification table:
reports/privacy_classification.csv

The audit covers the original eight datasets
and six additional processed or evaluation files.

#### Privacy Policy

- Customer, user, order and ticket identifiers
  are treated as linkable identifiers.
- Restaurant identifiers identify business entities.
- Geographic, temporal and transaction attributes
  are treated as potential quasi-identifiers.
- Free-text fields may contain personal information
  and must be treated as potentially sensitive.
- Synthetic identifiers do not represent real
  customer identities.
- Prediction logs exclude raw request bodies,
  customer identifiers, order identifiers,
  restaurant identifiers and API keys.
- Identifiers are omitted from prediction logs
  rather than hashed or pseudonymised.
- Support responses pass through output privacy
  sanitisation before being returned.
- Raw support questions are not stored in the
  structured prediction log.

Pseudonymisation replaces identifying values with
substitute identifiers that may remain linkable.

Anonymisation reduces identification risk so that
individuals are no longer reasonably identifiable.

Removing identifiers alone does not guarantee
anonymisation because remaining attributes may
enable re-identification.

The synthetic dataset is not evidence that an
equivalent production dataset would be anonymous.

### 6.3 Human Oversight

The lower intervention threshold of 0.11 was
selected by minimising training out-of-fold cost.

The upper threshold of 0.41 is the first higher
threshold in the training sweep achieving at
least 50% precision.

Upper threshold training OOF precision: 0.504202.

The upper threshold is a proposed operational
policy, not a validated optimal call threshold.

#### Intervention Policy

| Risk band | Probability | Action | Orders | Orders per 1000 | Observed cancellation rate |
|---|---|---|---:|---:|---:|
| Low | Below 0.11 | No action | 2005 | 838.210702 | 0.034414 |
| Medium | 0.11 to below 0.41 | Confirmation message | 348 | 145.484950 | 0.186782 |
| High | At least 0.41 | Human support call | 39 | 16.304348 | 0.589744 |

#### Observed Outcomes

| Risk band | Cancelled | Completed |
|---|---:|---:|
| Low | 69 | 1936 |
| Medium | 65 | 283 |
| High | 23 | 16 |
| Total | 157 | 2235 |

#### Cost Implications

| Risk band | Assumed unit cost INR | Operating cost per 1000 INR | Part B error cost per 1000 INR |
|---|---:|---:|---:|
| Low | 0 | 0.000000 | 3461.538462 |
| Medium | 2 | 290.969900 | 1774.665552 |
| High | 25 | 407.608696 | 100.334448 |
| Total | N/A | 698.578595 | 5336.538462 |

Message and call costs are illustrative assumptions,
not measured Zomato operating costs.

Part B error costs are reported separately from
intervention operating costs.

Intervention effectiveness has not been measured.
No prevented cancellations or realised savings
are claimed.

#### Human Control

- Do not automatically cancel orders.
- Do not penalise customers based on model scores.
- Human agents retain final decision authority.
- Agents may override recommendations.
- Customers must be able to decline interventions.
- Monitor intervention burden across cities.
- Investigate geographic fairness disparities.
- Validate effectiveness before production rollout.

The intervention policy is an offline simulation.
No messaging or telephone service is connected.

#### Generated Artifacts

- reports/human_oversight_policy.csv
- reports/human_oversight_summary.json


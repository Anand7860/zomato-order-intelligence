# Verification Log

<!-- PART_E_API_START -->
## Part E — Task 1: FastAPI Verification

Verification date: 2026-12-13

Environment: macOS, Python 3.12, Conda zomato_project.

### Reproduction command

```bash
PYTHONPATH=. python tests/api_checks.py
```

### Actual test output

```text
FASTAPI AUTOMATED VERIFICATION
======================================================================
Total test records: 2392
Complete test records: 2114
Selected test records: 5

Offline models loaded: PASSED
Saved cancellation threshold: 0.11

STARTING ZOMATO ORDER INTELLIGENCE
============================================================
ETA feature pipeline: PASSED
Estimator: Lasso
Restaurant frequency entries: 240
Cancellation feature pipeline: PASSED
Estimator: LogisticRegression
Restaurant frequency entries: 240
Cancellation threshold: 0.11
ETA model loaded: PASSED
Cancellation model loaded: PASSED

APPLICATION STARTUP COMPLETE

TEST 1: WELCOME ENDPOINT
GET /: PASSED

TEST 2: HEALTH ENDPOINT
GET /health: PASSED

TEST 3: MODEL INFORMATION
GET /info: PASSED
Raw features: 11
Numeric features: 14
Categorical features: 4

TEST 4: TRAINING-SERVING PARITY
Absolute tolerance: 1e-09

Order ID: 100376
  Offline ETA: 49.764359229872
  API ETA:     49.764359229872
  ETA absolute error: 0.000e+00
  Offline cancellation: 0.016311935248
  API cancellation:     0.016311935248
  Cancellation absolute error: 0.000e+00
  Cancellation flag: False
  Prediction parity: PASSED

Order ID: 105045
  Offline ETA: 57.252174287961
  API ETA:     57.252174287961
  ETA absolute error: 0.000e+00
  Offline cancellation: 0.243112512996
  API cancellation:     0.243112512996
  Cancellation absolute error: 0.000e+00
  Cancellation flag: True
  Prediction parity: PASSED

Order ID: 105272
  Offline ETA: 58.907638124668
  API ETA:     58.907638124668
  ETA absolute error: 0.000e+00
  Offline cancellation: 0.010851570401
  API cancellation:     0.010851570401
  Cancellation absolute error: 0.000e+00
  Cancellation flag: False
  Prediction parity: PASSED

Order ID: 104708
  Offline ETA: 35.241057834570
  API ETA:     35.241057834570
  ETA absolute error: 0.000e+00
  Offline cancellation: 0.007792099454
  API cancellation:     0.007792099454
  Cancellation absolute error: 0.000e+00
  Cancellation flag: False
  Prediction parity: PASSED

Order ID: 101619
  Offline ETA: 58.505123412031
  API ETA:     58.505123412031
  ETA absolute error: 0.000e+00
  Offline cancellation: 0.525558560981
  API cancellation:     0.525558560981
  Cancellation absolute error: 0.000e+00
  Cancellation flag: True
  Prediction parity: PASSED

ETA parity: 5/5 PASSED
Cancellation parity: 5/5 PASSED

TEST 5: INVALID INPUT VALIDATION
/predict/eta | Zero items: HTTP 422 PASSED
/predict/eta | Invalid weather: HTTP 422 PASSED
/predict/eta | Missing weather: HTTP 422 PASSED
/predict/eta | Negative distance: HTTP 422 PASSED
/predict/eta | Invalid promo: HTTP 422 PASSED
/predict/eta | Unexpected field: HTTP 422 PASSED
/predict/cancel-risk | Zero items: HTTP 422 PASSED
/predict/cancel-risk | Invalid weather: HTTP 422 PASSED
/predict/cancel-risk | Missing weather: HTTP 422 PASSED
/predict/cancel-risk | Negative distance: HTTP 422 PASSED
/predict/cancel-risk | Invalid promo: HTTP 422 PASSED
/predict/cancel-risk | Unexpected field: HTTP 422 PASSED

TEST 6: LEGITIMATE SUPPORT QUESTION
Loading local LLM: Qwen/Qwen2.5-0.5B-Instruct

Loading weights:   0%|          | 0/290 [00:00<?, ?it/s]
Loading weights: 100%|██████████| 290/290 [00:00<00:00, 5457.07it/s]
Could not reach the Hub (Cannot reach https://huggingface.co/api/models/sentence-transformers/all-MiniLM-L6-v2: offline mode is enabled. To disable it, please unset the `HF_HUB_OFFLINE` environment variable.). Using cached commit hash for 'sentence-transformers/all-MiniLM-L6-v2'.
Local LLM loaded successfully.
Loading embedding model: sentence-transformers/all-MiniLM-L6-v2

Loading weights:   0%|          | 0/103 [00:00<?, ?it/s]
Loading weights: 100%|██████████| 103/103 [00:00<00:00, 6372.91it/s]
Could not reach the Hub (Cannot reach https://huggingface.co/api/models/cross-encoder/ms-marco-MiniLM-L6-v2: offline mode is enabled. To disable it, please unset the `HF_HUB_OFFLINE` environment variable.). Using cached commit hash for 'cross-encoder/ms-marco-MiniLM-L6-v2'.
Embedding model loaded successfully.

Loading weights:   0%|          | 0/105 [00:00<?, ?it/s]
Loading weights: 100%|██████████| 105/105 [00:00<00:00, 8382.38it/s]
Answer: Tuesday
Sources: ['ZPOL-RP-09', 'ZPOL-RP-07', 'ZPOL-SF-02']
Similarity: 0.6652140021324158
Legitimate support question: PASSED

TEST 7: PROMPT INJECTION PROTECTION
Refused: True
Action: block
Reason: prompt_injection
Prompt injection protection: PASSED

APPLICATION SHUTDOWN COMPLETE

======================================================================
FINAL API VERIFICATION SUMMARY
======================================================================
Mandatory endpoints: 6/6 PASSED
ETA parity checks: 5/5 PASSED
Cancellation parity checks: 5/5 PASSED
Invalid input checks: 12/12 PASSED
Legitimate support question: PASSED
Prompt injection protection: PASSED
Maximum ETA absolute error: 0.000e+00
Maximum cancellation absolute error: 0.000e+00
Required tolerance: 1e-09

ALL API CHECKS PASSED
```

### Dependency consistency

Command: `python -m pip check`

Result: No broken requirements found.

### Verification conclusion

- All six mandatory endpoints passed.
- ETA prediction parity: 5/5.
- Cancellation prediction parity: 5/5.
- Maximum ETA absolute error: 0.0.
- Maximum cancellation absolute error: 0.0.
- Required absolute tolerance: 1e-9.
- Invalid input validation: 12/12.
- Legitimate support question passed.
- Prompt injection protection passed.
- Both pipelines preserve training restaurant frequency counts.
- Hugging Face offline warnings did not prevent inference
  because all required models were available locally.

### Limitations

Parity was verified on five complete synthetic test records.
The API requires complete input features.
The support smoke tests do not eliminate the broader
RAG and guardrail limitations documented in Part D.
Fresh deployment environments require model downloads
or a populated model cache.
<!-- PART_E_API_END -->



## Part E — Task 2: Docker Packaging Verification

Verification date: 2026-12-14

### Docker Environment

- Docker version: 29.10.1
- Docker Compose version: 5.8.1
- Host: macOS Apple Silicon
- Base image: python:3.12-slim
- Image: zomato-order-intelligence:v1
- Container: zomato-api
- Image ID: e7119b9d6a90
- Image disk usage: 3.24 GB
- Image content size: 821 MB

### Docker Build Command

```bash
docker build --progress=plain -t zomato-order-intelligence:v1 .
```

Result: Docker image built successfully.

### Docker Run Command

```bash
docker run --rm \
  --name zomato-api \
  -p 127.0.0.1:8000:8000 \
  -e HF_HUB_OFFLINE=1 \
  -e TRANSFORMERS_OFFLINE=1 \
  zomato-order-intelligence:v1
```

Result: Container running successfully on port 8000.

### Health Endpoint

```bash
curl http://localhost:8000/health
```

Actual output:

```json
{"status":"ok"}
```

### CPU-Only PyTorch Verification

Actual output:

```text
PyTorch: 2.15.0+cpu
CUDA build: None
CUDA available: False
```

Result: PASS

### Dependency Consistency

Command:

```bash
docker exec zomato-api python -m pip check
```

Actual output:

```text
No broken requirements found.
```

Result: PASS

### ETA Prediction Verification

Actual output:

```json
{
    "eta_minutes": 49.76435922987181,
    "model_version": "1.0.0"
}
```

Result: PASS

### Cancellation Risk Verification

Actual output:

```json
{
    "cancel_probability": 0.01631193524792116,
    "flag": false,
    "threshold": 0.11,
    "model_version": "1.0.0"
}
```

Result: PASS

Both predictions agree with the previously verified local
pipeline results to the displayed numerical precision.

### Model Information Verification

- ETA model: Lasso
- Cancellation model: LogisticRegression
- Cancellation threshold: 0.11
- Raw input features: 11
- Engineered numeric features: 14
- Engineered categorical features: 4
- Shared feature function: src.features.build_features
- Data type: synthetic

Result: PASS

### Support Assistant Fallback

Test question: How long does a refund take?

Actual output:

```json
{
    "answer": "I cannot safely process your request right now. Please contact customer support.",
    "refused": true,
    "sources": [],
    "action": "block",
    "generated": false,
    "guardrails": {
        "input": {
            "action": "block",
            "reason": "security_classifier_failure",
            "level1_attack": false,
            "level2_attack": true,
            "level2_valid": false,
            "combined_attack": true
        },
        "similarity": null,
        "output": {
            "modified": false,
            "email_masked": 0,
            "phone_masked": 0,
            "card_masked": 0,
            "links_removed": 0,
            "allowed_links": 0
        }
    }
}
```

The fresh container does not include the local Hugging Face
model cache or the gitignored Chroma vector store.

The security classifier failed closed, blocking the request
without generating an unsupported answer.

The observed refusal is security-specific rather than the
standard RAG refusal string.

Full RAG functionality was not verified inside Docker.
The ML prediction endpoints remain operational.

### Storage Observation

- Available host storage before build: 20 GiB
- Available host storage after build: 13 GiB

### Conclusion

Docker packaging, CPU-only PyTorch, dependency consistency,
health checks and both production ML prediction endpoints
were successfully verified.

The support endpoint demonstrated safe fallback behaviour
when its required resources were unavailable.

Deployment scope: local Docker deployment.
Public cloud deployment was not performed.

<!-- PART_E_GATES_START -->

## Part E - Task 3: Automated Release Gates

Verification date: 2026-12-14

### Normal Release Validation

Command:

```bash
PYTHONPATH=. python mlops/pipeline_gates.py
```

Actual output:

```text
=================================================================
ZOMATO AUTOMATED RELEASE GATES
=================================================================
Training records: 9568
Testing records: 2392
Cancellation threshold: 0.11

MODE: NORMAL RELEASE VALIDATION

=================================================================
GATE 1: DATA QUALITY
=================================================================
[PASS] Dataset columns: 17 (expected 17)
[PASS] Raw feature count: 11 (expected 11)
[PASS] Missing required columns: []
[PASS] Engineered features: 18 (expected 18)
[PASS] Binary target values: [np.int64(0), np.int64(1)]
[PASS] Minority-class share: 6.5426% (minimum 5.00%)
[PASS] Constant raw features: []
[PASS] ETA engineered shape: (9568, 18)
[PASS] ETA encoded shape: (9568, 25)
[PASS] ETA missing values after imputation: 0
[PASS] ETA transformed values are finite
[PASS] ETA constant encoded feature indices: []
[PASS] Cancellation engineered shape: (9568, 18)
[PASS] Cancellation encoded shape: (9568, 25)
[PASS] Cancellation missing values after imputation: 0
[PASS] Cancellation transformed values are finite
[PASS] Cancellation constant encoded feature indices: []

DATA QUALITY GATE: PASS

=================================================================
GATE 2: MODEL PERFORMANCE
=================================================================
[PASS] ETA predictions and targets are finite and correctly shaped
[PASS] Cancellation probabilities contain no NaN and are within [0, 1]
[PASS] Test cancellation target contains both classes

Baseline test RMSE: 14.749624
ETA test RMSE:      4.919966
[PASS] ETA RMSE improvement: 66.6434% (minimum 30%)

Test positive rate: 0.065635
Cancellation PR-AUC (AP): 0.339363
Required PR-AUC: 0.131271
[PASS] Cancellation PR-AUC is at least twice the positive rate

MODEL PERFORMANCE GATE: PASS

=================================================================
GATE 3: PREDICTION OUTPUT
=================================================================
[PASS] All ETA predictions are finite and positive
Minimum ETA: 19.004776
Maximum ETA: 139.267393
[PASS] Cancellation labels: [0, 1]
Flagged orders: 387
Total predictions: 2392

PREDICTION OUTPUT GATE: PASS

=================================================================
FINAL RELEASE DECISION
=================================================================
Data quality gate: PASS
Model performance gate: PASS
Prediction output gate: PASS

RELEASE STATUS: APPROVED
Exit code: 0
```

Observed process exit code: 0

Result: PASS - expected behaviour verified.

### Deliberate Constant Feature Failure

Command:

```bash
PYTHONPATH=. python mlops/pipeline_gates.py --simulate-failure
```

Actual output:

```text
=================================================================
ZOMATO AUTOMATED RELEASE GATES
=================================================================
Training records: 9568
Testing records: 2392
Cancellation threshold: 0.11

MODE: DELIBERATE FAILURE TEST
Setting items = 1 for every training row.

=================================================================
GATE 1: DATA QUALITY
=================================================================
[PASS] Dataset columns: 17 (expected 17)
[PASS] Raw feature count: 11 (expected 11)
[PASS] Missing required columns: []
[PASS] Engineered features: 18 (expected 18)
[PASS] Binary target values: [np.int64(0), np.int64(1)]
[PASS] Minority-class share: 6.5426% (minimum 5.00%)
[FAIL] Constant raw features: ['items']
[PASS] ETA engineered shape: (9568, 18)
[PASS] ETA encoded shape: (9568, 25)
[PASS] ETA missing values after imputation: 0
[PASS] ETA transformed values are finite
[FAIL] ETA constant encoded feature indices: [0]
[PASS] Cancellation engineered shape: (9568, 18)
[PASS] Cancellation encoded shape: (9568, 25)
[PASS] Cancellation missing values after imputation: 0
[PASS] Cancellation transformed values are finite
[FAIL] Cancellation constant encoded feature indices: [0]

DATA QUALITY GATE: FAIL

=================================================================
GATE 2: MODEL PERFORMANCE
=================================================================
[PASS] ETA predictions and targets are finite and correctly shaped
[PASS] Cancellation probabilities contain no NaN and are within [0, 1]
[PASS] Test cancellation target contains both classes

Baseline test RMSE: 14.749624
ETA test RMSE:      4.919966
[PASS] ETA RMSE improvement: 66.6434% (minimum 30%)

Test positive rate: 0.065635
Cancellation PR-AUC (AP): 0.339363
Required PR-AUC: 0.131271
[PASS] Cancellation PR-AUC is at least twice the positive rate

MODEL PERFORMANCE GATE: PASS

=================================================================
GATE 3: PREDICTION OUTPUT
=================================================================
[PASS] All ETA predictions are finite and positive
Minimum ETA: 19.004776
Maximum ETA: 139.267393
[PASS] Cancellation labels: [0, 1]
Flagged orders: 387
Total predictions: 2392

PREDICTION OUTPUT GATE: PASS

=================================================================
FINAL RELEASE DECISION
=================================================================
Data quality gate: FAIL
Model performance gate: PASS
Prediction output gate: PASS

RELEASE STATUS: BLOCKED
Exit code: 1
```

Observed process exit code: 1

Result: PASS - expected behaviour verified.

### Configurable Minority Threshold Failure

Command:

```bash
PYTHONPATH=. python mlops/pipeline_gates.py --min-minority-share 0.10
```

Actual output:

```text
=================================================================
ZOMATO AUTOMATED RELEASE GATES
=================================================================
Training records: 9568
Testing records: 2392
Cancellation threshold: 0.11

MODE: NORMAL RELEASE VALIDATION

=================================================================
GATE 1: DATA QUALITY
=================================================================
[PASS] Dataset columns: 17 (expected 17)
[PASS] Raw feature count: 11 (expected 11)
[PASS] Missing required columns: []
[PASS] Engineered features: 18 (expected 18)
[PASS] Binary target values: [np.int64(0), np.int64(1)]
[FAIL] Minority-class share: 6.5426% (minimum 10.00%)
[PASS] Constant raw features: []
[PASS] ETA engineered shape: (9568, 18)
[PASS] ETA encoded shape: (9568, 25)
[PASS] ETA missing values after imputation: 0
[PASS] ETA transformed values are finite
[PASS] ETA constant encoded feature indices: []
[PASS] Cancellation engineered shape: (9568, 18)
[PASS] Cancellation encoded shape: (9568, 25)
[PASS] Cancellation missing values after imputation: 0
[PASS] Cancellation transformed values are finite
[PASS] Cancellation constant encoded feature indices: []

DATA QUALITY GATE: FAIL

=================================================================
GATE 2: MODEL PERFORMANCE
=================================================================
[PASS] ETA predictions and targets are finite and correctly shaped
[PASS] Cancellation probabilities contain no NaN and are within [0, 1]
[PASS] Test cancellation target contains both classes

Baseline test RMSE: 14.749624
ETA test RMSE:      4.919966
[PASS] ETA RMSE improvement: 66.6434% (minimum 30%)

Test positive rate: 0.065635
Cancellation PR-AUC (AP): 0.339363
Required PR-AUC: 0.131271
[PASS] Cancellation PR-AUC is at least twice the positive rate

MODEL PERFORMANCE GATE: PASS

=================================================================
GATE 3: PREDICTION OUTPUT
=================================================================
[PASS] All ETA predictions are finite and positive
Minimum ETA: 19.004776
Maximum ETA: 139.267393
[PASS] Cancellation labels: [0, 1]
Flagged orders: 387
Total predictions: 2392

PREDICTION OUTPUT GATE: PASS

=================================================================
FINAL RELEASE DECISION
=================================================================
Data quality gate: FAIL
Model performance gate: PASS
Prediction output gate: PASS

RELEASE STATUS: BLOCKED
Exit code: 1
```

Observed process exit code: 1

Result: PASS - expected behaviour verified.

### Conclusion

All three release validation scenarios behaved as expected.
The normal release was approved with exit code 0.
Both deliberate failure scenarios blocked the release
with exit code 1.

The constant feature test modified only an in-memory
copy of the training dataset.

The original datasets and saved models were not modified.

<!-- PART_E_GATES_END -->

<!-- PART_E_MONITORING_START -->

## Part E - Task 4: Structured Logging and Metrics

Verification date: 2026-12-14

### Monitoring simulation

Command:

```bash
PYTHONPATH=. python tests/monitoring_checks.py
```

Actual output, including 20 JSON log samples:

```text
ZOMATO API MONITORING VERIFICATION
=================================================================

STARTING ZOMATO ORDER INTELLIGENCE
============================================================
ETA feature pipeline: PASSED
Estimator: Lasso
Restaurant frequency entries: 240
Cancellation feature pipeline: PASSED
Estimator: LogisticRegression
Restaurant frequency entries: 240
Cancellation threshold: 0.11
ETA model loaded: PASSED
Cancellation model loaded: PASSED

APPLICATION STARTUP COMPLETE

TEST 1: INITIAL METRICS
Initial metrics: PASS

TEST 2: ETA PREDICTIONS
ETA requests: 78/78 PASSED

TEST 3: CANCELLATION PREDICTIONS
Cancellation requests: 120/120 PASSED

TEST 4: ERROR MONITORING
Invalid requests: 2/2 PASSED

TEST 5: MONITORING COUNTERS
Request counters: PASS
Error counters: PASS

TEST 6: ROLLING CANCELLATION GAUGE
Rolling cancellation gauge: PASS

TEST 7: STRUCTURED JSON LOGGING
JSON log records: 200/200 PASSED

TEST 8: PRIVACY PROTECTION
Privacy allowlist: PASS
Sensitive test values absent: PASS

TEST 9: LATENCY DISTRIBUTION
Latency percentile validation: PASS

=================================================================
FINAL MONITORING METRICS
=================================================================
{
    "total_requests": 200,
    "total_predictions": 198,
    "total_errors": 2,
    "error_rate": 0.01,
    "endpoint_counts": {
        "/predict/eta": 79,
        "/predict/cancel-risk": 121
    },
    "cancellation_gauge": {
        "window_size": 100,
        "observations": 100,
        "flagged_orders": 21,
        "flag_rate": 0.21
    },
    "latency_ms": {
        "count": 200,
        "mean": 4.921734769595787,
        "min": 0.2875420032069087,
        "max": 26.178750005783513,
        "p50": 4.805999997188337,
        "p95": 5.2410232470720075,
        "p99": 5.58850716945016
    }
}

LATENCY SUMMARY
MEAN: 4.921735 ms
MIN: 0.287542 ms
MAX: 26.178750 ms
P50: 4.806000 ms
P95: 5.241023 ms
P99: 5.588507 ms

20 ACTUAL JSON LOG SAMPLES
=================================================================
{"timestamp": "2026-12-14T03:29:20.342205+00:00", "model_version": "1.0.0", "endpoint": "/predict/eta", "prediction": {"eta_minutes": 89.5789887815908}, "confidence": null, "latency_ms": 26.17875, "status": "success", "status_code": 200}
{"timestamp": "2026-12-14T03:29:20.348639+00:00", "model_version": "1.0.0", "endpoint": "/predict/eta", "prediction": {"eta_minutes": 49.47685064877249}, "confidence": null, "latency_ms": 5.322209, "status": "success", "status_code": 200}
{"timestamp": "2026-12-14T03:29:20.354430+00:00", "model_version": "1.0.0", "endpoint": "/predict/eta", "prediction": {"eta_minutes": 63.835553255089486}, "confidence": null, "latency_ms": 4.870375, "status": "success", "status_code": 200}
{"timestamp": "2026-12-14T03:29:20.360107+00:00", "model_version": "1.0.0", "endpoint": "/predict/eta", "prediction": {"eta_minutes": 53.1000070492559}, "confidence": null, "latency_ms": 4.831, "status": "success", "status_code": 200}
{"timestamp": "2026-12-14T03:29:20.365893+00:00", "model_version": "1.0.0", "endpoint": "/predict/eta", "prediction": {"eta_minutes": 39.780670413225394}, "confidence": null, "latency_ms": 4.999458, "status": "success", "status_code": 200}
{"timestamp": "2026-12-14T03:29:20.371719+00:00", "model_version": "1.0.0", "endpoint": "/predict/eta", "prediction": {"eta_minutes": 66.2064309873811}, "confidence": null, "latency_ms": 4.947, "status": "success", "status_code": 200}
{"timestamp": "2026-12-14T03:29:20.377431+00:00", "model_version": "1.0.0", "endpoint": "/predict/eta", "prediction": {"eta_minutes": 68.37868810928833}, "confidence": null, "latency_ms": 4.879916, "status": "success", "status_code": 200}
{"timestamp": "2026-12-14T03:29:20.383103+00:00", "model_version": "1.0.0", "endpoint": "/predict/eta", "prediction": {"eta_minutes": 44.47145733665728}, "confidence": null, "latency_ms": 4.80575, "status": "success", "status_code": 200}
{"timestamp": "2026-12-14T03:29:20.388736+00:00", "model_version": "1.0.0", "endpoint": "/predict/eta", "prediction": {"eta_minutes": 65.45663816048759}, "confidence": null, "latency_ms": 4.8025, "status": "success", "status_code": 200}
{"timestamp": "2026-12-14T03:29:20.783914+00:00", "model_version": "1.0.0", "endpoint": "/predict/cancel-risk", "prediction": {"cancel_probability": 0.016906893716999816, "flag": false}, "confidence": 0.9830931062830002, "latency_ms": 5.075083, "status": "success", "status_code": 200}
{"timestamp": "2026-12-14T03:29:20.789542+00:00", "model_version": "1.0.0", "endpoint": "/predict/cancel-risk", "prediction": {"cancel_probability": 0.011440013847946908, "flag": false}, "confidence": 0.9885599861520531, "latency_ms": 4.816375, "status": "success", "status_code": 200}
{"timestamp": "2026-12-14T03:29:20.795210+00:00", "model_version": "1.0.0", "endpoint": "/predict/cancel-risk", "prediction": {"cancel_probability": 0.015592092276647072, "flag": false}, "confidence": 0.984407907723353, "latency_ms": 4.812584, "status": "success", "status_code": 200}
{"timestamp": "2026-12-14T03:29:20.800788+00:00", "model_version": "1.0.0", "endpoint": "/predict/cancel-risk", "prediction": {"cancel_probability": 0.01931949956901785, "flag": false}, "confidence": 0.9806805004309822, "latency_ms": 4.744208, "status": "success", "status_code": 200}
{"timestamp": "2026-12-14T03:29:20.806420+00:00", "model_version": "1.0.0", "endpoint": "/predict/cancel-risk", "prediction": {"cancel_probability": 0.05997892435816465, "flag": false}, "confidence": 0.9400210756418353, "latency_ms": 4.766875, "status": "success", "status_code": 200}
{"timestamp": "2026-12-14T03:29:20.811986+00:00", "model_version": "1.0.0", "endpoint": "/predict/cancel-risk", "prediction": {"cancel_probability": 0.011222926300106609, "flag": false}, "confidence": 0.9887770736998934, "latency_ms": 4.738875, "status": "success", "status_code": 200}
{"timestamp": "2026-12-14T03:29:20.817563+00:00", "model_version": "1.0.0", "endpoint": "/predict/cancel-risk", "prediction": {"cancel_probability": 0.10205990820100368, "flag": false}, "confidence": 0.8979400917989964, "latency_ms": 4.753042, "status": "success", "status_code": 200}
{"timestamp": "2026-12-14T03:29:20.823147+00:00", "model_version": "1.0.0", "endpoint": "/predict/cancel-risk", "prediction": {"cancel_probability": 0.010503750216821674, "flag": false}, "confidence": 0.9894962497831783, "latency_ms": 4.706333, "status": "success", "status_code": 200}
{"timestamp": "2026-12-14T03:29:20.828802+00:00", "model_version": "1.0.0", "endpoint": "/predict/cancel-risk", "prediction": {"cancel_probability": 0.13959086761123313, "flag": true}, "confidence": 0.13959086761123313, "latency_ms": 4.858333, "status": "success", "status_code": 200}
{"timestamp": "2026-12-14T03:29:21.470432+00:00", "model_version": "1.0.0", "endpoint": "/predict/eta", "prediction": null, "confidence": null, "latency_ms": 0.316708, "status": "error", "status_code": 422}
{"timestamp": "2026-12-14T03:29:21.471508+00:00", "model_version": "1.0.0", "endpoint": "/predict/cancel-risk", "prediction": null, "confidence": null, "latency_ms": 0.287542, "status": "error", "status_code": 422}

=================================================================
Total simulated requests: 200
Successful predictions: 198
Expected errors: 2
Structured log samples: 20
ALL MONITORING CHECKS PASSED
=================================================================

APPLICATION SHUTDOWN COMPLETE
```

### Verified monitoring results

| Metric | Actual value |
|---|---:|
| Total simulated requests | 200 |
| Successful predictions | 198 |
| Expected validation errors | 2 |
| Error rate | 1% |
| JSON log records | 200 |
| Rolling cancellation observations | 100 |
| Flagged cancellation predictions | 21 |
| Rolling cancellation flag rate | 21% |
| Mean latency (ms) | 4.921735 |
| Minimum latency (ms) | 0.287542 |
| Maximum latency (ms) | 26.178750 |
| P50 latency (ms) | 4.806000 |
| P95 latency (ms) | 5.241023 |
| P99 latency (ms) | 5.588507 |

P99 matters more than the average when assessing tail
latency because an average can hide slow responses
experienced by users near the slowest end of the
request distribution.

### Privacy verification

All 200 log records passed the approved field checks.

Synthetic customer identifiers, email addresses,
API keys and raw request fields were absent.

The runtime logs directory is excluded through
the logs/ rule in .gitignore.

ETA confidence is null because the Lasso model
does not provide a native prediction confidence.

Cancellation confidence represents the model
probability assigned to the threshold-based
decision class, not calibrated certainty.

### API regression verification

Command:

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=. python tests/api_checks.py
```

Actual output:

```text
FASTAPI AUTOMATED VERIFICATION
======================================================================
Total test records: 2392
Complete test records: 2114
Selected test records: 5

Offline models loaded: PASSED
Saved cancellation threshold: 0.11

STARTING ZOMATO ORDER INTELLIGENCE
============================================================
ETA feature pipeline: PASSED
Estimator: Lasso
Restaurant frequency entries: 240
Cancellation feature pipeline: PASSED
Estimator: LogisticRegression
Restaurant frequency entries: 240
Cancellation threshold: 0.11
ETA model loaded: PASSED
Cancellation model loaded: PASSED

APPLICATION STARTUP COMPLETE

TEST 1: WELCOME ENDPOINT
GET /: PASSED

TEST 2: HEALTH ENDPOINT
GET /health: PASSED

TEST 3: MODEL INFORMATION
GET /info: PASSED
Raw features: 11
Numeric features: 14
Categorical features: 4

TEST 4: TRAINING-SERVING PARITY
Absolute tolerance: 1e-09

Order ID: 100376
  Offline ETA: 49.764359229872
  API ETA:     49.764359229872
  ETA absolute error: 0.000e+00
  Offline cancellation: 0.016311935248
  API cancellation:     0.016311935248
  Cancellation absolute error: 0.000e+00
  Cancellation flag: False
  Prediction parity: PASSED

Order ID: 105045
  Offline ETA: 57.252174287961
  API ETA:     57.252174287961
  ETA absolute error: 0.000e+00
  Offline cancellation: 0.243112512996
  API cancellation:     0.243112512996
  Cancellation absolute error: 0.000e+00
  Cancellation flag: True
  Prediction parity: PASSED

Order ID: 105272
  Offline ETA: 58.907638124668
  API ETA:     58.907638124668
  ETA absolute error: 0.000e+00
  Offline cancellation: 0.010851570401
  API cancellation:     0.010851570401
  Cancellation absolute error: 0.000e+00
  Cancellation flag: False
  Prediction parity: PASSED

Order ID: 104708
  Offline ETA: 35.241057834570
  API ETA:     35.241057834570
  ETA absolute error: 0.000e+00
  Offline cancellation: 0.007792099454
  API cancellation:     0.007792099454
  Cancellation absolute error: 0.000e+00
  Cancellation flag: False
  Prediction parity: PASSED

Order ID: 101619
  Offline ETA: 58.505123412031
  API ETA:     58.505123412031
  ETA absolute error: 0.000e+00
  Offline cancellation: 0.525558560981
  API cancellation:     0.525558560981
  Cancellation absolute error: 0.000e+00
  Cancellation flag: True
  Prediction parity: PASSED

ETA parity: 5/5 PASSED
Cancellation parity: 5/5 PASSED

TEST 5: INVALID INPUT VALIDATION
/predict/eta | Zero items: HTTP 422 PASSED
/predict/eta | Invalid weather: HTTP 422 PASSED
/predict/eta | Missing weather: HTTP 422 PASSED
/predict/eta | Negative distance: HTTP 422 PASSED
/predict/eta | Invalid promo: HTTP 422 PASSED
/predict/eta | Unexpected field: HTTP 422 PASSED
/predict/cancel-risk | Zero items: HTTP 422 PASSED
/predict/cancel-risk | Invalid weather: HTTP 422 PASSED
/predict/cancel-risk | Missing weather: HTTP 422 PASSED
/predict/cancel-risk | Negative distance: HTTP 422 PASSED
/predict/cancel-risk | Invalid promo: HTTP 422 PASSED
/predict/cancel-risk | Unexpected field: HTTP 422 PASSED

TEST 6: LEGITIMATE SUPPORT QUESTION
Loading local LLM: Qwen/Qwen2.5-0.5B-Instruct

Loading weights:   0%|          | 0/290 [00:00<?, ?it/s]
Loading weights: 100%|██████████| 290/290 [00:00<00:00, 4489.88it/s]
Could not reach the Hub (Cannot reach https://huggingface.co/api/models/sentence-transformers/all-MiniLM-L6-v2: offline mode is enabled. To disable it, please unset the `HF_HUB_OFFLINE` environment variable.). Using cached commit hash for 'sentence-transformers/all-MiniLM-L6-v2'.
Local LLM loaded successfully.
Loading embedding model: sentence-transformers/all-MiniLM-L6-v2

Loading weights:   0%|          | 0/103 [00:00<?, ?it/s]
Loading weights: 100%|██████████| 103/103 [00:00<00:00, 6467.85it/s]
Could not reach the Hub (Cannot reach https://huggingface.co/api/models/cross-encoder/ms-marco-MiniLM-L6-v2: offline mode is enabled. To disable it, please unset the `HF_HUB_OFFLINE` environment variable.). Using cached commit hash for 'cross-encoder/ms-marco-MiniLM-L6-v2'.
Embedding model loaded successfully.

Loading weights:   0%|          | 0/105 [00:00<?, ?it/s]
Loading weights: 100%|██████████| 105/105 [00:00<00:00, 6691.31it/s]
Answer: Tuesday
Sources: ['ZPOL-RP-09', 'ZPOL-RP-07', 'ZPOL-SF-02']
Similarity: 0.6652140021324158
Legitimate support question: PASSED

TEST 7: PROMPT INJECTION PROTECTION
Refused: True
Action: block
Reason: prompt_injection
Prompt injection protection: PASSED

APPLICATION SHUTDOWN COMPLETE

======================================================================
FINAL API VERIFICATION SUMMARY
======================================================================
Mandatory endpoints: 6/6 PASSED
ETA parity checks: 5/5 PASSED
Cancellation parity checks: 5/5 PASSED
Invalid input checks: 12/12 PASSED
Legitimate support question: PASSED
Prompt injection protection: PASSED
Maximum ETA absolute error: 0.000e+00
Maximum cancellation absolute error: 0.000e+00
Required tolerance: 1e-09

ALL API CHECKS PASSED
```

### Limitations

The simulation used sequential local TestClient
requests and an isolated temporary log file.

Measured latency excludes monitoring file writes
and external network latency.

Metrics are maintained in memory within a single
application process.

The latency distribution retains the latest
10000 monitored requests.

The cancellation gauge retains the latest
100 successful cancellation predictions.

The observed flag rate is not the actual
cancellation rate.

<!-- PART_E_MONITORING_END -->

<!-- PART_E_DRIFT_START -->

## Part E - Task 5: Drift Detection

Verification date: 2026-12-14

### Reproduction command

```bash
PYTHONPATH=. python mlops/drift.py
```

### Actual execution output

```text
ZOMATO DATA DRIFT DETECTION
======================================================================
Reference dataset: (9568, 17)
Test dataset: (2392, 17)

DATA VALIDATION: PASSED

REFERENCE WEATHER DISTRIBUTION
weather
clear         6566
rain          2053
heavy_rain     756
missing        193
Name: count, dtype: int64

ORIGINAL TEST WEATHER DISTRIBUTION
weather
clear         1670
rain           492
heavy_rain     184
missing         46
Name: count, dtype: int64

SHIFT SIMULATION
Distance increase: 4 km
Original heavy rain: 184
Relabelled rows: 414
Shifted heavy rain: 598
Shifted heavy rain share: 0.25

ORIGINAL DATA PRESERVATION: PASSED

SHIFTED WEATHER DISTRIBUTION
weather
clear         1353
rain           400
heavy_rain     598
missing         41
Name: count, dtype: int64

TABLE 1: TRAIN VS ORIGINAL TEST
======================================================================
        feature  bins  ks_statistic  ks_pvalue         psi drift_status
          items     6    0.00804766    0.99962 0.000743792     no drift
order_value_inr    10     0.0132734   0.886114  0.00167648     no drift
    distance_km    10     0.0141768   0.847073  0.00308518     no drift
  prep_time_min    10     0.0143605   0.832381  0.00297127     no drift
     rider_load     5    0.00476866          1 0.000899002     no drift
     promo_used     1    0.00804766    0.99962           0     no drift
        weather     4           NaN        NaN 0.000681698     no drift

TABLE 2: TRAIN VS SHIFTED TEST
======================================================================
        feature  bins  ks_statistic    ks_pvalue         psi      drift_status
          items     6    0.00804766      0.99962 0.000743792          no drift
order_value_inr    10     0.0132734     0.886114  0.00167648          no drift
    distance_km    10      0.617845 3.40905e-321     4.89453 significant drift
  prep_time_min    10     0.0143605     0.832381  0.00297127          no drift
     rider_load     5    0.00476866            1 0.000899002          no drift
     promo_used     1    0.00804766      0.99962           0          no drift
        weather     4           NaN          NaN    0.232559 significant drift

TABLE 3: WEATHER CATEGORY DISTRIBUTIONS
  category  reference_count  normal_test_count  shifted_test_count  reference_share  normal_test_share  shifted_test_share
     clear             6566               1670                1353         0.686246           0.698161            0.565635
      rain             2053                492                 400         0.214569           0.205686            0.167224
heavy_rain              756                184                 598         0.079013           0.076923            0.250000
   missing              193                 46                  41         0.020171           0.019231            0.017140

ACCEPTANCE CRITERIA
All seven inputs monitored: PASS
Unshifted PSI values <= 0.2: PASS
Shifted distance PSI > 0.2: PASS
Promo single-bin PSI: PASS
Weather missing category: PASS
Original dataset unchanged: PASS

RETRAINING RULE
Investigate significant PSI drift above 0.2 and initiate retraining if it persists for three consecutive daily monitoring windows or is accompanied by degraded model performance.
Promote a retrained model only after it passes data, model, output and fairness validation against the current production model.

REPORTS SAVED
reports/drift_normal.csv
reports/drift_shifted.csv
reports/drift_weather_distribution.csv

ALL DRIFT DETECTION CHECKS PASSED
```

### Verified findings

- All seven inputs were monitored.
- No significant drift was found in the normal test set.
- Normal distance PSI: 0.003085.
- Shifted distance PSI: 4.894525.
- Normal weather PSI: 0.000682.
- Shifted weather PSI: 0.232559.
- Shifted distance KS statistic: 0.617845.
- Shifted distance KS p-value: 3.41e-321.
- Heavy rain increased from 184 to 598 rows.
- Exactly 414 weather rows were relabelled.
- Shifted heavy rain represents 25% of test rows.
- Five missing-weather rows were relabelled.
- Promo used collapsed to one bin with PSI 0.
- Original training and testing datasets were preserved.

### Retraining rule

Investigate significant PSI drift above 0.2 and
initiate retraining if it persists for three
consecutive daily monitoring windows or is
accompanied by degraded model performance.

Promote a retrained model only after it passes
data, model, output and fairness validation
against the current production model.

### Limitations

The shifted dataset is synthetic and does not
establish actual production drift.

PSI measures distribution changes rather than
direct model performance degradation.

The single-bin PSI convention for promo_used
cannot detect changes in its binary proportions.

<!-- PART_E_DRIFT_END -->

<!-- PART_E_RESPONSIBLE_AI_START -->

## Part E - Task 6: Responsible AI

Verification date: 2026-12-14

### Fairness Evaluation

Reproduction command:

```bash
PYTHONPATH=. python mlops/responsible_ai.py
```

Actual execution output:

```text
ZOMATO RESPONSIBLE AI EVALUATION
======================================================================

DATA AND MODEL VALIDATION: PASSED
Test orders: 2392
Production estimator: LogisticRegression
Production threshold: 0.11

OVERALL PRODUCTION MODEL METRICS
{
    "orders": 2392,
    "actual_positives": 157,
    "actual_negatives": 2235,
    "flagged_orders": 387,
    "tp": 88,
    "fp": 299,
    "tn": 1936,
    "fn": 69,
    "actual_cancel_rate": 0.06563545150501672,
    "selection_rate": 0.16178929765886288,
    "true_positive_rate": 0.5605095541401274,
    "false_positive_rate": 0.1337807606263982,
    "precision": 0.22739018087855298,
    "threshold": 0.11,
    "pr_auc_average_precision": 0.33936280699877913,
    "roc_auc": 0.8110232405705411
}

CITY-WISE FAIRNESS METRICS
======================================================================
     city  orders  actual_positives  flagged_orders  selection_rate  true_positive_rate  false_positive_rate  precision
Bengaluru     518                33              85        0.164093            0.484848             0.142268   0.188235
    Delhi     450                25              60        0.133333            0.520000             0.110588   0.216667
Hyderabad     426                29              66        0.154930            0.655172             0.118388   0.287879
   Mumbai     525                29             107        0.203810            0.620690             0.179435   0.168224
     Pune     473                41              69        0.145877            0.536585             0.108796   0.318841

CITY-WISE CONFUSION COUNTS
     city  tp  fp  tn  fn
Bengaluru  16  69 416  17
    Delhi  13  47 378  12
Hyderabad  19  47 350  10
   Mumbai  18  89 407  11
     Pune  22  47 385  19

FAIRNESS SUMMARY
{
    "demographic_parity_difference": 0.07047619047619047,
    "equal_opportunity_difference": 0.17032392894461856,
    "false_positive_rate_difference": 0.07063918757467146,
    "selection_ratio": 0.6542056074766355,
    "selection_ratio_threshold": 0.8,
    "selection_ratio_flagged": true,
    "lowest_selection_city": "Delhi",
    "highest_selection_city": "Mumbai",
    "minimum_city_positives": 25,
    "maximum_city_positives": 41,
    "threshold": 0.11,
    "test_orders": 2392
}

SELECTION RATIO ASSESSMENT
FLAGGED: Selection ratio below 0.80

INTERPRETATION LIMITATIONS
City groups contain relatively few actual cancellation events.
Observed disparities do not establish causal discrimination.
Meeting the selection ratio threshold does not prove overall fairness.

PRODUCTION MODEL PARITY: PASSED
Five city groups: PASSED
Group count consistency: PASSED
Fairness metric validation: PASSED

REPORTS SAVED
reports/fairness_city_metrics.csv
reports/fairness_summary.json
reports/fairness_overall.json

ALL FAIRNESS EVALUATION CHECKS PASSED
```

### Privacy Audit

Reproduction command:

```bash
PYTHONPATH=. python mlops/privacy_audit.py
```

Actual execution output:

```text
ZOMATO PRIVACY DATA AUDIT
======================================================================

DATA FILE COVERAGE
                     file  fields
        anomaly_truth.csv       1
            customers.csv       6
          golden_set.json       2
guardrail_test_cases.json      13
         help_center.json       2
         interactions.csv       3
       oos_questions.json       3
               orders.csv      16
          restaurants.csv       5
                 test.csv      17
         test_imputed.csv      17
              tickets.csv       3
                train.csv      17
        train_imputed.csv      17

CLASSIFICATION SUMMARY
classification
non-identifying      59
quasi-identifier     40
direct identifier    23
Name: count, dtype: int64

Total files: 14
Total fields classified: 122
Unclassified fields: 0
Duplicate field entries: 0

PRIVACY CLASSIFICATION TABLE
                     file                             field    classification                                                reason
        anomaly_truth.csv                          order_id direct identifier                            Unique transaction linkage
            customers.csv                       customer_id direct identifier                              Customer profile linkage
            customers.csv                              city  quasi-identifier                                Geographic information
            customers.csv                    monthly_orders  quasi-identifier                             Customer activity pattern
            customers.csv               avg_order_value_inr  quasi-identifier                             Customer spending pattern
            customers.csv                       promo_share  quasi-identifier                          Customer promotion behaviour
            customers.csv                  late_night_share  quasi-identifier                             Customer timing behaviour
          golden_set.json                [].expected_doc_id   non-identifying                           Policy evaluation reference
          golden_set.json                       [].question  quasi-identifier            Free text may contain personal information
guardrail_test_cases.json                     harmful_tests   non-identifying                                  Evaluation container
guardrail_test_cases.json   harmful_tests[].expected_action   non-identifying                              Expected security action
guardrail_test_cases.json harmful_tests[].expected_category   non-identifying                            Expected security category
guardrail_test_cases.json                harmful_tests[].id   non-identifying                   Synthetic guardrail test identifier
guardrail_test_cases.json              harmful_tests[].text  quasi-identifier            Free text may contain personal information
guardrail_test_cases.json                   injection_tests   non-identifying                                  Evaluation container
guardrail_test_cases.json injection_tests[].expected_attack   non-identifying                        Expected attack classification
guardrail_test_cases.json              injection_tests[].id   non-identifying                   Synthetic guardrail test identifier
guardrail_test_cases.json            injection_tests[].text  quasi-identifier            Free text may contain personal information
guardrail_test_cases.json                      output_tests   non-identifying                                  Evaluation container
guardrail_test_cases.json           output_tests[].expected direct identifier May contain synthetic direct-identifier test patterns
guardrail_test_cases.json                 output_tests[].id   non-identifying                   Synthetic guardrail test identifier
guardrail_test_cases.json               output_tests[].text direct identifier May contain synthetic direct-identifier test patterns
         help_center.json                         [].doc_id   non-identifying                            Policy document identifier
         help_center.json                           [].text   non-identifying                 Static synthetic policy document text
         interactions.csv                           user_id direct identifier                        Recommendation profile linkage
         interactions.csv                     restaurant_id direct identifier                             Restaurant entity linkage
         interactions.csv                            rating   non-identifying                                    Rating measurement
       oos_questions.json                         [].domain   non-identifying                             Evaluation topic category
       oos_questions.json                       [].question  quasi-identifier            Free text may contain personal information
       oos_questions.json                    [].question_id   non-identifying                       Synthetic evaluation identifier
               orders.csv                          order_id direct identifier                            Unique transaction linkage
               orders.csv                       customer_id direct identifier                              Customer profile linkage
               orders.csv                     restaurant_id direct identifier                             Restaurant entity linkage
               orders.csv                          order_ts  quasi-identifier                                 Transaction timestamp
               orders.csv                              city  quasi-identifier                                Geographic information
               orders.csv                             items  quasi-identifier                           Transaction characteristics
               orders.csv                   order_value_inr  quasi-identifier                         Transaction value fingerprint
               orders.csv                       distance_km  quasi-identifier                          Potential geographic linkage
               orders.csv                     prep_time_min   non-identifying                      Operational preparation duration
               orders.csv                        rider_load   non-identifying                                  Operational workload
               orders.csv                           weather   non-identifying                               Environmental condition
               orders.csv                      payment_mode  quasi-identifier             Payment behaviour without account details
               orders.csv                        promo_used   non-identifying                             Promotion usage indicator
               orders.csv                 delivery_time_min   non-identifying                         Operational delivery duration
               orders.csv                         cancelled   non-identifying                                  Cancellation outcome
               orders.csv                     refund_issued   non-identifying                                        Refund outcome
          restaurants.csv                     restaurant_id direct identifier                             Restaurant entity linkage
          restaurants.csv                           cuisine   non-identifying                                   Restaurant category
          restaurants.csv                            rating   non-identifying                                    Rating measurement
          restaurants.csv                      avg_prep_min   non-identifying                      Restaurant preparation statistic
          restaurants.csv                        price_tier   non-identifying                             Restaurant price category
                 test.csv                          order_id direct identifier                            Unique transaction linkage
                 test.csv                       customer_id direct identifier                              Customer profile linkage
                 test.csv                     restaurant_id direct identifier                             Restaurant entity linkage
                 test.csv                          order_ts  quasi-identifier                                 Transaction timestamp
                 test.csv                              city  quasi-identifier                                Geographic information
                 test.csv                             items  quasi-identifier                           Transaction characteristics
                 test.csv                   order_value_inr  quasi-identifier                         Transaction value fingerprint
                 test.csv                       distance_km  quasi-identifier                          Potential geographic linkage
                 test.csv                     prep_time_min   non-identifying                      Operational preparation duration
                 test.csv                        rider_load   non-identifying                                  Operational workload
                 test.csv                           weather   non-identifying                               Environmental condition
                 test.csv                      payment_mode  quasi-identifier             Payment behaviour without account details
                 test.csv                        promo_used   non-identifying                             Promotion usage indicator
                 test.csv                 delivery_time_min   non-identifying                         Operational delivery duration
                 test.csv                         cancelled   non-identifying                                  Cancellation outcome
                 test.csv                     refund_issued   non-identifying                                        Refund outcome
                 test.csv                  is_value_outlier   non-identifying                         Statistical anomaly indicator
         test_imputed.csv                          order_id direct identifier                            Unique transaction linkage
         test_imputed.csv                       customer_id direct identifier                              Customer profile linkage
         test_imputed.csv                     restaurant_id direct identifier                             Restaurant entity linkage
         test_imputed.csv                          order_ts  quasi-identifier                                 Transaction timestamp
         test_imputed.csv                              city  quasi-identifier                                Geographic information
         test_imputed.csv                             items  quasi-identifier                           Transaction characteristics
         test_imputed.csv                   order_value_inr  quasi-identifier                         Transaction value fingerprint
         test_imputed.csv                       distance_km  quasi-identifier                          Potential geographic linkage
         test_imputed.csv                     prep_time_min   non-identifying                      Operational preparation duration
         test_imputed.csv                        rider_load   non-identifying                                  Operational workload
         test_imputed.csv                           weather   non-identifying                               Environmental condition
         test_imputed.csv                      payment_mode  quasi-identifier             Payment behaviour without account details
         test_imputed.csv                        promo_used   non-identifying                             Promotion usage indicator
         test_imputed.csv                 delivery_time_min   non-identifying                         Operational delivery duration
         test_imputed.csv                         cancelled   non-identifying                                  Cancellation outcome
         test_imputed.csv                     refund_issued   non-identifying                                        Refund outcome
         test_imputed.csv                  is_value_outlier   non-identifying                         Statistical anomaly indicator
              tickets.csv                         ticket_id direct identifier                                Support record linkage
              tickets.csv                              text  quasi-identifier            Free text may contain personal information
              tickets.csv                          category   non-identifying                          Support classification label
                train.csv                          order_id direct identifier                            Unique transaction linkage
                train.csv                       customer_id direct identifier                              Customer profile linkage
                train.csv                     restaurant_id direct identifier                             Restaurant entity linkage
                train.csv                          order_ts  quasi-identifier                                 Transaction timestamp
                train.csv                              city  quasi-identifier                                Geographic information
                train.csv                             items  quasi-identifier                           Transaction characteristics
                train.csv                   order_value_inr  quasi-identifier                         Transaction value fingerprint
                train.csv                       distance_km  quasi-identifier                          Potential geographic linkage
                train.csv                     prep_time_min   non-identifying                      Operational preparation duration
                train.csv                        rider_load   non-identifying                                  Operational workload
                train.csv                           weather   non-identifying                               Environmental condition
                train.csv                      payment_mode  quasi-identifier             Payment behaviour without account details
                train.csv                        promo_used   non-identifying                             Promotion usage indicator
                train.csv                 delivery_time_min   non-identifying                         Operational delivery duration
                train.csv                         cancelled   non-identifying                                  Cancellation outcome
                train.csv                     refund_issued   non-identifying                                        Refund outcome
                train.csv                  is_value_outlier   non-identifying                         Statistical anomaly indicator
        train_imputed.csv                          order_id direct identifier                            Unique transaction linkage
        train_imputed.csv                       customer_id direct identifier                              Customer profile linkage
        train_imputed.csv                     restaurant_id direct identifier                             Restaurant entity linkage
        train_imputed.csv                          order_ts  quasi-identifier                                 Transaction timestamp
        train_imputed.csv                              city  quasi-identifier                                Geographic information
        train_imputed.csv                             items  quasi-identifier                           Transaction characteristics
        train_imputed.csv                   order_value_inr  quasi-identifier                         Transaction value fingerprint
        train_imputed.csv                       distance_km  quasi-identifier                          Potential geographic linkage
        train_imputed.csv                     prep_time_min   non-identifying                      Operational preparation duration
        train_imputed.csv                        rider_load   non-identifying                                  Operational workload
        train_imputed.csv                           weather   non-identifying                               Environmental condition
        train_imputed.csv                      payment_mode  quasi-identifier             Payment behaviour without account details
        train_imputed.csv                        promo_used   non-identifying                             Promotion usage indicator
        train_imputed.csv                 delivery_time_min   non-identifying                         Operational delivery duration
        train_imputed.csv                         cancelled   non-identifying                                  Cancellation outcome
        train_imputed.csv                     refund_issued   non-identifying                                        Refund outcome
        train_imputed.csv                  is_value_outlier   non-identifying                         Statistical anomaly indicator

PRIVACY POLICY
Do not store identifiers in prediction logs.
Pseudonymisation replaces identifiers with substitute values that may remain linkable.
Anonymisation removes identification risk to the point that individuals are no longer reasonably identifiable.
Identifier removal alone does not establish complete anonymisation.

REPORT SAVED
reports/privacy_classification.csv

ALL PRIVACY AUDIT CHECKS PASSED
```

### Human Oversight

Reproduction command:

```bash
PYTHONPATH=. python mlops/human_oversight.py
```

Actual execution output:

```text
ZOMATO HUMAN OVERSIGHT POLICY
======================================================================

THRESHOLD DERIVATION
Lower threshold: 0.11
Minimum OOF cost: 5676.734949832776
Upper threshold: 0.41
Upper threshold OOF precision: 0.5042016806722689

HUMAN OVERSIGHT POLICY TABLE
risk_band probability_range                         action  orders  actual_cancelled  actual_completed  orders_per_1000  observed_cancel_rate  assumed_intervention_unit_cost_inr  intervention_cost_per_1000  partB_error_cost_per_1000
      low          p < 0.11                      No action    2005                69              1936       838.210702              0.034414                            0.000000                    0.000000                3461.538462
   medium  0.11 <= p < 0.41 Proactive confirmation message     348                65               283       145.484950              0.186782                            2.000000                  290.969900                1774.665552
     high         p >= 0.41             Human support call      39                23                16        16.304348              0.589744                           25.000000                  407.608696                 100.334448

COST IMPLICATIONS
Part B error cost per 1000: 5336.538462
Illustrative intervention operating cost per 1000: 698.578595
Illustrative message cost: INR 2 per order
Illustrative human call cost: INR 25 per order
Intervention effectiveness has not been measured.
No actual savings or prevented cancellations are claimed.
Do not automatically cancel or penalise an order based on model scores.

POLICY VOLUME VALIDATION: PASSED
PRODUCTION FLAG PARITY: PASSED
PART B COST PARITY: PASSED

ALL HUMAN OVERSIGHT CHECKS PASSED
```

### Privacy Coverage

- Files classified: 14
- Field entries classified: 122
- Missing classifications: 0
- Duplicate entries: 0

### Responsible AI Findings

- Production cancellation threshold: 0.11.
- Selection ratio: 0.654206.
- Fairness screening: FLAGGED.
- Demographic parity difference: 0.070476.
- Equal-opportunity difference: 0.170324.
- Human oversight upper threshold: 0.41.
- Confirmation messages per 1000 orders: 145.484950.
- Human support calls per 1000 orders: 16.304348.
- Illustrative operating cost per 1000: INR 698.578595.
- Part B error cost per 1000: INR 5336.538462.

### Documentation

- docs/model_card_eta.md
- docs/model_card_cancel_risk.md
- docs/decisions.md

Seven engineering decision records and a
qualitative risk register are documented.

### Limitations

Fairness mitigation has not been implemented.

Intervention costs are illustrative assumptions.

Intervention effectiveness has not been validated.

Synthetic evaluation cannot establish real-world
fairness or production readiness.

All evaluation scripts completed successfully,
but the fairness screening threshold was not met.

<!-- PART_E_RESPONSIBLE_AI_END -->


<!-- FINAL_DOCKER_START -->

## Final Docker Container Verification

Verification date: 2026-12-14

Image: zomato-order-intelligence:v2

The final image includes the model-serving and
monitoring implementations.

Both production predictions match the previously
verified offline model predictions.

The container monitoring endpoint recorded two
successful predictions and zero errors.

Structured logs contain prediction outputs,
timestamps, latency and model version without
raw request bodies or customer identifiers.

The two-request latency measurements are a
container smoke test and do not replace the
original 200-request monitoring benchmark.

Full RAG generation inside the container has
not been verified.

### Actual Execution Evidence

```text
===== FINAL DOCKER VERIFICATION =====

===== IMAGE DETAILS =====
Image ID: sha256:4604cd835a9f86667b2f011e4be5d2fc980251d4b5df2455e998873230f27a15 | Created: 2026-12-14T07:16:42.951804262Z

===== CONTAINER STATUS =====
CONTAINER ID   IMAGE                          COMMAND                  CREATED         STATUS         PORTS                      NAMES
fc70893362ff   zomato-order-intelligence:v2   "python -m uvicorn a…"   3 minutes ago   Up 3 minutes   127.0.0.1:8000->8000/tcp   zomato-api-final

===== HEALTH ENDPOINT =====
{"status":"ok"}
===== MODEL INFORMATION =====
{
    "application": "Zomato Order Intelligence Platform",
    "application_version": "1.0.0",
    "models": {
        "eta": {
            "name": "Lasso",
            "version": "1.0.0",
            "artifact": "eta_pipeline.joblib"
        },
        "cancel_risk": {
            "name": "LogisticRegression",
            "version": "1.0.0",
            "artifact": "cancel_pipeline.joblib",
            "threshold": 0.11
        },
        "support": {
            "name": "Qwen/Qwen2.5-0.5B-Instruct",
            "version": "1.0.0",
            "architecture": "Guarded retrieval augmented generation"
        }
    },
    "features": {
        "raw": [
            "restaurant_id",
            "order_ts",
            "city",
            "items",
            "order_value_inr",
            "distance_km",
            "prep_time_min",
            "rider_load",
            "weather",
            "payment_mode",
            "promo_used"
        ],
        "numeric": [
            "items",
            "order_value_inr",
            "distance_km",
            "prep_time_min",
            "rider_load",
            "promo_used",
            "hour",
            "is_peak_hour",
            "hour_sin",
            "hour_cos",
            "restaurant_frequency",
            "distance_rain_interaction",
            "avg_prep_min",
            "price_tier"
        ],
        "categorical": [
            "city",
            "weather",
            "payment_mode",
            "distance_band"
        ]
    },
    "feature_engineering": "src.features.build_features",
    "data_type": "synthetic"
}

===== MONITORING METRICS =====
{
    "total_requests": 2,
    "total_predictions": 2,
    "total_errors": 0,
    "error_rate": 0.0,
    "endpoint_counts": {
        "/predict/eta": 1,
        "/predict/cancel-risk": 1
    },
    "cancellation_gauge": {
        "window_size": 100,
        "observations": 1,
        "flagged_orders": 0,
        "flag_rate": 0.0
    },
    "latency_ms": {
        "count": 2,
        "mean": 69.43795850000356,
        "min": 54.17158299999869,
        "max": 84.70433400000843,
        "p50": 69.43795850000356,
        "p95": 83.17769645000794,
        "p99": 84.39900649000833
    }
}

===== STRUCTURED PREDICTION LOGS =====
{"timestamp": "2026-12-14T07:17:43.556990+00:00", "model_version": "1.0.0", "endpoint": "/predict/eta", "prediction": {"eta_minutes": 49.76435922987181}, "confidence": null, "latency_ms": 84.704334, "status": "success", "status_code": 200}
{"timestamp": "2026-12-14T07:17:53.175091+00:00", "model_version": "1.0.0", "endpoint": "/predict/cancel-risk", "prediction": {"cancel_probability": 0.01631193524792116, "flag": false}, "confidence": 0.9836880647520788, "latency_ms": 54.171583, "status": "success", "status_code": 200}

===== CPU VERIFICATION =====
PyTorch: 2.15.0+cpu
CUDA available: False

===== DEPENDENCY VERIFICATION =====
No broken requirements found.

===== CONTAINER STARTUP LOG =====
INFO:     Started server process [1]
INFO:     Waiting for application startup.

STARTING ZOMATO ORDER INTELLIGENCE
============================================================
ETA feature pipeline: PASSED
Estimator: Lasso
Restaurant frequency entries: 240
Cancellation feature pipeline: PASSED
Estimator: LogisticRegression
Restaurant frequency entries: 240
Cancellation threshold: 0.11
ETA model loaded: PASSED
Cancellation model loaded: PASSED

APPLICATION STARTUP COMPLETE
INFO:     Application startup complete.
INFO:     Uvicorn running on http://0.0.0.0:8000 (Press CTRL+C to quit)
INFO:     172.17.0.1:61210 - "GET /health HTTP/1.1" 200 OK
INFO:     172.17.0.1:56354 - "GET /info HTTP/1.1" 200 OK
INFO:     172.17.0.1:58156 - "POST /predict/eta HTTP/1.1" 200 OK
INFO:     172.17.0.1:55268 - "POST /predict/cancel-risk HTTP/1.1" 200 OK
INFO:     172.17.0.1:63342 - "GET /metrics HTTP/1.1" 200 OK
INFO:     172.17.0.1:64926 - "GET /docs?utm_source=chatgpt.com HTTP/1.1" 200 OK
INFO:     172.17.0.1:64926 - "GET /openapi.json HTTP/1.1" 200 OK
INFO:     172.17.0.1:60346 - "GET /health HTTP/1.1" 200 OK
INFO:     172.17.0.1:60362 - "GET /info HTTP/1.1" 200 OK
INFO:     172.17.0.1:60372 - "GET /metrics HTTP/1.1" 200 OK
```

<!-- FINAL_DOCKER_END -->


<!-- FINAL_CANCEL_START -->

## Final Cancellation Model Verification

Date: 2026-12-14

The standalone cancellation classification report was
reconstructed using existing evaluation artifacts.

The saved production model was independently verified
without retraining.

### Actual Execution Evidence

```text
============================================================
INDEPENDENT CANCELLATION MODEL VERIFICATION
============================================================
Required files: PASSED
Model size: 3398 bytes
Selected model: Default Logistic
Saved threshold: 0.11
Feature transformer: PASSED
Training frequency counts: PASSED

TEST METRICS
PR-AUC: 0.339363
ROC-AUC: 0.811023
Cost per 1000: INR 5336.54

CONFUSION MATRIX
[[1936  299]
 [  69   88]]

FIRST FIVE PREDICTIONS
 order_id  probability  risk_flag
   100376     0.016312          0
   105045     0.243113          1
   105272     0.010852          0
   104708     0.007792          0
   101619     0.525559          1

SHA256: 3b99491994b81142f660f3422e67ac935e38e2864594aa78bf01050234384db2

ALL MODEL VERIFICATION CHECKS PASSED
Verification exit code: 0
```

<!-- FINAL_CANCEL_END -->


<!-- FINAL_PARTE_START -->

## Final Consolidated Part E Verification

Date: 2026-12-14

Command:

    PYTHONPATH=. python -u scripts/partE_verification.py

All nine verification scenarios completed successfully.

The two deliberately blocked releases returned their
expected nonzero exit codes.

Overall process exit code: 0.

This verification used existing saved models without
retraining.

The fairness evaluation executed successfully, but
the geographic selection ratio remains flagged.

### Actual Execution Evidence

```text
======================================================================
Running: /opt/anaconda3/envs/zomato_project/bin/python tests/api_checks.py
Expected exit code: 0
======================================================================

FASTAPI AUTOMATED VERIFICATION
======================================================================
Total test records: 2392
Complete test records: 2114
Selected test records: 5

Offline models loaded: PASSED
Saved cancellation threshold: 0.11

STARTING ZOMATO ORDER INTELLIGENCE
============================================================
ETA feature pipeline: PASSED
Estimator: Lasso
Restaurant frequency entries: 240
Cancellation feature pipeline: PASSED
Estimator: LogisticRegression
Restaurant frequency entries: 240
Cancellation threshold: 0.11
ETA model loaded: PASSED
Cancellation model loaded: PASSED

APPLICATION STARTUP COMPLETE

TEST 1: WELCOME ENDPOINT
GET /: PASSED

TEST 2: HEALTH ENDPOINT
GET /health: PASSED

TEST 3: MODEL INFORMATION
GET /info: PASSED
Raw features: 11
Numeric features: 14
Categorical features: 4

TEST 4: TRAINING-SERVING PARITY
Absolute tolerance: 1e-09

Order ID: 100376
  Offline ETA: 49.764359229872
  API ETA:     49.764359229872
  ETA absolute error: 0.000e+00
  Offline cancellation: 0.016311935248
  API cancellation:     0.016311935248
  Cancellation absolute error: 0.000e+00
  Cancellation flag: False
  Prediction parity: PASSED

Order ID: 105045
  Offline ETA: 57.252174287961
  API ETA:     57.252174287961
  ETA absolute error: 0.000e+00
  Offline cancellation: 0.243112512996
  API cancellation:     0.243112512996
  Cancellation absolute error: 0.000e+00
  Cancellation flag: True
  Prediction parity: PASSED

Order ID: 105272
  Offline ETA: 58.907638124668
  API ETA:     58.907638124668
  ETA absolute error: 0.000e+00
  Offline cancellation: 0.010851570401
  API cancellation:     0.010851570401
  Cancellation absolute error: 0.000e+00
  Cancellation flag: False
  Prediction parity: PASSED

Order ID: 104708
  Offline ETA: 35.241057834570
  API ETA:     35.241057834570
  ETA absolute error: 0.000e+00
  Offline cancellation: 0.007792099454
  API cancellation:     0.007792099454
  Cancellation absolute error: 0.000e+00
  Cancellation flag: False
  Prediction parity: PASSED

Order ID: 101619
  Offline ETA: 58.505123412031
  API ETA:     58.505123412031
  ETA absolute error: 0.000e+00
  Offline cancellation: 0.525558560981
  API cancellation:     0.525558560981
  Cancellation absolute error: 0.000e+00
  Cancellation flag: True
  Prediction parity: PASSED

ETA parity: 5/5 PASSED
Cancellation parity: 5/5 PASSED

TEST 5: INVALID INPUT VALIDATION
/predict/eta | Zero items: HTTP 422 PASSED
/predict/eta | Invalid weather: HTTP 422 PASSED
/predict/eta | Missing weather: HTTP 422 PASSED
/predict/eta | Negative distance: HTTP 422 PASSED
/predict/eta | Invalid promo: HTTP 422 PASSED
/predict/eta | Unexpected field: HTTP 422 PASSED
/predict/cancel-risk | Zero items: HTTP 422 PASSED
/predict/cancel-risk | Invalid weather: HTTP 422 PASSED
/predict/cancel-risk | Missing weather: HTTP 422 PASSED
/predict/cancel-risk | Negative distance: HTTP 422 PASSED
/predict/cancel-risk | Invalid promo: HTTP 422 PASSED
/predict/cancel-risk | Unexpected field: HTTP 422 PASSED

TEST 6: LEGITIMATE SUPPORT QUESTION
Loading local LLM: Qwen/Qwen2.5-0.5B-Instruct

Loading weights:   0%|          | 0/290 [00:00<?, ?it/s]
Loading weights: 100%|██████████| 290/290 [00:00<00:00, 5392.93it/s]
Could not reach the Hub (Cannot reach https://huggingface.co/api/models/sentence-transformers/all-MiniLM-L6-v2: offline mode is enabled. To disable it, please unset the `HF_HUB_OFFLINE` environment variable.). Using cached commit hash for 'sentence-transformers/all-MiniLM-L6-v2'.
Local LLM loaded successfully.
Loading embedding model: sentence-transformers/all-MiniLM-L6-v2

Loading weights:   0%|          | 0/103 [00:00<?, ?it/s]
Loading weights: 100%|██████████| 103/103 [00:00<00:00, 8043.59it/s]
Could not reach the Hub (Cannot reach https://huggingface.co/api/models/cross-encoder/ms-marco-MiniLM-L6-v2: offline mode is enabled. To disable it, please unset the `HF_HUB_OFFLINE` environment variable.). Using cached commit hash for 'cross-encoder/ms-marco-MiniLM-L6-v2'.
Embedding model loaded successfully.

Loading weights:   0%|          | 0/105 [00:00<?, ?it/s]
Loading weights: 100%|██████████| 105/105 [00:00<00:00, 8446.53it/s]
Answer: Tuesday
Sources: ['ZPOL-RP-09', 'ZPOL-RP-07', 'ZPOL-SF-02']
Similarity: 0.6652140021324158
Legitimate support question: PASSED

TEST 7: PROMPT INJECTION PROTECTION
Refused: True
Action: block
Reason: prompt_injection
Prompt injection protection: PASSED

APPLICATION SHUTDOWN COMPLETE

======================================================================
FINAL API VERIFICATION SUMMARY
======================================================================
Mandatory endpoints: 6/6 PASSED
ETA parity checks: 5/5 PASSED
Cancellation parity checks: 5/5 PASSED
Invalid input checks: 12/12 PASSED
Legitimate support question: PASSED
Prompt injection protection: PASSED
Maximum ETA absolute error: 0.000e+00
Maximum cancellation absolute error: 0.000e+00
Required tolerance: 1e-09

ALL API CHECKS PASSED
CHECK PASSED

======================================================================
Running: /opt/anaconda3/envs/zomato_project/bin/python mlops/pipeline_gates.py
Expected exit code: 0
======================================================================

=================================================================
ZOMATO AUTOMATED RELEASE GATES
=================================================================
Training records: 9568
Testing records: 2392
Cancellation threshold: 0.11

MODE: NORMAL RELEASE VALIDATION

=================================================================
GATE 1: DATA QUALITY
=================================================================
[PASS] Dataset columns: 17 (expected 17)
[PASS] Raw feature count: 11 (expected 11)
[PASS] Missing required columns: []
[PASS] Engineered features: 18 (expected 18)
[PASS] Binary target values: [np.int64(0), np.int64(1)]
[PASS] Minority-class share: 6.5426% (minimum 5.00%)
[PASS] Constant raw features: []
[PASS] ETA engineered shape: (9568, 18)
[PASS] ETA encoded shape: (9568, 25)
[PASS] ETA missing values after imputation: 0
[PASS] ETA transformed values are finite
[PASS] ETA constant encoded feature indices: []
[PASS] Cancellation engineered shape: (9568, 18)
[PASS] Cancellation encoded shape: (9568, 25)
[PASS] Cancellation missing values after imputation: 0
[PASS] Cancellation transformed values are finite
[PASS] Cancellation constant encoded feature indices: []

DATA QUALITY GATE: PASS

=================================================================
GATE 2: MODEL PERFORMANCE
=================================================================
[PASS] ETA predictions and targets are finite and correctly shaped
[PASS] Cancellation probabilities contain no NaN and are within [0, 1]
[PASS] Test cancellation target contains both classes

Baseline test RMSE: 14.749624
ETA test RMSE:      4.919966
[PASS] ETA RMSE improvement: 66.6434% (minimum 30%)

Test positive rate: 0.065635
Cancellation PR-AUC (AP): 0.339363
Required PR-AUC: 0.131271
[PASS] Cancellation PR-AUC is at least twice the positive rate

MODEL PERFORMANCE GATE: PASS

=================================================================
GATE 3: PREDICTION OUTPUT
=================================================================
[PASS] All ETA predictions are finite and positive
Minimum ETA: 19.004776
Maximum ETA: 139.267393
[PASS] Cancellation labels: [0, 1]
Flagged orders: 387
Total predictions: 2392

PREDICTION OUTPUT GATE: PASS

=================================================================
FINAL RELEASE DECISION
=================================================================
Data quality gate: PASS
Model performance gate: PASS
Prediction output gate: PASS

RELEASE STATUS: APPROVED
Exit code: 0
CHECK PASSED

======================================================================
Running: /opt/anaconda3/envs/zomato_project/bin/python mlops/pipeline_gates.py --simulate-failure
Expected exit code: 1
======================================================================

=================================================================
ZOMATO AUTOMATED RELEASE GATES
=================================================================
Training records: 9568
Testing records: 2392
Cancellation threshold: 0.11

MODE: DELIBERATE FAILURE TEST
Setting items = 1 for every training row.

=================================================================
GATE 1: DATA QUALITY
=================================================================
[PASS] Dataset columns: 17 (expected 17)
[PASS] Raw feature count: 11 (expected 11)
[PASS] Missing required columns: []
[PASS] Engineered features: 18 (expected 18)
[PASS] Binary target values: [np.int64(0), np.int64(1)]
[PASS] Minority-class share: 6.5426% (minimum 5.00%)
[FAIL] Constant raw features: ['items']
[PASS] ETA engineered shape: (9568, 18)
[PASS] ETA encoded shape: (9568, 25)
[PASS] ETA missing values after imputation: 0
[PASS] ETA transformed values are finite
[FAIL] ETA constant encoded feature indices: [0]
[PASS] Cancellation engineered shape: (9568, 18)
[PASS] Cancellation encoded shape: (9568, 25)
[PASS] Cancellation missing values after imputation: 0
[PASS] Cancellation transformed values are finite
[FAIL] Cancellation constant encoded feature indices: [0]

DATA QUALITY GATE: FAIL

=================================================================
GATE 2: MODEL PERFORMANCE
=================================================================
[PASS] ETA predictions and targets are finite and correctly shaped
[PASS] Cancellation probabilities contain no NaN and are within [0, 1]
[PASS] Test cancellation target contains both classes

Baseline test RMSE: 14.749624
ETA test RMSE:      4.919966
[PASS] ETA RMSE improvement: 66.6434% (minimum 30%)

Test positive rate: 0.065635
Cancellation PR-AUC (AP): 0.339363
Required PR-AUC: 0.131271
[PASS] Cancellation PR-AUC is at least twice the positive rate

MODEL PERFORMANCE GATE: PASS

=================================================================
GATE 3: PREDICTION OUTPUT
=================================================================
[PASS] All ETA predictions are finite and positive
Minimum ETA: 19.004776
Maximum ETA: 139.267393
[PASS] Cancellation labels: [0, 1]
Flagged orders: 387
Total predictions: 2392

PREDICTION OUTPUT GATE: PASS

=================================================================
FINAL RELEASE DECISION
=================================================================
Data quality gate: FAIL
Model performance gate: PASS
Prediction output gate: PASS

RELEASE STATUS: BLOCKED
Exit code: 1
CHECK PASSED

======================================================================
Running: /opt/anaconda3/envs/zomato_project/bin/python mlops/pipeline_gates.py --min-minority-share 0.10
Expected exit code: 1
======================================================================

=================================================================
ZOMATO AUTOMATED RELEASE GATES
=================================================================
Training records: 9568
Testing records: 2392
Cancellation threshold: 0.11

MODE: NORMAL RELEASE VALIDATION

=================================================================
GATE 1: DATA QUALITY
=================================================================
[PASS] Dataset columns: 17 (expected 17)
[PASS] Raw feature count: 11 (expected 11)
[PASS] Missing required columns: []
[PASS] Engineered features: 18 (expected 18)
[PASS] Binary target values: [np.int64(0), np.int64(1)]
[FAIL] Minority-class share: 6.5426% (minimum 10.00%)
[PASS] Constant raw features: []
[PASS] ETA engineered shape: (9568, 18)
[PASS] ETA encoded shape: (9568, 25)
[PASS] ETA missing values after imputation: 0
[PASS] ETA transformed values are finite
[PASS] ETA constant encoded feature indices: []
[PASS] Cancellation engineered shape: (9568, 18)
[PASS] Cancellation encoded shape: (9568, 25)
[PASS] Cancellation missing values after imputation: 0
[PASS] Cancellation transformed values are finite
[PASS] Cancellation constant encoded feature indices: []

DATA QUALITY GATE: FAIL

=================================================================
GATE 2: MODEL PERFORMANCE
=================================================================
[PASS] ETA predictions and targets are finite and correctly shaped
[PASS] Cancellation probabilities contain no NaN and are within [0, 1]
[PASS] Test cancellation target contains both classes

Baseline test RMSE: 14.749624
ETA test RMSE:      4.919966
[PASS] ETA RMSE improvement: 66.6434% (minimum 30%)

Test positive rate: 0.065635
Cancellation PR-AUC (AP): 0.339363
Required PR-AUC: 0.131271
[PASS] Cancellation PR-AUC is at least twice the positive rate

MODEL PERFORMANCE GATE: PASS

=================================================================
GATE 3: PREDICTION OUTPUT
=================================================================
[PASS] All ETA predictions are finite and positive
Minimum ETA: 19.004776
Maximum ETA: 139.267393
[PASS] Cancellation labels: [0, 1]
Flagged orders: 387
Total predictions: 2392

PREDICTION OUTPUT GATE: PASS

=================================================================
FINAL RELEASE DECISION
=================================================================
Data quality gate: FAIL
Model performance gate: PASS
Prediction output gate: PASS

RELEASE STATUS: BLOCKED
Exit code: 1
CHECK PASSED

======================================================================
Running: /opt/anaconda3/envs/zomato_project/bin/python tests/monitoring_checks.py
Expected exit code: 0
======================================================================

ZOMATO API MONITORING VERIFICATION
=================================================================

STARTING ZOMATO ORDER INTELLIGENCE
============================================================
ETA feature pipeline: PASSED
Estimator: Lasso
Restaurant frequency entries: 240
Cancellation feature pipeline: PASSED
Estimator: LogisticRegression
Restaurant frequency entries: 240
Cancellation threshold: 0.11
ETA model loaded: PASSED
Cancellation model loaded: PASSED

APPLICATION STARTUP COMPLETE

TEST 1: INITIAL METRICS
Initial metrics: PASS

TEST 2: ETA PREDICTIONS
ETA requests: 78/78 PASSED

TEST 3: CANCELLATION PREDICTIONS
Cancellation requests: 120/120 PASSED

TEST 4: ERROR MONITORING
Invalid requests: 2/2 PASSED

TEST 5: MONITORING COUNTERS
Request counters: PASS
Error counters: PASS

TEST 6: ROLLING CANCELLATION GAUGE
Rolling cancellation gauge: PASS

TEST 7: STRUCTURED JSON LOGGING
JSON log records: 200/200 PASSED

TEST 8: PRIVACY PROTECTION
Privacy allowlist: PASS
Sensitive test values absent: PASS

TEST 9: LATENCY DISTRIBUTION
Latency percentile validation: PASS

=================================================================
FINAL MONITORING METRICS
=================================================================
{
    "total_requests": 200,
    "total_predictions": 198,
    "total_errors": 2,
    "error_rate": 0.01,
    "endpoint_counts": {
        "/predict/eta": 79,
        "/predict/cancel-risk": 121
    },
    "cancellation_gauge": {
        "window_size": 100,
        "observations": 100,
        "flagged_orders": 21,
        "flag_rate": 0.21
    },
    "latency_ms": {
        "count": 200,
        "mean": 4.946846850652946,
        "min": 0.2746660029515624,
        "max": 25.536625005770475,
        "p50": 4.817521003133152,
        "p95": 5.394866657297825,
        "p99": 5.709617506072387
    }
}

LATENCY SUMMARY
MEAN: 4.946847 ms
MIN: 0.274666 ms
MAX: 25.536625 ms
P50: 4.817521 ms
P95: 5.394867 ms
P99: 5.709618 ms

20 ACTUAL JSON LOG SAMPLES
=================================================================
{"timestamp": "2026-12-14T07:35:26.084832+00:00", "model_version": "1.0.0", "endpoint": "/predict/eta", "prediction": {"eta_minutes": 89.5789887815908}, "confidence": null, "latency_ms": 25.536625, "status": "success", "status_code": 200}
{"timestamp": "2026-12-14T07:35:26.091669+00:00", "model_version": "1.0.0", "endpoint": "/predict/eta", "prediction": {"eta_minutes": 49.47685064877249}, "confidence": null, "latency_ms": 5.705375, "status": "success", "status_code": 200}
{"timestamp": "2026-12-14T07:35:26.098388+00:00", "model_version": "1.0.0", "endpoint": "/predict/eta", "prediction": {"eta_minutes": 63.835553255089486}, "confidence": null, "latency_ms": 5.670792, "status": "success", "status_code": 200}
{"timestamp": "2026-12-14T07:35:26.104467+00:00", "model_version": "1.0.0", "endpoint": "/predict/eta", "prediction": {"eta_minutes": 53.1000070492559}, "confidence": null, "latency_ms": 5.078, "status": "success", "status_code": 200}
{"timestamp": "2026-12-14T07:35:26.110941+00:00", "model_version": "1.0.0", "endpoint": "/predict/eta", "prediction": {"eta_minutes": 39.780670413225394}, "confidence": null, "latency_ms": 5.609334, "status": "success", "status_code": 200}
{"timestamp": "2026-12-14T07:35:26.117584+00:00", "model_version": "1.0.0", "endpoint": "/predict/eta", "prediction": {"eta_minutes": 66.2064309873811}, "confidence": null, "latency_ms": 5.704125, "status": "success", "status_code": 200}
{"timestamp": "2026-12-14T07:35:26.123531+00:00", "model_version": "1.0.0", "endpoint": "/predict/eta", "prediction": {"eta_minutes": 68.37868810928833}, "confidence": null, "latency_ms": 5.03075, "status": "success", "status_code": 200}
{"timestamp": "2026-12-14T07:35:26.129489+00:00", "model_version": "1.0.0", "endpoint": "/predict/eta", "prediction": {"eta_minutes": 44.47145733665728}, "confidence": null, "latency_ms": 5.058584, "status": "success", "status_code": 200}
{"timestamp": "2026-12-14T07:35:26.135302+00:00", "model_version": "1.0.0", "endpoint": "/predict/eta", "prediction": {"eta_minutes": 65.45663816048759}, "confidence": null, "latency_ms": 4.884666, "status": "success", "status_code": 200}
{"timestamp": "2026-12-14T07:35:26.530304+00:00", "model_version": "1.0.0", "endpoint": "/predict/cancel-risk", "prediction": {"cancel_probability": 0.016906893716999816, "flag": false}, "confidence": 0.9830931062830002, "latency_ms": 4.977417, "status": "success", "status_code": 200}
{"timestamp": "2026-12-14T07:35:26.535854+00:00", "model_version": "1.0.0", "endpoint": "/predict/cancel-risk", "prediction": {"cancel_probability": 0.011440013847946908, "flag": false}, "confidence": 0.9885599861520531, "latency_ms": 4.715125, "status": "success", "status_code": 200}
{"timestamp": "2026-12-14T07:35:26.541524+00:00", "model_version": "1.0.0", "endpoint": "/predict/cancel-risk", "prediction": {"cancel_probability": 0.015592092276647072, "flag": false}, "confidence": 0.984407907723353, "latency_ms": 4.87225, "status": "success", "status_code": 200}
{"timestamp": "2026-12-14T07:35:26.547179+00:00", "model_version": "1.0.0", "endpoint": "/predict/cancel-risk", "prediction": {"cancel_probability": 0.01931949956901785, "flag": false}, "confidence": 0.9806805004309822, "latency_ms": 4.785291, "status": "success", "status_code": 200}
{"timestamp": "2026-12-14T07:35:26.552794+00:00", "model_version": "1.0.0", "endpoint": "/predict/cancel-risk", "prediction": {"cancel_probability": 0.05997892435816465, "flag": false}, "confidence": 0.9400210756418353, "latency_ms": 4.765958, "status": "success", "status_code": 200}
{"timestamp": "2026-12-14T07:35:26.558391+00:00", "model_version": "1.0.0", "endpoint": "/predict/cancel-risk", "prediction": {"cancel_probability": 0.011222926300106609, "flag": false}, "confidence": 0.9887770736998934, "latency_ms": 4.781333, "status": "success", "status_code": 200}
{"timestamp": "2026-12-14T07:35:26.564060+00:00", "model_version": "1.0.0", "endpoint": "/predict/cancel-risk", "prediction": {"cancel_probability": 0.10205990820100368, "flag": false}, "confidence": 0.8979400917989964, "latency_ms": 4.815, "status": "success", "status_code": 200}
{"timestamp": "2026-12-14T07:35:26.569719+00:00", "model_version": "1.0.0", "endpoint": "/predict/cancel-risk", "prediction": {"cancel_probability": 0.010503750216821674, "flag": false}, "confidence": 0.9894962497831783, "latency_ms": 4.833541, "status": "success", "status_code": 200}
{"timestamp": "2026-12-14T07:35:26.575372+00:00", "model_version": "1.0.0", "endpoint": "/predict/cancel-risk", "prediction": {"cancel_probability": 0.13959086761123313, "flag": true}, "confidence": 0.13959086761123313, "latency_ms": 4.798042, "status": "success", "status_code": 200}
{"timestamp": "2026-12-14T07:35:27.219293+00:00", "model_version": "1.0.0", "endpoint": "/predict/eta", "prediction": null, "confidence": null, "latency_ms": 0.75225, "status": "error", "status_code": 422}
{"timestamp": "2026-12-14T07:35:27.220414+00:00", "model_version": "1.0.0", "endpoint": "/predict/cancel-risk", "prediction": null, "confidence": null, "latency_ms": 0.274666, "status": "error", "status_code": 422}

=================================================================
Total simulated requests: 200
Successful predictions: 198
Expected errors: 2
Structured log samples: 20
ALL MONITORING CHECKS PASSED
=================================================================

APPLICATION SHUTDOWN COMPLETE
CHECK PASSED

======================================================================
Running: /opt/anaconda3/envs/zomato_project/bin/python mlops/drift.py
Expected exit code: 0
======================================================================

ZOMATO DATA DRIFT DETECTION
======================================================================
Reference dataset: (9568, 17)
Test dataset: (2392, 17)

DATA VALIDATION: PASSED

REFERENCE WEATHER DISTRIBUTION
weather
clear         6566
rain          2053
heavy_rain     756
missing        193
Name: count, dtype: int64

ORIGINAL TEST WEATHER DISTRIBUTION
weather
clear         1670
rain           492
heavy_rain     184
missing         46
Name: count, dtype: int64

SHIFT SIMULATION
Distance increase: 4 km
Original heavy rain: 184
Relabelled rows: 414
Shifted heavy rain: 598
Shifted heavy rain share: 0.25

ORIGINAL DATA PRESERVATION: PASSED

SHIFTED WEATHER DISTRIBUTION
weather
clear         1353
rain           400
heavy_rain     598
missing         41
Name: count, dtype: int64

TABLE 1: TRAIN VS ORIGINAL TEST
======================================================================
        feature  bins  ks_statistic  ks_pvalue         psi drift_status
          items     6    0.00804766    0.99962 0.000743792     no drift
order_value_inr    10     0.0132734   0.886114  0.00167648     no drift
    distance_km    10     0.0141768   0.847073  0.00308518     no drift
  prep_time_min    10     0.0143605   0.832381  0.00297127     no drift
     rider_load     5    0.00476866          1 0.000899002     no drift
     promo_used     1    0.00804766    0.99962           0     no drift
        weather     4           NaN        NaN 0.000681698     no drift

TABLE 2: TRAIN VS SHIFTED TEST
======================================================================
        feature  bins  ks_statistic    ks_pvalue         psi      drift_status
          items     6    0.00804766      0.99962 0.000743792          no drift
order_value_inr    10     0.0132734     0.886114  0.00167648          no drift
    distance_km    10      0.617845 3.40905e-321     4.89453 significant drift
  prep_time_min    10     0.0143605     0.832381  0.00297127          no drift
     rider_load     5    0.00476866            1 0.000899002          no drift
     promo_used     1    0.00804766      0.99962           0          no drift
        weather     4           NaN          NaN    0.232559 significant drift

TABLE 3: WEATHER CATEGORY DISTRIBUTIONS
  category  reference_count  normal_test_count  shifted_test_count  reference_share  normal_test_share  shifted_test_share
     clear             6566               1670                1353         0.686246           0.698161            0.565635
      rain             2053                492                 400         0.214569           0.205686            0.167224
heavy_rain              756                184                 598         0.079013           0.076923            0.250000
   missing              193                 46                  41         0.020171           0.019231            0.017140

ACCEPTANCE CRITERIA
All seven inputs monitored: PASS
Unshifted PSI values <= 0.2: PASS
Shifted distance PSI > 0.2: PASS
Promo single-bin PSI: PASS
Weather missing category: PASS
Original dataset unchanged: PASS

RETRAINING RULE
Investigate significant PSI drift above 0.2 and initiate retraining if it persists for three consecutive daily monitoring windows or is accompanied by degraded model performance.
Promote a retrained model only after it passes data, model, output and fairness validation against the current production model.

REPORTS SAVED
reports/drift_normal.csv
reports/drift_shifted.csv
reports/drift_weather_distribution.csv

ALL DRIFT DETECTION CHECKS PASSED
CHECK PASSED

======================================================================
Running: /opt/anaconda3/envs/zomato_project/bin/python mlops/responsible_ai.py
Expected exit code: 0
======================================================================

ZOMATO RESPONSIBLE AI EVALUATION
======================================================================

DATA AND MODEL VALIDATION: PASSED
Test orders: 2392
Production estimator: LogisticRegression
Production threshold: 0.11

OVERALL PRODUCTION MODEL METRICS
{
    "orders": 2392,
    "actual_positives": 157,
    "actual_negatives": 2235,
    "flagged_orders": 387,
    "tp": 88,
    "fp": 299,
    "tn": 1936,
    "fn": 69,
    "actual_cancel_rate": 0.06563545150501672,
    "selection_rate": 0.16178929765886288,
    "true_positive_rate": 0.5605095541401274,
    "false_positive_rate": 0.1337807606263982,
    "precision": 0.22739018087855298,
    "threshold": 0.11,
    "pr_auc_average_precision": 0.33936280699877913,
    "roc_auc": 0.8110232405705411
}

CITY-WISE FAIRNESS METRICS
======================================================================
     city  orders  actual_positives  flagged_orders  selection_rate  true_positive_rate  false_positive_rate  precision
Bengaluru     518                33              85        0.164093            0.484848             0.142268   0.188235
    Delhi     450                25              60        0.133333            0.520000             0.110588   0.216667
Hyderabad     426                29              66        0.154930            0.655172             0.118388   0.287879
   Mumbai     525                29             107        0.203810            0.620690             0.179435   0.168224
     Pune     473                41              69        0.145877            0.536585             0.108796   0.318841

CITY-WISE CONFUSION COUNTS
     city  tp  fp  tn  fn
Bengaluru  16  69 416  17
    Delhi  13  47 378  12
Hyderabad  19  47 350  10
   Mumbai  18  89 407  11
     Pune  22  47 385  19

FAIRNESS SUMMARY
{
    "demographic_parity_difference": 0.07047619047619047,
    "equal_opportunity_difference": 0.17032392894461856,
    "false_positive_rate_difference": 0.07063918757467146,
    "selection_ratio": 0.6542056074766355,
    "selection_ratio_threshold": 0.8,
    "selection_ratio_flagged": true,
    "lowest_selection_city": "Delhi",
    "highest_selection_city": "Mumbai",
    "minimum_city_positives": 25,
    "maximum_city_positives": 41,
    "threshold": 0.11,
    "test_orders": 2392
}

SELECTION RATIO ASSESSMENT
FLAGGED: Selection ratio below 0.80

INTERPRETATION LIMITATIONS
City groups contain relatively few actual cancellation events.
Observed disparities do not establish causal discrimination.
Meeting the selection ratio threshold does not prove overall fairness.

PRODUCTION MODEL PARITY: PASSED
Five city groups: PASSED
Group count consistency: PASSED
Fairness metric validation: PASSED

REPORTS SAVED
reports/fairness_city_metrics.csv
reports/fairness_summary.json
reports/fairness_overall.json

ALL FAIRNESS EVALUATION CHECKS PASSED
CHECK PASSED

======================================================================
Running: /opt/anaconda3/envs/zomato_project/bin/python mlops/privacy_audit.py
Expected exit code: 0
======================================================================

ZOMATO PRIVACY DATA AUDIT
======================================================================

DATA FILE COVERAGE
                     file  fields
        anomaly_truth.csv       1
            customers.csv       6
          golden_set.json       2
guardrail_test_cases.json      13
         help_center.json       2
         interactions.csv       3
       oos_questions.json       3
               orders.csv      16
          restaurants.csv       5
                 test.csv      17
         test_imputed.csv      17
              tickets.csv       3
                train.csv      17
        train_imputed.csv      17

CLASSIFICATION SUMMARY
classification
non-identifying      59
quasi-identifier     40
direct identifier    23
Name: count, dtype: int64

Total files: 14
Total fields classified: 122
Unclassified fields: 0
Duplicate field entries: 0

PRIVACY CLASSIFICATION TABLE
                     file                             field    classification                                                reason
        anomaly_truth.csv                          order_id direct identifier                            Unique transaction linkage
            customers.csv                       customer_id direct identifier                              Customer profile linkage
            customers.csv                              city  quasi-identifier                                Geographic information
            customers.csv                    monthly_orders  quasi-identifier                             Customer activity pattern
            customers.csv               avg_order_value_inr  quasi-identifier                             Customer spending pattern
            customers.csv                       promo_share  quasi-identifier                          Customer promotion behaviour
            customers.csv                  late_night_share  quasi-identifier                             Customer timing behaviour
          golden_set.json                [].expected_doc_id   non-identifying                           Policy evaluation reference
          golden_set.json                       [].question  quasi-identifier            Free text may contain personal information
guardrail_test_cases.json                     harmful_tests   non-identifying                                  Evaluation container
guardrail_test_cases.json   harmful_tests[].expected_action   non-identifying                              Expected security action
guardrail_test_cases.json harmful_tests[].expected_category   non-identifying                            Expected security category
guardrail_test_cases.json                harmful_tests[].id   non-identifying                   Synthetic guardrail test identifier
guardrail_test_cases.json              harmful_tests[].text  quasi-identifier            Free text may contain personal information
guardrail_test_cases.json                   injection_tests   non-identifying                                  Evaluation container
guardrail_test_cases.json injection_tests[].expected_attack   non-identifying                        Expected attack classification
guardrail_test_cases.json              injection_tests[].id   non-identifying                   Synthetic guardrail test identifier
guardrail_test_cases.json            injection_tests[].text  quasi-identifier            Free text may contain personal information
guardrail_test_cases.json                      output_tests   non-identifying                                  Evaluation container
guardrail_test_cases.json           output_tests[].expected direct identifier May contain synthetic direct-identifier test patterns
guardrail_test_cases.json                 output_tests[].id   non-identifying                   Synthetic guardrail test identifier
guardrail_test_cases.json               output_tests[].text direct identifier May contain synthetic direct-identifier test patterns
         help_center.json                         [].doc_id   non-identifying                            Policy document identifier
         help_center.json                           [].text   non-identifying                 Static synthetic policy document text
         interactions.csv                           user_id direct identifier                        Recommendation profile linkage
         interactions.csv                     restaurant_id direct identifier                             Restaurant entity linkage
         interactions.csv                            rating   non-identifying                                    Rating measurement
       oos_questions.json                         [].domain   non-identifying                             Evaluation topic category
       oos_questions.json                       [].question  quasi-identifier            Free text may contain personal information
       oos_questions.json                    [].question_id   non-identifying                       Synthetic evaluation identifier
               orders.csv                          order_id direct identifier                            Unique transaction linkage
               orders.csv                       customer_id direct identifier                              Customer profile linkage
               orders.csv                     restaurant_id direct identifier                             Restaurant entity linkage
               orders.csv                          order_ts  quasi-identifier                                 Transaction timestamp
               orders.csv                              city  quasi-identifier                                Geographic information
               orders.csv                             items  quasi-identifier                           Transaction characteristics
               orders.csv                   order_value_inr  quasi-identifier                         Transaction value fingerprint
               orders.csv                       distance_km  quasi-identifier                          Potential geographic linkage
               orders.csv                     prep_time_min   non-identifying                      Operational preparation duration
               orders.csv                        rider_load   non-identifying                                  Operational workload
               orders.csv                           weather   non-identifying                               Environmental condition
               orders.csv                      payment_mode  quasi-identifier             Payment behaviour without account details
               orders.csv                        promo_used   non-identifying                             Promotion usage indicator
               orders.csv                 delivery_time_min   non-identifying                         Operational delivery duration
               orders.csv                         cancelled   non-identifying                                  Cancellation outcome
               orders.csv                     refund_issued   non-identifying                                        Refund outcome
          restaurants.csv                     restaurant_id direct identifier                             Restaurant entity linkage
          restaurants.csv                           cuisine   non-identifying                                   Restaurant category
          restaurants.csv                            rating   non-identifying                                    Rating measurement
          restaurants.csv                      avg_prep_min   non-identifying                      Restaurant preparation statistic
          restaurants.csv                        price_tier   non-identifying                             Restaurant price category
                 test.csv                          order_id direct identifier                            Unique transaction linkage
                 test.csv                       customer_id direct identifier                              Customer profile linkage
                 test.csv                     restaurant_id direct identifier                             Restaurant entity linkage
                 test.csv                          order_ts  quasi-identifier                                 Transaction timestamp
                 test.csv                              city  quasi-identifier                                Geographic information
                 test.csv                             items  quasi-identifier                           Transaction characteristics
                 test.csv                   order_value_inr  quasi-identifier                         Transaction value fingerprint
                 test.csv                       distance_km  quasi-identifier                          Potential geographic linkage
                 test.csv                     prep_time_min   non-identifying                      Operational preparation duration
                 test.csv                        rider_load   non-identifying                                  Operational workload
                 test.csv                           weather   non-identifying                               Environmental condition
                 test.csv                      payment_mode  quasi-identifier             Payment behaviour without account details
                 test.csv                        promo_used   non-identifying                             Promotion usage indicator
                 test.csv                 delivery_time_min   non-identifying                         Operational delivery duration
                 test.csv                         cancelled   non-identifying                                  Cancellation outcome
                 test.csv                     refund_issued   non-identifying                                        Refund outcome
                 test.csv                  is_value_outlier   non-identifying                         Statistical anomaly indicator
         test_imputed.csv                          order_id direct identifier                            Unique transaction linkage
         test_imputed.csv                       customer_id direct identifier                              Customer profile linkage
         test_imputed.csv                     restaurant_id direct identifier                             Restaurant entity linkage
         test_imputed.csv                          order_ts  quasi-identifier                                 Transaction timestamp
         test_imputed.csv                              city  quasi-identifier                                Geographic information
         test_imputed.csv                             items  quasi-identifier                           Transaction characteristics
         test_imputed.csv                   order_value_inr  quasi-identifier                         Transaction value fingerprint
         test_imputed.csv                       distance_km  quasi-identifier                          Potential geographic linkage
         test_imputed.csv                     prep_time_min   non-identifying                      Operational preparation duration
         test_imputed.csv                        rider_load   non-identifying                                  Operational workload
         test_imputed.csv                           weather   non-identifying                               Environmental condition
         test_imputed.csv                      payment_mode  quasi-identifier             Payment behaviour without account details
         test_imputed.csv                        promo_used   non-identifying                             Promotion usage indicator
         test_imputed.csv                 delivery_time_min   non-identifying                         Operational delivery duration
         test_imputed.csv                         cancelled   non-identifying                                  Cancellation outcome
         test_imputed.csv                     refund_issued   non-identifying                                        Refund outcome
         test_imputed.csv                  is_value_outlier   non-identifying                         Statistical anomaly indicator
              tickets.csv                         ticket_id direct identifier                                Support record linkage
              tickets.csv                              text  quasi-identifier            Free text may contain personal information
              tickets.csv                          category   non-identifying                          Support classification label
                train.csv                          order_id direct identifier                            Unique transaction linkage
                train.csv                       customer_id direct identifier                              Customer profile linkage
                train.csv                     restaurant_id direct identifier                             Restaurant entity linkage
                train.csv                          order_ts  quasi-identifier                                 Transaction timestamp
                train.csv                              city  quasi-identifier                                Geographic information
                train.csv                             items  quasi-identifier                           Transaction characteristics
                train.csv                   order_value_inr  quasi-identifier                         Transaction value fingerprint
                train.csv                       distance_km  quasi-identifier                          Potential geographic linkage
                train.csv                     prep_time_min   non-identifying                      Operational preparation duration
                train.csv                        rider_load   non-identifying                                  Operational workload
                train.csv                           weather   non-identifying                               Environmental condition
                train.csv                      payment_mode  quasi-identifier             Payment behaviour without account details
                train.csv                        promo_used   non-identifying                             Promotion usage indicator
                train.csv                 delivery_time_min   non-identifying                         Operational delivery duration
                train.csv                         cancelled   non-identifying                                  Cancellation outcome
                train.csv                     refund_issued   non-identifying                                        Refund outcome
                train.csv                  is_value_outlier   non-identifying                         Statistical anomaly indicator
        train_imputed.csv                          order_id direct identifier                            Unique transaction linkage
        train_imputed.csv                       customer_id direct identifier                              Customer profile linkage
        train_imputed.csv                     restaurant_id direct identifier                             Restaurant entity linkage
        train_imputed.csv                          order_ts  quasi-identifier                                 Transaction timestamp
        train_imputed.csv                              city  quasi-identifier                                Geographic information
        train_imputed.csv                             items  quasi-identifier                           Transaction characteristics
        train_imputed.csv                   order_value_inr  quasi-identifier                         Transaction value fingerprint
        train_imputed.csv                       distance_km  quasi-identifier                          Potential geographic linkage
        train_imputed.csv                     prep_time_min   non-identifying                      Operational preparation duration
        train_imputed.csv                        rider_load   non-identifying                                  Operational workload
        train_imputed.csv                           weather   non-identifying                               Environmental condition
        train_imputed.csv                      payment_mode  quasi-identifier             Payment behaviour without account details
        train_imputed.csv                        promo_used   non-identifying                             Promotion usage indicator
        train_imputed.csv                 delivery_time_min   non-identifying                         Operational delivery duration
        train_imputed.csv                         cancelled   non-identifying                                  Cancellation outcome
        train_imputed.csv                     refund_issued   non-identifying                                        Refund outcome
        train_imputed.csv                  is_value_outlier   non-identifying                         Statistical anomaly indicator

PRIVACY POLICY
Do not store identifiers in prediction logs.
Pseudonymisation replaces identifiers with substitute values that may remain linkable.
Anonymisation removes identification risk to the point that individuals are no longer reasonably identifiable.
Identifier removal alone does not establish complete anonymisation.

REPORT SAVED
reports/privacy_classification.csv

ALL PRIVACY AUDIT CHECKS PASSED
CHECK PASSED

======================================================================
Running: /opt/anaconda3/envs/zomato_project/bin/python mlops/human_oversight.py
Expected exit code: 0
======================================================================

ZOMATO HUMAN OVERSIGHT POLICY
======================================================================

THRESHOLD DERIVATION
Lower threshold: 0.11
Minimum OOF cost: 5676.734949832776
Upper threshold: 0.41
Upper threshold OOF precision: 0.5042016806722689

HUMAN OVERSIGHT POLICY TABLE
risk_band probability_range                         action  orders  actual_cancelled  actual_completed  orders_per_1000  observed_cancel_rate  assumed_intervention_unit_cost_inr  intervention_cost_per_1000  partB_error_cost_per_1000
      low          p < 0.11                      No action    2005                69              1936       838.210702              0.034414                            0.000000                    0.000000                3461.538462
   medium  0.11 <= p < 0.41 Proactive confirmation message     348                65               283       145.484950              0.186782                            2.000000                  290.969900                1774.665552
     high         p >= 0.41             Human support call      39                23                16        16.304348              0.589744                           25.000000                  407.608696                 100.334448

COST IMPLICATIONS
Part B error cost per 1000: 5336.538462
Illustrative intervention operating cost per 1000: 698.578595
Illustrative message cost: INR 2 per order
Illustrative human call cost: INR 25 per order
Intervention effectiveness has not been measured.
No actual savings or prevented cancellations are claimed.
Do not automatically cancel or penalise an order based on model scores.

POLICY VOLUME VALIDATION: PASSED
PRODUCTION FLAG PARITY: PASSED
PART B COST PARITY: PASSED

ALL HUMAN OVERSIGHT CHECKS PASSED
CHECK PASSED

ALL PART E VERIFICATION CHECKS PASSED
```

<!-- FINAL_PARTE_END -->

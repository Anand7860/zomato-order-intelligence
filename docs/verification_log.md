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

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
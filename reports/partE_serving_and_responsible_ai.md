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

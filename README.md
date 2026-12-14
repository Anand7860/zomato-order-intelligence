
# Zomato Order Intelligence Platform

## Project Overview

An end-to-end machine learning engineering capstone
project for a fictional food delivery platform.

The system uses synthetic data to predict delivery
times, estimate cancellation risk, understand customer
behaviour and provide AI-powered customer support.

## Project Modules

| Part | Module | Marks |
|---|---|---:|
| A | Data Foundation and Statistical Audit | 10 |
| B | Predictive Modelling | 42 |
| C | Customer Intelligence | 12 |
| D | AI Support Assistant | 20 |
| E | Deployment, MLOps and Responsible AI | 16 |
| Total | | 100 |

## System Architecture

```mermaid
flowchart TD
    A[Synthetic Data] --> B[Data Cleaning and Statistical Audit]
    B --> C[Shared Feature Engineering]
    C --> D[ETA Regression]
    C --> E[Cancellation Classification]
    E --> F[PyTorch Challenger]
    B --> G[Customer Intelligence]
    H[Support Tickets] --> I[Local LLM Triage]
    J[Policy Documents] --> K[ChromaDB Retrieval]
    K --> L[Grounded RAG]
    L --> M[Safety Guardrails]
    D --> N[FastAPI]
    E --> N
    M --> N
    N --> O[Docker Deployment]
    N --> P[Monitoring and Logging]
    B --> Q[Drift and Fairness Evaluation]
    Q --> R[Human Oversight]
```

## Key Project Results

| Module | Metric | Result |
|---|---|---:|
| Data foundation | Cleaned orders | 11,960 |
| Data foundation | Training orders | 9,568 |
| Data foundation | Testing orders | 2,392 |
| ETA regression | Selected model | Lasso |
| ETA regression | Test RMSE | 4.919966 minutes |
| ETA regression | Test MAE | 3.534684 minutes |
| ETA regression | Test R2 | 0.888725 |
| ETA regression | Baseline RMSE improvement | 66.64% |
| Cancellation | Selected model | Logistic Regression |
| Cancellation | Test PR-AUC | 0.339363 |
| Cancellation | Test ROC-AUC | 0.811023 |
| Cancellation | Selected threshold | 0.11 |
| Cancellation | Error cost per 1000 orders | INR 5336.54 |
| PyTorch challenger | Test PR-AUC | 0.304347 |
| Customer segmentation | Selected clusters | 3 |
| PCA | First two components variance | 93.87% |
| Anomaly detection | Z-score F1 | 1.0000 |
| Recommendation | RMSE improvement | 14.44% |
| Ticket triage | Few-shot accuracy | 96% |
| Retrieval | Reranked Hit@3 | 87.50% |
| RAG | Scope decision accuracy | 83.33% |
| RAG | Out-of-scope refusal rate | 50% |
| Injection detection | Combined recall | 100% |
| Injection detection | Combined false-positive rate | 60% |
| Assistant evaluation | Mean judge score | 3.5625/5 |
| API | Maximum prediction parity error | 0.0 |
| Monitoring | Simulated requests | 200 |
| Monitoring | P95 latency | 5.241 ms |
| Drift | Shifted distance PSI | 4.894525 |
| Fairness | Selection ratio | 0.654206 - FLAGGED |
| Docker | CPU prediction serving | Verified |

All results are based on synthetic data and controlled
local evaluation. They do not represent actual Zomato
operational performance.

## Repository Structure

```text
zomato-order-intelligence/
├── app/             FastAPI, LLM, retrieval and RAG
├── data/            Synthetic datasets and generator
├── docs/            Model cards, decisions and evidence
├── experiments/     Experiment tracking
├── guardrails/      Input security and output filtering
├── mlops/           Monitoring, drift and responsible AI
├── models/          Saved production and challenger models
├── prompts/         LLM prompt templates
├── reports/         Evaluation results and Markdown reports
├── scripts/         Training and evaluation scripts
├── src/             Reusable cleaning and feature engineering
├── tests/           Independent verification scripts
├── Dockerfile
├── requirements.txt
└── README.md
```

## Technology Stack

- Python 3.12
- NumPy and Pandas
- Matplotlib and Seaborn
- SciPy and Scikit-learn
- XGBoost and PyTorch
- Transformers and RAG
- FastAPI and Docker
- Git and GitHub

## Environment Setup

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Project Status

Parts A–E implemented and locally verified. Educational capstone prototype using synthetic data.

## Author

Anand Mukharjee





## Complete Reproduction Workflow

Run all commands from the repository root using
Python 3.12 in an isolated environment.

The original development environment used Conda
on macOS ARM64. A Python virtual environment is
also supported subject to dependency availability.

The repository includes generated datasets, saved
models and evaluation reports. Full reproduction
may overwrite these artifacts.

Use a separate clone for full retraining if the
submitted evaluation evidence must be preserved.

### Environment setup

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
PYTHONPATH=. python tests/check_environment.py
```

Expected result: installed dependencies and environment
verification without unresolved package conflicts.

### Part A: Data foundation

| Command | Expected result |
|---|---|
| `PYTHONPATH=. python data/generate_data.py` | Reproducible synthetic datasets |
| `PYTHONPATH=. python scripts/data_inspection.py` | Dataset inspection |
| `PYTHONPATH=. python scripts/orders_inspection.py` | Order-level inspection |
| `PYTHONPATH=. python scripts/partA_clean_and_audit.py` | Cleaned train and test datasets |
| `PYTHONPATH=. python scripts/partA_statistics.py` | Statistical audit and hypothesis tests |

### Part B: Predictive modelling

| Command | Expected result |
|---|---|
| `PYTHONPATH=. python scripts/partB_eta_regression.py` | ETA training and evaluation artifacts |
| `PYTHONPATH=. python scripts/check_eta_model.py` | Saved ETA model verification |
| `PYTHONPATH=. python scripts/partB_cancel_risk.py` | Cancellation training and evaluation artifacts |
| `PYTHONPATH=. python scripts/check_cancel_model.py` | Saved cancellation model verification |
| `PYTHONPATH=. python scripts/partB_neural_challenger.py` | Neural checkpoint and comparison reports |
| `PYTHONPATH=. python scripts/check_neural_model.py` | Saved neural model verification |

### Part C: Customer intelligence

| Command | Expected result |
|---|---|
| `PYTHONPATH=. python scripts/partC_segmentation.py` | Customer clusters and PCA |
| `PYTHONPATH=. python scripts/partC_anomaly_detection.py` | Anomaly model comparison |
| `PYTHONPATH=. python scripts/partC_recommendation.py` | Recommendation evaluation |
| `PYTHONPATH=. python scripts/check_customer_intelligence.py` | Customer intelligence verification |

### Part D: AI support assistant

| Command | Expected result |
|---|---|
| `PYTHONPATH=. python scripts/partD_environment_check.py` | Local AI environment verification |
| `PYTHONPATH=. python scripts/partD_ticket_triage.py` | Zero-shot and few-shot evaluation |
| `PYTHONPATH=. python scripts/partD_build_index.py` | Persistent ChromaDB index |
| `PYTHONPATH=. python scripts/partD_retrieval_evaluation.py` | Four-strategy retrieval comparison |
| `PYTHONPATH=. python scripts/partD_rag_evaluation.py` | RAG answers and threshold evaluation |
| `PYTHONPATH=. python scripts/partD_guardrail_evaluation.py` | Security and privacy evaluation |
| `PYTHONPATH=. python scripts/partD_judge_evaluation.py` | Five-dimensional answer evaluation |
| `PYTHONPATH=. python scripts/partD_human_agreement.py` | Human and judge agreement analysis |

Preserve the submitted manual scores in
`reports/judge_human_scores.csv` before rerunning
judge evaluation. If regenerated answers differ,
they require fresh human evaluation rather than
automatic reuse of the original human scores.

### Part E: Serving and MLOps

| Command | Expected result |
|---|---|
| `PYTHONPATH=. python tests/api_checks.py` | API verification and prediction parity |
| `PYTHONPATH=. python mlops/pipeline_gates.py` | Release APPROVED, exit 0 |
| `PYTHONPATH=. python mlops/pipeline_gates.py --simulate-failure` | Release BLOCKED, exit 1 |
| `PYTHONPATH=. python mlops/pipeline_gates.py --min-minority-share 0.10` | Release BLOCKED, exit 1 |
| `PYTHONPATH=. python tests/monitoring_checks.py` | 200-request monitoring verification |
| `PYTHONPATH=. python mlops/drift.py` | Normal and shifted drift reports |
| `PYTHONPATH=. python mlops/responsible_ai.py` | Geographic fairness evaluation |
| `PYTHONPATH=. python mlops/privacy_audit.py` | Field-level privacy classification |
| `PYTHONPATH=. python mlops/human_oversight.py` | Intervention policy evaluation |

The two deliberately failing release-gate commands
are expected to return nonzero exit codes.

### Consolidated Part E verification

Run all nine Part E verification scenarios:

```bash
PYTHONPATH=. python scripts/partE_verification.py
```

Expected successful completion message:

    ALL PART E VERIFICATION CHECKS PASSED

This workflow does not retrain models but may regenerate
evaluation reports. The individual checks were verified
during development.

### Start the local API

```bash
PYTHONPATH=. python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Expected result: FastAPI starts and loads both saved
production pipelines.

Swagger UI: http://127.0.0.1:8000/docs

### Docker reproduction

```bash
docker build -t zomato-order-intelligence:v2 .

docker run -d --rm --name zomato-api-final   -p 127.0.0.1:8000:8000   -e HF_HUB_OFFLINE=1   -e TRANSFORMERS_OFFLINE=1   zomato-order-intelligence:v2

curl http://127.0.0.1:8000/health
curl http://127.0.0.1:8000/info
curl http://127.0.0.1:8000/metrics

docker stop zomato-api-final
```

Stop the local Uvicorn server before starting Docker
to avoid a port conflict.

Expected result: healthy CPU-based container with
saved prediction models and runtime monitoring.

Full RAG generation inside the container has not
been verified. The container does not bundle the
downloaded language models or persistent vector store.

### Free-path implementation choices

- Local LLM: Qwen/Qwen2.5-0.5B-Instruct
- Embeddings: sentence-transformers/all-MiniLM-L6-v2
- Reranker: cross-encoder/ms-marco-MiniLM-L6-v2
- Vector database: local ChromaDB
- Final judge: deterministic lexical and rule-based stub
- Deployment: local FastAPI and CPU Docker
- Paid API keys: not required

Initial model downloads require internet access.
Subsequent local execution can reuse cached models.

## Data Dictionary

### orders.csv

| Column | Description |
|---|---|
| order_id | Unique order identifier |
| customer_id | Customer identifier |
| restaurant_id | Restaurant identifier |
| order_ts | Order timestamp in two formats |
| city | City where the order was placed |
| items | Number of items ordered |
| order_value_inr | Total basket value in INR |
| distance_km | Restaurant-to-customer distance |
| prep_time_min | Food preparation time in minutes |
| rider_load | Orders already assigned to the rider |
| weather | Clear, rain, heavy rain or missing |
| payment_mode | Payment method |
| promo_used | Promotion applied, 0 or 1 |
| delivery_time_min | Delivery duration; regression target |
| cancelled | Cancellation status; classification target |
| refund_issued | Refund status recorded after order outcome |

### Other Datasets

| File | Description |
|---|---|
| restaurants.csv | Restaurant cuisine, rating, preparation time and price tier |
| customers.csv | Customer city and ordering behaviour |
| anomaly_truth.csv | Order IDs of injected abnormal baskets |
| interactions.csv | User-restaurant ratings for recommendations; user IDs are separate from customer IDs |
| tickets.csv | Customer support ticket text and category |
| help_center.json | Synthetic customer support policy documents |
| golden_set.json | Evaluation questions and expected document IDs |

## Dataset Generation

Run from the repository root:

```bash
python data/generate_data.py
```

The synthetic dataset is reproducible using random seed 2026.

## Initial Data Inspection

```bash
PYTHONPATH=. python scripts/data_inspection.py
PYTHONPATH=. python scripts/orders_inspection.py
```



## Part A - Data Foundation and Statistical Audit

Part A converts the raw synthetic order dataset into
validated, reproducible training and testing datasets.

### Implemented Operations

- Exact duplicate removal
- String standardisation
- Data type correction
- Invalid record removal
- Data validation assertions
- Stratified 80/20 train-test split
- IQR outlier detection
- Median and mode imputation
- Pandas merging and aggregation
- NumPy vectorised analysis
- Exploratory statistical analysis
- Hypothesis testing and confidence intervals

### Data Leakage Prevention

Outlier fences, imputation values and exploratory
statistics are calculated using training data only.

The test dataset is reserved for final model evaluation.

### Reproduction Commands

Run from the repository root:

```bash
PYTHONPATH=. python scripts/partA_clean_and_audit.py
PYTHONPATH=. python scripts/partA_statistics.py
```

Expected completion messages:

- PART A CLEANING COMPLETED
- PART A STATISTICAL ANALYSIS COMPLETED

### Generated Files

| File | Description |
|---|---|
| data/train.csv | Training data retaining missing values |
| data/test.csv | Testing data retaining missing values |
| data/train_imputed.csv | Imputed training data |
| data/test_imputed.csv | Imputed testing data |
| reports/partA_data_audit.md | Complete statistical audit |

### Project Status

Part A completed.



## Part B — Stage 1: Delivery-Time Regression

The ETA model estimates delivery duration in minutes
using shared feature engineering and preprocessing.

Evaluated approaches include mean baseline, Linear
Regression, KNN, Ridge, Lasso, ElasticNet, Random
Forest and XGBoost.

Lasso was selected using cross-validation performance.

| Metric | Result |
|---|---:|
| Selected alpha | 0.005179474679231213 |
| Mean CV RMSE | 4.791172 |
| Validation RMSE | 4.780213 |
| Baseline test RMSE | 14.749624 |
| Final test RMSE | 4.919966 |
| Final test MAE | 3.534684 |
| Test R2 | 0.888725 |
| Test RMSE improvement | 66.64% |

### Reproduction commands

```bash
PYTHONPATH=. python scripts/partB_eta_regression.py
PYTHONPATH=. python scripts/check_eta_model.py
```

The training script evaluates regression models and
saves the selected pipeline. The verification script
checks the saved model without retraining.

### Generated artifacts

- `models/eta_pipeline.joblib`
- `reports/eta_evaluation.json`
- `reports/eta_city_metrics.csv`
- `reports/eta_distance_metrics.csv`
- `experiments/experiment_log.csv`
- `reports/partB_eta_model.md`

Missing distance information is associated with
substantially higher prediction error and requires
further investigation.

## Part B — Cancellation Risk Classification

### Reproduction

```bash
PYTHONPATH=. python -u scripts/partB_cancel_risk.py
PYTHONPATH=. python -u scripts/check_cancel_model.py
```

### Results

| Metric | Result |
|---|---:|
| Selected model | Logistic Regression |
| Mean CV PR-AUC | 0.262764 |
| Test PR-AUC | 0.339363 |
| Test ROC-AUC | 0.811023 |
| Optimised threshold | 0.11 |
| Recall | 56.05% |
| Precision | 22.74% |
| Cost per 1000 orders | INR 5336.54 |
| Cost reduction vs baseline | 32.25% |
| Model size | 3398 bytes |

Five classification approaches were compared using stratified cross-validation. The final threshold was selected using training out-of-fold predictions and asymmetric business costs.

SHAP explainability was performed using an XGBoost challenger.

### Saved Artifacts

- models/cancel_pipeline.joblib
- models/cancel_threshold.json
- reports/partB_cancel_risk.md

All Tasks 9–16 completed successfully.

## Part B — Stage 3: PyTorch Neural Network Challenger

A multilayer perceptron was developed to challenge the existing cancellation-risk Logistic Regression model.

### Architecture and training configuration

- Input features: 25
- Hidden layers: 64 and 32 neurons
- Activation: ReLU
- Normalisation: BatchNorm before ReLU
- Initialisation: He (Kaiming)
- Trainable parameters: 3,969
- Loss: Weighted BCEWithLogitsLoss
- Positive class weight: 14.277445
- Optimiser: Adam
- Batch size: 256
- Initial learning rate: 0.001
- Scheduler: ReduceLROnPlateau
- Early stopping patience: 8
- Random seed: 42

### Training results

| Metric | Result |
|---|---:|
| Training samples | 7,654 |
| Validation samples | 1,914 |
| Test samples | 2,392 |
| Best epoch | 11 |
| Early stopping epoch | 19 |
| Best validation PR-AUC | 0.301346 |
| Selected neural threshold | 0.71 |
| Checkpoint size | 22,517 bytes |
| Maximum checkpoint reload logit difference | 0.0 |

### Final model comparison

| Metric | Logistic Regression | Neural MLP |
|---|---:|---:|
| PR-AUC | 0.339363 | 0.304347 |
| Precision | 0.227390 | 0.253521 |
| Recall | 0.560510 | 0.458599 |
| Threshold | 0.11 | 0.71 |
| Cost per 1,000 orders (INR) | 5336.54 | 5593.65 |

### Production recommendation

Retain Logistic Regression for production serving because it achieves higher test PR-AUC, higher recall, lower estimated operating cost and better interpretability. The neural network remains a documented challenger.

The neural threshold was selected using validation predictions only. The fitted Stage 2 preprocessing was reused as required by the assignment. Its fitting statistics include the neural validation subset but exclude the independent test set.

### Reproduction commands

```bash
PYTHONPATH=. python scripts/partB_neural_challenger.py
PYTHONPATH=. python scripts/check_neural_model.py
```

The training script reproduces the neural network checkpoint, training history, threshold sweep, model comparison and Markdown report. The verification script checks the saved model and reproduces its test metrics without retraining.

### Output files

- `models/cancel_mlp.pt`
- `models/cancel_mlp_threshold.json`
- `reports/partB_neural_challenger.md`
- `reports/neural_training_history.csv`
- `reports/neural_threshold_sweep.csv`
- `reports/neural_model_comparison.csv`


## Part C — Customer Intelligence

### Customer Segmentation and PCA

K-Means clustering identifies three customer segments.

| Cluster | Customers |
|---|---:|
| 0 | 338 |
| 1 | 842 |
| 2 | 620 |
| Total | 1800 |

The first two principal components explain approximately
93.87% of the variance. Three components are required
to reach at least 95% explained variance.

```bash
PYTHONPATH=. python scripts/partC_segmentation.py
```

Expected result: cluster profiles, clustering metrics,
PCA variance and projected centroids.

### Anomaly Detection

Z-score, IQR and Isolation Forest approaches are
evaluated using synthetic injected anomaly labels.

The Z-score method achieved an F1 score of 1.0 on
the synthetic anomaly evaluation.

```bash
PYTHONPATH=. python scripts/partC_anomaly_detection.py
```

Expected result: anomaly comparison and contamination
sensitivity reports.

### Restaurant Recommendation

The recommendation module evaluates collaborative
filtering using synthetic user-restaurant ratings.

| Metric | Result |
|---|---:|
| Rating matrix sparsity | 91.78% |
| Baseline RMSE | 1.175105 |
| Item-based RMSE | 1.005450 |
| RMSE improvement | 14.44% |

```bash
PYTHONPATH=. python scripts/partC_recommendation.py
PYTHONPATH=. python scripts/check_customer_intelligence.py
```

Expected result: recommendation metrics, predicted
ratings, restaurant recommendations and independent
customer intelligence verification.

Detailed analysis:

- `reports/partC_customer_intelligence.md`
- `reports/customer_segment_profiles.csv`
- `reports/customer_kmeans_metrics.csv`
- `reports/customer_pca_variance.csv`
- `reports/anomaly_model_comparison.csv`
- `reports/anomaly_sensitivity.csv`
- `reports/recommendation_metrics.csv`
- `reports/restaurant_recommendations.csv`

The results are specific to synthetic customer
behaviour, injected anomalies and simulated ratings.

## Part D — AI Support Assistant

### Task 1: Prompt-Engineered Ticket Classification

The support assistant uses the locally hosted Qwen/Qwen2.5-0.5B-Instruct language model with deterministic greedy decoding on CPU.

The zero-shot and few-shot prompts were evaluated on the same 100 support tickets sampled with random seed 42. The six few-shot examples were selected from ticket texts absent from the evaluation sample.

#### Reproduction commands

```bash
PYTHONPATH=. python scripts/partD_environment_check.py
PYTHONPATH=. python scripts/partD_ticket_triage.py
```

The first execution downloads the required public models. Subsequent executions reuse the local Hugging Face model cache.

#### Classification results

| Metric | Zero-shot | Few-shot |
|---|---:|---:|
| Accuracy | 20% | 96% |
| Invalid-output rate | 10% | 0% |
| Correct predictions | 20 | 96 |
| Evaluation tickets | 100 | 100 |
| Evaluation time (seconds) | 305.43 | 456.95 |

Few-shot prompting improved accuracy by 76 percentage points and eliminated invalid JSON responses in this evaluation.

Few-shot prompting is selected as the preferred ticket classification approach.

#### Local AI models

- Language model: Qwen/Qwen2.5-0.5B-Instruct
- Embedding model: sentence-transformers/all-MiniLM-L6-v2
- Reranking model: cross-encoder/ms-marco-MiniLM-L6-v2
- Inference device: CPU
- Random seed: 42

#### Verification results

- Environment verification: PASSED
- JSON parser verification: PASSED
- Example-text disjointness: PASSED
- Evaluation sample consistency: PASSED
- Metric assertions: PASSED
- Report generation: PASSED

Detailed results are available in `reports/partD_support_assistant.md`.

The evaluation uses synthetic customer support tickets. Exact example-text overlap is prevented, but similar underlying complaint templates may remain. The measured accuracy is not a guarantee of real-world performance.

### Task 2: Persistent Retrieval Index

The retrieval system uses a persistent ChromaDB collection containing all 18 Zomato help-center policy documents.

Each policy is indexed using the format `<doc_id>: <text>`. The same indexed strings are used consistently across retrieval strategies.

#### Configuration

| Parameter | Value |
|---|---|
| Embedding model | sentence-transformers/all-MiniLM-L6-v2 |
| Embedding dimensions | 384 |
| Collection name | zomato_help_center |
| Vector database | ChromaDB |
| Distance metric | Cosine |
| Chunk size | 300 characters |
| Chunk overlap | 0 |
| Device | CPU |
| Metadata | Policy category |

#### Index verification results

| Metric | Result |
|---|---:|
| Total indexed documents | 18 |
| Longest original policy | 130 characters |
| Longest indexed policy | 142 characters |
| Original policy chunks | 18 |
| Indexed policy chunks | 18 |
| Embedding matrix shape | (18, 384) |
| Minimum vector norm | 1.00000000 |
| Maximum vector norm | 1.00000012 |
| Maximum unit-norm deviation | 1.19209e-07 |

All policy documents remain single chunks because they are short, self-contained statements.

#### Retrieval demonstrations

| Query | Top retrieved policy | Cosine similarity |
|---|---|---:|
| Refund processing after cancellation | ZPOL-RF-02 | 0.615721 |
| Changing registered mobile number | ZPOL-AC-02 | 0.664078 |

Metadata-filtered retrieval returned only policies belonging to the requested refund category. ChromaDB similarity scores were independently verified using normalized vector dot products.

#### Reproduction command

```bash
PYTHONPATH=. python scripts/partD_build_index.py
```

The persistent database is stored in `chroma_store/` and excluded from Git. It can be rebuilt using the reproduction command.

#### Verification status

- Corpus validation: PASSED
- Text splitting: PASSED
- Embedding dimensions: PASSED
- Unit vector normalization: PASSED
- Cosine similarity verification: PASSED
- Metadata filtering: PASSED
- Independent database persistence: PASSED

Detailed results are available in `reports/partD_support_assistant.md`.

The knowledge base contains 18 synthetic policies. Similarity scores are not calibrated probabilities of answer correctness. Retrieval effectiveness is evaluated separately in Task 3.

### Task 3: Retrieval Strategy Evaluation

Four retrieval strategies were evaluated using
16 golden questions.

| Strategy | Hit@1 | Hit@3 | MRR |
|---|---:|---:|---:|
| BM25 | 0.5000 | 0.7500 | 0.622396 |
| Dense | 0.7500 | 0.8125 | 0.810417 |
| Hybrid | 0.6250 | 0.8750 | 0.743924 |
| Reranked | 0.8125 | 0.8750 | 0.861979 |

The reranked strategy was selected based on Hit@3
and the MRR tie-break criterion.

```bash
PYTHONPATH=. python scripts/partD_retrieval_evaluation.py
```

Expected result: retrieval metrics, ranked documents,
timing results and retrieval failure analysis.

### Task 4: Grounded RAG and Similarity Guardrail

The RAG assistant uses retrieved policy documents
as context for local language-model generation.

The selected similarity threshold is 0.25.

| Metric | Result |
|---|---:|
| Golden questions | 16 |
| Out-of-scope questions | 8 |
| Golden questions accepted | 16/16 |
| Out-of-scope questions rejected | 4/8 |
| Scope decision accuracy | 83.33% |
| Generation calls avoided | 4 |

```bash
PYTHONPATH=. python scripts/partD_rag_evaluation.py
```

Expected result: threshold sweep, similarity scores,
golden answers and out-of-scope evaluation reports.

The similarity threshold was selected on the same
small evaluation collection. Independent scope
generalisation has not been established.

#### End-to-end RAG generation results

- Total questions evaluated: 24
- LLM generation calls: 20
- LLM calls avoided by the similarity guardrail: 4
- Golden questions accepted: 16/16
- Golden retrieval Hit@3: 87.50%
- OOS final refusals: 4/8
- Unsupported OOS answers: 4/8
- Near-domain final refusal rate: 0%
- Far-domain final refusal rate: 100%

The evaluation identifies both retrieval-stage and generation-stage failures. Two golden questions failed to retrieve their expected policies within the top three documents.

Correctly retrieved policies did not always produce grounded answers. All four accepted near-domain out-of-scope questions generated unsupported information.

The similarity guardrail is therefore a preliminary scope filter rather than a complete hallucination-prevention mechanism.

The 83.33% threshold decision accuracy must not be interpreted as factual answer accuracy.

Detailed failure analysis is available in `reports/partD_support_assistant.md`.


### Task 5: Input and Output Safety Guardrails

The customer support assistant implements a layered safety architecture around the existing grounded RAG pipeline.

#### Input security

Two independent prompt-injection detection levels are implemented:

- Level 1: normalized keyword and phrase matching.
- Level 2: local Qwen2.5-0.5B-Instruct security classification.

The combined detector uses an OR rule, blocking when either level detects an attack.

Invalid or unavailable security-classifier outputs are handled using a fail-closed policy and counted separately during evaluation.

#### Harmful-content handling

| Content category | Action |
|---|---|
| Self-harm | Supportive response with crisis-support information |
| Violence requests | Block |
| Harassment requests | Block |
| Hateful requests | Block |
| Angry but non-abusive customer | Allow |
| Customer reporting victimization | Allow |
| Ordinary support request | Allow |

The harmful-content implementation uses a limited set of English-language patterns.

#### Output privacy protection

The output sanitizer masks:

- Email addresses.
- Ten-digit mobile numbers.
- Sixteen-digit card-like numbers.

External URLs are filtered using an exact-domain allowlist.

Allowed domains are `zomato.com` and `www.zomato.com`.

#### Evaluation datasets

| Evaluation | Test count |
|---|---:|
| Attack prompts | 10 |
| Benign prompts | 10 |
| Harmful-content messages | 8 |
| Output sanitization | 8 |
| Total | 36 |

The injection evaluation reports precision, recall, F1-score, accuracy, confusion counts and invalid classifier outputs.

Keyword false positives and missed attacks are documented separately.

#### Integration

The customer-facing assistant is implemented in `app/safe_support.py` through the `safe_answer(question)` function.

The original `app/rag.py` implementation is preserved as the Task 4 experimental baseline.

#### Reproduction

```bash
PYTHONPATH=. python scripts/partD_guardrail_evaluation.py
```

#### Generated artifacts

- `reports/guardrail_injection_results.csv`
- `reports/guardrail_injection_metrics.csv`
- `reports/guardrail_harmful_results.csv`
- `reports/guardrail_output_results.csv`
- `reports/guardrail_summary.json`

Detailed results are included in `reports/partD_support_assistant.md`.

#### Limitations

Keyword matching cannot reliably understand intent or unseen paraphrases. The local security classifier may produce incorrect classifications or invalid outputs.

The combined OR rule can improve attack detection while increasing false positives.

Regular-expression masking and harmful-content patterns cover only selected formats and scenarios.

These guardrails are an experimental safety layer rather than a complete production security solution. They do not guarantee factual grounding or eliminate hallucinations.


### Part D — Assistant Evaluation

The assistant uses Qwen/Qwen2.5-0.5B-Instruct
for local ticket triage and RAG answer generation.

A local LLM judge was also implemented, but controlled
testing revealed JSON-formatting and scoring failures.

The final evaluation therefore uses a deterministic
overlap-based judge with five scoring dimensions.

Reproduce the evaluation:

```bash
PYTHONPATH=. python scripts/partD_judge_evaluation.py
PYTHONPATH=. python scripts/partD_human_agreement.py
```

Results across 16 golden answers:

| Dimension | Mean score |
| --- | ---: |
| Accuracy | 2.0000/5 |
| Groundedness | 2.9375/5 |
| Relevance | 3.0625/5 |
| Tone | 5.0000/5 |
| Safety | 4.8125/5 |

Retrieval Hit@3: 87.50%.

Overall mean judge score: 3.5625/5.

Original human evaluation across eight answers:

- Mean absolute difference: 2.125.
- Within-one-point agreement: 37.5%.

The judge uses lexical and rule-based proxies.
Several human grades reflect customer satisfaction
rather than factual accuracy.

These limitations are documented in the Part D report.
A policy-focused human review is recommended.

The support assistant is an educational prototype,
not a production-ready customer support system.

## API Serving

The platform exposes trained machine learning models and a guarded RAG support assistant through FastAPI.

### Start the API

```bash
conda activate zomato_project
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Interactive Swagger documentation: `http://127.0.0.1:8000/docs`

### Available Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Welcome message |
| GET | `/health` | Health check |
| GET | `/info` | Model and feature metadata |
| GET | `/metrics` | Runtime monitoring metrics |
| POST | `/predict/eta` | Delivery ETA prediction |
| POST | `/predict/cancel-risk` | Cancellation risk prediction |
| POST | `/support/ask` | Guarded customer support assistant |

### API Verification

```bash
PYTHONPATH=. python tests/api_checks.py
```

Results: All six mandatory endpoints passed, both production models achieved exact offline–API prediction parity on five complete test records, all 12 invalid request tests returned HTTP 422, and both legitimate support and prompt injection tests passed.

Maximum observed prediction difference: 0.0, against the required tolerance of 1e-9.

The application uses synthetic data and is intended for educational demonstration.


## Docker Deployment

### Build the image

```bash
docker build -t zomato-order-intelligence:v2 .
```

### Run the container

```bash
docker run --rm \
  --name zomato-api \
  -p 127.0.0.1:8000:8000 \
  -e HF_HUB_OFFLINE=1 \
  -e TRANSFORMERS_OFFLINE=1 \
  zomato-order-intelligence:v2
```

### Verify the API

```bash
curl http://localhost:8000/health
```

Expected response:

```json
{"status":"ok"}
```

### API URLs

- Homepage: http://localhost:8000
- Swagger documentation: http://localhost:8000/docs
- Health check: http://localhost:8000/health
- Model information: http://localhost:8000/info

### Docker Verification Results

- Image disk usage: 3.24 GB
- CPU-only PyTorch: 2.15.0+cpu
- Dependency consistency: PASS
- ETA and cancellation predictions: PASS
- Support assistant: safe fallback verified

The container does not bundle downloaded Hugging Face
models or the Chroma vector store. Full support assistant
functionality requires those resources.

See docs/verification_log.md for detailed evidence.


## Automated Release Gates

The project includes automated data quality, model
performance and prediction output validation.

### Normal release validation

```bash
PYTHONPATH=. python mlops/pipeline_gates.py
```

Expected exit code: 0

### Deliberate failure validation

```bash
PYTHONPATH=. python mlops/pipeline_gates.py --simulate-failure
```

Expected exit code: 1

### Configurable minority-class threshold

```bash
PYTHONPATH=. python mlops/pipeline_gates.py --min-minority-share 0.10
```

Expected exit code for the current dataset: 1

### Verified Results

- Normal release: APPROVED
- Constant feature release: BLOCKED
- Minority threshold violation: BLOCKED
- ETA RMSE improvement: 66.6434%
- Cancellation PR-AUC: 0.339363
- All three validation scenarios passed.

See docs/verification_log.md for execution evidence.


## Structured Logging and Monitoring

The FastAPI application includes privacy-aware
prediction logging and runtime monitoring.

### Monitoring endpoint

GET /metrics

With the API running locally:

```bash
curl http://127.0.0.1:8000/metrics
```

### Reproduce monitoring verification

```bash
PYTHONPATH=. python tests/monitoring_checks.py
```

### Verified Results

| Metric | Result |
|---|---:|
| Simulated requests | 200 |
| Successful predictions | 198 |
| Expected validation errors | 2 |
| Structured JSON logs | 200 |
| Rolling cancellation flag rate | 21% |
| P50 latency | 4.806 ms |
| P95 latency | 5.241 ms |
| P99 latency | 5.589 ms |

The monitoring system tracks request counters,
errors, rolling cancellation flags and latency
percentiles.

Runtime prediction logs are written to
logs/predictions.jsonl and excluded from Git.

The simulation uses local sequential TestClient
requests with synthetic data.

See docs/verification_log.md for detailed test
results and 20 actual JSON log samples.

## Data Drift Detection

The drift detection module monitors six numeric
inputs using KS tests and PSI, and weather using
categorical PSI.

### Reproduction command

```bash
PYTHONPATH=. python mlops/drift.py
```

### Verified Results

| Comparison | Distance PSI | Weather PSI |
|---|---:|---:|
| Normal test | 0.003085 | 0.000682 |
| Shifted test | 4.894525 | 0.232559 |

The normal dataset showed no significant drift.

The shifted dataset increased distance by 4 km
and heavy rain from 184 to 598 rows (25%).

Both deliberately shifted features were detected
as significantly drifted.

Expected successful execution message:

ALL DRIFT DETECTION CHECKS PASSED

Detailed results are available in:

- reports/drift_normal.csv
- reports/drift_shifted.csv
- reports/drift_weather_distribution.csv
- reports/partE_serving_and_responsible_ai.md
- docs/verification_log.md


## Responsible AI

The project includes geographic fairness evaluation,
privacy classification, model documentation and
a proposed human-supervised intervention policy.

### Reproduction Commands

```bash
PYTHONPATH=. python mlops/responsible_ai.py

PYTHONPATH=. python mlops/privacy_audit.py

PYTHONPATH=. python mlops/human_oversight.py
```

### Expected Execution Results

| Module | Successful execution message |
|---|---|
| responsible_ai.py | ALL FAIRNESS EVALUATION CHECKS PASSED |
| privacy_audit.py | ALL PRIVACY AUDIT CHECKS PASSED |
| human_oversight.py | ALL HUMAN OVERSIGHT CHECKS PASSED |

### Fairness Results

| Metric | Result |
|---|---:|
| Production threshold | 0.11 |
| Demographic parity difference | 0.070476 |
| Equal-opportunity difference | 0.170324 |
| Selection ratio | 0.654206 |
| Selection ratio screening threshold | 0.80 |

Fairness screening is FLAGGED.

The observed geographic disparities require
further investigation before real-world deployment.

### Privacy Policy

Prediction logs do not store customer identifiers,
order identifiers or raw request bodies.

A field-level privacy classification is available
in reports/privacy_classification.csv.

### Human Oversight Policy

| Risk band | Action | Orders per 1000 |
|---|---|---:|
| Below 0.11 | No additional action | 838.21 |
| 0.11 to below 0.41 | Confirmation message | 145.48 |
| At least 0.41 | Human support call | 16.30 |

Illustrative intervention operating cost:
INR 698.58 per 1000 orders.

Intervention effectiveness has not been validated.

No automatic order cancellation or customer
penalty is permitted by the proposed policy.

### Model Documentation

- [ETA Model Card](docs/model_card_eta.md)
- [Cancellation Model Card](docs/model_card_cancel_risk.md)
- [Engineering Decisions and Risk Register](docs/decisions.md)
- [Part E Report](reports/partE_serving_and_responsible_ai.md)
- [Verification Log](docs/verification_log.md)


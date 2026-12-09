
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

Development in progress.

## Author

Anand Mukharjee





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
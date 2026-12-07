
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

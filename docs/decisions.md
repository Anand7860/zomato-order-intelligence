# Engineering Decision Records

Project: Zomato Order Intelligence Platform

Developer: Anand Mukharjee

## ADR-001 - Shared Feature Engineering Pipeline

### Context

Training and serving must apply consistent
feature transformations.

### Decision

Use src.features.build_features inside saved
scikit-learn pipelines for training and serving.

### Consequence

Reduces training-serving skew and improves
reproducibility.

The serving environment must retain compatible
dependencies and restaurant reference data.

## ADR-002 - Lasso as Production ETA Model

### Context

ETA prediction requires accurate and efficient
regression with reproducible model selection.

### Decision

Select Lasso using cross-validation RMSE.

### Consequence

The model is lightweight and interpretable.

However, linear assumptions may limit performance
on complex nonlinear relationships.

## ADR-003 - Cost-Sensitive Cancellation Threshold

### Context

Cancellation events are rare and false negatives
have higher assumed costs than false positives.

### Decision

Select Logistic Regression with a threshold
of 0.11 using training out-of-fold cost.

### Consequence

Modeled error cost is reduced compared with
the default threshold of 0.50.

More completed orders are incorrectly flagged,
increasing potential intervention burden.

## ADR-004 - Retrieval-Augmented Support Assistant

### Context

Customer support answers should be grounded
in the supplied policy knowledge base.

### Decision

Use reranked retrieval with a similarity
threshold and a local language model.

### Consequence

Retrieval improves access to relevant policy
documents but does not guarantee factual answers.

Near-domain out-of-scope questions remain a
documented limitation.

## ADR-005 - Fail-Closed Security Guardrails

### Context

Prompt injection and harmful requests may
compromise assistant behaviour.

### Decision

Combine keyword and model-based input checks
using OR logic and apply output sanitisation.

### Consequence

All tested injection attacks were detected
in the selected evaluation set.

The combined false-positive rate was 60%,
so legitimate requests may also be blocked.

The small evaluation set and prompt overlap
limit generalisation claims.

## ADR-006 - CPU-Based Container Deployment

### Context

The project should run without dedicated GPU
hardware and support reproducible deployment.

### Decision

Serve saved models through FastAPI using
a CPU-compatible Docker environment.

### Consequence

Deployment is portable and does not require
CUDA hardware.

Container size and language model resource
requirements remain operational constraints.

Full RAG functionality inside the container
requires separately available model resources.

## ADR-007 - Human-Supervised Cancellation Policy

### Context

Model predictions contain errors and geographic
fairness screening identified disparities.

### Decision

Use three risk bands with human review for
high-risk orders.

Do not permit autonomous cancellation or
customer penalties.

### Consequence

Human oversight reduces the risk of unsupported
automated decisions.

Additional messaging and human review introduce
operating costs.

Actual intervention effectiveness remains unvalidated.

# Risk Register

Likelihood and impact ratings are qualitative
engineering assessments, not measured probabilities.

| ID | Risk | Likelihood | Impact | Mitigation | Status |
|---|---|---|---|---|---|
| R01 | Geographic fairness disparity | High | High | Validation-based reweighting and city monitoring | Open |
| R02 | ETA errors when distance is missing | High | Medium | Input validation and uncertainty communication | Partially mitigated |
| R03 | Feature distribution drift | Medium | High | KS and PSI monitoring with retraining policy | Partially mitigated |
| R04 | Incorrect support answers | High | High | Retrieval grounding, evaluation and human escalation | Open |
| R05 | Prompt injection | Medium | High | Two-level input security checks | Partially mitigated |
| R06 | Legitimate support requests blocked | High | Medium | Improve security classifier and expand benign evaluation | Open |
| R07 | Personal data leakage | Medium | High | Log allowlist and output sanitisation | Partially mitigated |
| R08 | Excessive cancellation interventions | Medium | Medium | Risk bands, human review and contact monitoring | Open |
| R09 | Missing language model resources | Medium | High | Fail-closed handling and deployment resource validation | Partially mitigated |
| R10 | Training-serving inconsistency | Low | High | Shared pipelines and prediction parity tests | Mitigated in tested environment |
| R11 | Synthetic-to-real performance gap | High | High | Validate using representative real-world data before rollout | Open |
| R12 | Process-local monitoring limitations | Medium | Medium | Centralised metrics and durable logging for production | Open |

## Review Policy

Review open risks before any real-world deployment.

Reassess risks after retraining, model upgrades,
changes to support policies or major input drift.

Fairness, privacy and support reliability require
explicit review before production promotion.


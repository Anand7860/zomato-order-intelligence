
# Qwen Judge Smoke Test

Model: Qwen/Qwen2.5-0.5B-Instruct

## JSON parser verification

All 11 parser validation tests passed.

## Model evaluation

| Example | Strict JSON valid | Raw accuracy score |
|---|---|---:|
| Correct answer | No | 5 |
| Partially correct answer | No | 1 |
| Incorrect answer | No | 1 |

Valid strict JSON outputs: 0/3.

All responses contained Markdown code fences.

The raw scores were extracted for diagnostic
inspection only and were not accepted as valid
judge outputs.

## Quality failure

The partially correct and incorrect answers
received identical accuracy scores.

Several reasons contradicted their associated
scores or described facts absent from the answer.

## Decision

Retain the original LLM judge implementation
for reproducibility.

Use the deterministic overlap-based judge for
the final golden-answer evaluation.

Local model inference is available, but its
observed judge quality is unreliable.

The deterministic judge is a lexical and
rule-based proxy, not a semantic evaluator.

Its agreement with human grading will be
measured separately on eight golden answers.

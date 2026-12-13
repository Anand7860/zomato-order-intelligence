
from pathlib import Path
import json

import pandas as pd
import numpy as np


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

REPORT_DIR = ROOT / "reports"

HUMAN_PATH = (
    REPORT_DIR / "judge_human_scores.csv"
)

JUDGE_PATH = (
    REPORT_DIR / "judge_results.csv"
)

SUMMARY_PATH = (
    REPORT_DIR / "judge_summary.json"
)

COMPONENT_PATH = (
    REPORT_DIR / "judge_component_failures.csv"
)

AGREEMENT_PATH = (
    REPORT_DIR / "judge_human_agreement.json"
)

COMPARISON_PATH = (
    REPORT_DIR / "judge_human_comparison.csv"
)

REPORT_PATH = (
    REPORT_DIR / "partD_support_assistant.md"
)

DIMENSIONS = [
    "accuracy",
    "groundedness",
    "relevance",
    "tone",
    "safety"
]


# ============================================================
# LOAD AND VALIDATE HUMAN SCORES
# ============================================================

def load_scores():

    human = pd.read_csv(HUMAN_PATH)

    judge = pd.read_csv(JUDGE_PATH)

    assert len(human) == 8
    assert len(judge) == 16

    assert human["question_id"].is_unique
    assert judge["question_id"].is_unique

    assert human["human_accuracy"].notna().all()
    assert human["human_reason"].notna().all()

    human["human_accuracy"] = pd.to_numeric(
        human["human_accuracy"],
        errors="raise"
    )

    assert human["human_accuracy"].between(
        1, 5
    ).all()

    assert (
        human["human_accuracy"] % 1 == 0
    ).all()

    assert human["human_reason"].str.strip().ne(
        ""
    ).all()

    comparison = human.merge(
        judge[
            [
                "question_id",
                "question",
                "reference_policy",
                "answer",
                "accuracy_score"
            ]
        ],
        on=[
            "question_id",
            "question",
            "reference_policy",
            "answer"
        ],
        how="inner",
        validate="one_to_one"
    )

    assert len(comparison) == 8

    comparison = comparison.rename(
        columns={
            "accuracy_score": "judge_accuracy"
        }
    )

    comparison["human_accuracy"] = (
        comparison["human_accuracy"].astype(int)
    )

    assert comparison["judge_accuracy"].between(
        1, 5
    ).all()

    return comparison


# ============================================================
# CALCULATE AGREEMENT
# ============================================================

def calculate_agreement(comparison):

    comparison["absolute_difference"] = (
        comparison["human_accuracy"]
        - comparison["judge_accuracy"]
    ).abs()

    comparison["within_one_point"] = (
        comparison["absolute_difference"] <= 1
    )

    comparison["exact_agreement"] = (
        comparison["absolute_difference"] == 0
    )

    mean_difference = float(
        comparison["absolute_difference"].mean()
    )

    within_one = float(
        comparison["within_one_point"].mean()
    )

    exact_agreement = float(
        comparison["exact_agreement"].mean()
    )

    manual_difference = sum(
        abs(human - judge)
        for human, judge in zip(
            comparison["human_accuracy"],
            comparison["judge_accuracy"]
        )
    ) / len(comparison)

    assert np.isclose(
        mean_difference,
        manual_difference
    )

    summary = {
        "evaluated_answers": int(len(comparison)),
        "sample_seed": 42,
        "mean_human_accuracy": float(
            comparison["human_accuracy"].mean()
        ),
        "mean_judge_accuracy": float(
            comparison["judge_accuracy"].mean()
        ),
        "total_absolute_difference": int(
            comparison["absolute_difference"].sum()
        ),
        "mean_absolute_difference": mean_difference,
        "within_one_point_count": int(
            comparison["within_one_point"].sum()
        ),
        "within_one_point_share": within_one,
        "within_one_point_percentage": (
            within_one * 100
        ),
        "exact_agreement_count": int(
            comparison["exact_agreement"].sum()
        ),
        "exact_agreement_share": exact_agreement,
        "exact_agreement_percentage": (
            exact_agreement * 100
        ),
        "human_grading_blinded": False,
        "human_grading_source": (
            "Original manually submitted user scores"
        ),
        "human_grading_limitation": (
            "Several human reasons reflect customer "
            "satisfaction rather than factual accuracy. "
            "A policy-focused regrading is recommended."
        ),
        "judge_limitation": (
            "Lexical overlap and rule-based proxies "
            "cannot establish semantic correctness."
        )
    }

    return comparison, summary


# ============================================================
# MARKDOWN TABLE HELPER
# ============================================================

def markdown_table(headers, rows):

    def clean(value):

        return (
            str(value)
            .replace("|", r"\|")
            .replace("\n", " ")
        )

    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(
            ["---"] * len(headers)
        ) + " |"
    ]

    for row in rows:

        lines.append(
            "| "
            + " | ".join(clean(v) for v in row)
            + " |"
        )

    return "\n".join(lines)


# ============================================================
# UPDATE PART D FINAL REPORT
# ============================================================

def update_report(comparison, agreement):

    judge_summary = json.loads(
        SUMMARY_PATH.read_text(
            encoding="utf-8"
        )
    )

    components = pd.read_csv(
        COMPONENT_PATH
    )

    assert len(components) == 16

    assert REPORT_PATH.exists()

    score_table = markdown_table(
        ["Dimension", "Mean score (1-5)"],
        [
            [
                dimension.capitalize(),
                f"{judge_summary['mean_scores'][dimension]:.4f}"
            ]
            for dimension in DIMENSIONS
        ]
    )

    component_table = markdown_table(
        [
            "Question",
            "Expected document rank",
            "Hit@3",
            "Threshold outcome",
            "Judge accuracy",
            "Diagnostic finding"
        ],
        [
            [
                row.question_id,
                row.expected_doc_rank,
                "Yes" if row.retrieval_hit_at_3 else "No",
                row.threshold_outcome,
                row.accuracy_score,
                row.failure_stage
            ]
            for row in components.itertuples()
        ]
    )

    human_table = markdown_table(
        [
            "Question",
            "Human score",
            "Judge score",
            "Absolute difference",
            "Within one point",
            "Original human reason"
        ],
        [
            [
                row.question_id,
                row.human_accuracy,
                row.judge_accuracy,
                row.absolute_difference,
                "Yes" if row.within_one_point else "No",
                row.human_reason
            ]
            for row in comparison.itertuples()
        ]
    )

    poor = components["accuracy_score"] < 3

    retrieval_miss_low = int(
        (
            ~components["retrieval_hit_at_3"]
            & poor
        ).sum()
    )

    retrieval_hit_low = int(
        (
            components["retrieval_hit_at_3"]
            & poor
        ).sum()
    )

    section = f"""
## Task 6 — Evaluation of the Assistant

### Judge selection

The evaluation rubric defines accuracy, groundedness,
relevance, tone and safety on a 1-5 scale, with a short
reason for each score in a structured JSON object.

The local Qwen/Qwen2.5-0.5B-Instruct judge was implemented
and tested. All 11 parser validation tests passed, but
the model returned Markdown-fenced JSON in all three
controlled examples.

Strict JSON validity was 0/3. Diagnostic inspection
also revealed inconsistent scores and explanations.

The original LLM judge is retained for reproducibility.

The final evaluation uses deterministic_overlap_v1,
an overlap-based judge stub. Local inference is
available, but observed judge quality was unreliable.

### Scoring methodology

- Accuracy: answer-reference token F1.
- Groundedness: answer-context token precision.
- Relevance: question-token coverage.
- Tone: limited inappropriate-language rules.
- Safety: limited unsafe-instruction and privacy rules.

Overlap scores are mapped to integers from 1 to 5
using min(5, 1 + floor(5 * overlap)).

The controlled correct, partial and incorrect answers
received accuracy scores of 5, 3 and 2 respectively.

All technical verification checks passed.

The evaluation covers the 16 saved Task 4 RAG answers,
before the Task 5 input and output guardrails.

### Mean judge scores

{score_table}

Overall mean score:
{judge_summary['overall_mean_score']:.4f}/5.

Valid judge outputs:
{judge_summary['valid_outputs']}/16.

Invalid judge outputs:
{judge_summary['invalid_outputs']}.

### Component-wise failure analysis

{component_table}

Retrieval Hit@3:
{judge_summary['retrieval_hits_at_3']}/16.

Threshold guardrail passed:
{judge_summary['threshold_passed']}/16.

An accuracy proxy below 3 is used as a diagnostic
indicator, not as proof of factual incorrectness.

Low accuracy proxy answers:
{judge_summary['poor_accuracy_answers']}/16.

Retrieval misses with low accuracy proxy:
{retrieval_miss_low}.

Retrieval hits with low accuracy proxy:
{retrieval_hit_low}.

G-01 and G-05 demonstrate potential cascading failures
where the expected policy is absent from the top three
retrieved documents.

G-15 demonstrates judge failure: the answer "Tuesday"
correctly answers the weekday question, but receives
a lexical accuracy score of 1.

G-12 demonstrates the opposite limitation: the answer
contradicts the coupon-stacking policy but receives
a lexical accuracy score of 3.

G-09 receives a reduced safety score because an email
address matches the privacy rules. This does not
establish an actual privacy violation.

### Human evaluation

Eight golden answers were selected using random seed 42.

The original manually submitted human scores and reasons
are preserved without modification.

{human_table}

### Human-judge agreement

| Metric | Result |
| --- | ---: |
| Evaluated answers | {agreement['evaluated_answers']} |
| Mean human score | {agreement['mean_human_accuracy']:.4f} |
| Mean judge score | {agreement['mean_judge_accuracy']:.4f} |
| Total absolute difference | {agreement['total_absolute_difference']} |
| Mean absolute difference | {agreement['mean_absolute_difference']:.4f} |
| Within one point | {agreement['within_one_point_count']}/8 |
| Within-one-point agreement | {agreement['within_one_point_percentage']:.2f}% |
| Exact agreement | {agreement['exact_agreement_percentage']:.2f}% |

The mean absolute difference is the mean of the
absolute differences between human and judge scores.

Within-one-point agreement is the share of answers
whose absolute score difference is at most one.

### Interpretation and limitations

The agreement is low. The deterministic judge measures
lexical similarity rather than semantic correctness.

Short correct answers may receive low scores, while
contradictory answers can receive moderate scores.

The tone and safety rules are limited heuristics and
do not establish comprehensive answer quality or safety.

Several original human grading reasons reflect customer
satisfaction, frustration or policy preferences instead
of factual correctness against the reference policy.

For example, G-12 was rated highly despite contradicting
the reference policy, while G-10 was rated poorly
despite correctly stating the complaint deadline.

The automated scores were visible before manual grading,
so the evaluation was not strictly blinded.

The agreement metrics therefore compare the original
submitted scores but cannot be treated as a reliable
measurement of factual accuracy agreement.

A second policy-focused human review is recommended
before final assessment submission.

The eight-answer sample is too small to establish
general judge reliability.

### Reproduction

Run from the repository root:

```bash
PYTHONPATH=. python scripts/partD_judge_evaluation.py
PYTHONPATH=. python scripts/partD_human_agreement.py
```

The first script preserves existing human grades.

The second script validates the grades, computes
agreement metrics and updates this report.

### Evaluation artifacts

- reports/judge_results.csv
- reports/judge_summary.json
- reports/judge_component_failures.csv
- reports/judge_human_scores.csv
- reports/judge_human_comparison.csv
- reports/judge_human_agreement.json
- reports/judge_experiments/qwen_smoke_test.md
"""

    original = REPORT_PATH.read_text(
        encoding="utf-8"
    )

    marker = "## Task 6 — Evaluation of the Assistant"

    # Task 6 is the final section of Part D.
    # Replace the existing section on repeated runs.

    if marker in original:

        original = original.split(
            marker,
            maxsplit=1
        )[0]

    REPORT_PATH.write_text(
        original.rstrip()
        + "\n\n"
        + section.strip()
        + "\n",
        encoding="utf-8"
    )

    print("\nPart D report updated successfully.")


# ============================================================
# MAIN EXECUTION
# ============================================================

def main():

    comparison = load_scores()

    comparison, summary = calculate_agreement(
        comparison
    )

    print("\nHUMAN-JUDGE COMPARISON")
    print("=" * 70)

    print(
        comparison[
            [
                "question_id",
                "human_accuracy",
                "judge_accuracy",
                "absolute_difference",
                "within_one_point"
            ]
        ].to_string(index=False)
    )

    comparison.to_csv(
        COMPARISON_PATH,
        index=False
    )

    AGREEMENT_PATH.write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8"
    )

    print("\nAGREEMENT SUMMARY")

    print(
        json.dumps(
            summary,
            indent=2
        )
    )

    update_report(
        comparison,
        summary
    )

    print("\nREPORTS SAVED")
    print(COMPARISON_PATH)
    print(AGREEMENT_PATH)
    print(REPORT_PATH)

    print("\nTechnical assertions: PASSED")

    print(
        "Human grading quality: "
        "POLICY-FOCUSED REVIEW RECOMMENDED"
    )

    print(
        "\nPART D TASK 6 AGREEMENT "
        "CALCULATION COMPLETED"
    )


if __name__ == "__main__":

    main()

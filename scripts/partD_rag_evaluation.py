
from pathlib import Path
from time import perf_counter
from unittest.mock import patch
import json
import re

import numpy as np
import pandas as pd
import torch

from app.rag import (
    REFUSAL_MESSAGE,
    THRESHOLD_CANDIDATES,
    CONTEXT_TOP_K,
    load_rag_prompt,
    load_best_strategy,
    load_selected_threshold,
    get_top_dense_similarity,
    passes_threshold,
    build_rag_prompt,
    answer
)

from app.retrieval import (
    load_policy_documents,
    get_collection
)


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data"

REPORT_DIR = ROOT / "reports"

GOLDEN_PATH = DATA_DIR / "golden_set.json"

OOS_PATH = DATA_DIR / "oos_questions.json"

REPORT_PATH = (
    REPORT_DIR / "partD_support_assistant.md"
)

THRESHOLD_PATH = (
    REPORT_DIR / "rag_selected_threshold.json"
)

SEED = 42


# ============================================================
# LOAD EVALUATION DATASETS
# ============================================================

def load_evaluation_data():

    golden = json.loads(
        GOLDEN_PATH.read_text(
            encoding="utf-8"
        )
    )

    oos = json.loads(
        OOS_PATH.read_text(
            encoding="utf-8"
        )
    )

    policies = load_policy_documents()

    valid_ids = {
        row["doc_id"]
        for row in policies
    }

    assert isinstance(golden, list)

    assert isinstance(oos, list)

    assert len(golden) == 16

    assert len(oos) == 8

    assert all(
        row["expected_doc_id"] in valid_ids
        for row in golden
    )

    assert all(
        row["question"].strip()
        for row in golden + oos
    )

    assert all(
        row["domain"] in {"near", "far"}
        for row in oos
    )

    near_count = sum(
        row["domain"] == "near"
        for row in oos
    )

    far_count = sum(
        row["domain"] == "far"
        for row in oos
    )

    assert near_count >= 3

    assert far_count >= 3

    all_questions = [
        row["question"].strip().casefold()
        for row in golden + oos
    ]

    assert len(set(all_questions)) == 24

    assert len({
        row["question_id"]
        for row in oos
    }) == 8

    print("\nDATASET VERIFICATION")

    print("Golden questions:", len(golden))

    print("Out-of-scope questions:", len(oos))

    print("Near-domain questions:", near_count)

    print("Far-domain questions:", far_count)

    print("Unique questions: PASSED")

    print("Expected policy IDs: PASSED")

    return golden, oos


# ============================================================
# VERIFY RAG COMPONENTS
# ============================================================

def verify_components():

    print("\nRAG COMPONENT VERIFICATION")

    template = load_rag_prompt()

    assert "{context}" in template

    assert "{question}" in template

    print("RAG prompt template: PASSED")

    strategy = load_best_strategy()

    print("Selected retriever:", strategy)

    collection = get_collection()

    assert collection.count() == 18

    print("Persistent collection: PASSED")

    # Boundary behaviour:
    # Equality must pass the threshold.

    assert passes_threshold(0.40, 0.40)

    assert not passes_threshold(0.399, 0.40)

    assert passes_threshold(0.401, 0.40)

    print("Threshold boundary checks: PASSED")

    documents = load_policy_documents()

    sample = documents[:3]

    question = "What is the refund policy?"

    prompt = build_rag_prompt(
        question,
        sample
    )

    assert question in prompt

    assert all(
        doc["indexed_text"] in prompt
        for doc in sample
    )

    assert "{context}" not in prompt

    assert "{question}" not in prompt

    print("Prompt augmentation: PASSED")

    # Force a low similarity to verify that
    # the guardrail refuses without generation.

    fake_dense_result = {
        "doc_id": "ZPOL-RF-01",
        "distance": 0.90,
        "similarity": 0.10
    }

    with patch(
        "app.rag.get_top_dense_similarity",
        return_value=fake_dense_result
    ), patch(
        "app.rag.generate_text"
    ) as mocked_llm, patch(
        "app.rag.retrieve"
    ) as mocked_retriever:

        result = answer(
            "What is the capital of France?",
            threshold=0.40
        )

        assert result["answer"] == REFUSAL_MESSAGE

        assert result["refused"] is True

        assert result["generated"] is False

        assert result["threshold_passed"] is False

        assert result["sources"] == []

        mocked_llm.assert_not_called()

        mocked_retriever.assert_not_called()

    print("Exact refusal response: PASSED")

    print("No generation below threshold: PASSED")

    print("No reranking below threshold: PASSED")


# ============================================================
# CALCULATE DENSE SIMILARITY FOR ALL QUESTIONS
# ============================================================

def calculate_similarity_scores(
    golden,
    oos
):

    rows = []

    print("\nDENSE SIMILARITY EVALUATION")

    for index, item in enumerate(
        golden,
        start=1
    ):

        question = item["question"]

        result = get_top_dense_similarity(
            question
        )

        rows.append({
            "question_id": f"G-{index:02d}",
            "scope": "golden",
            "domain": "in_scope",
            "question": question,
            "expected_doc_id": item[
                "expected_doc_id"
            ],
            "dense_doc_id": result["doc_id"],
            "distance": result["distance"],
            "similarity": result["similarity"]
        })

    for item in oos:

        question = item["question"]

        result = get_top_dense_similarity(
            question
        )

        rows.append({
            "question_id": item["question_id"],
            "scope": "oos",
            "domain": item["domain"],
            "question": question,
            "expected_doc_id": "",
            "dense_doc_id": result["doc_id"],
            "distance": result["distance"],
            "similarity": result["similarity"]
        })

    scores = pd.DataFrame(rows)

    assert len(scores) == 24

    assert scores["question_id"].is_unique

    assert np.isfinite(
        scores["similarity"]
    ).all()

    assert np.allclose(
        scores["similarity"],
        1.0 - scores["distance"],
        atol=1e-6,
        rtol=0
    )

    print(
        scores.to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}"
        )
    )

    print("\nSIMILARITY DISTRIBUTION")

    print(
        scores.groupby("domain")[
            "similarity"
        ].agg([
            "count",
            "min",
            "mean",
            "max"
        ]).to_string()
    )

    return scores


# ============================================================
# SWEEP ALL SIX THRESHOLDS
# ============================================================

def sweep_thresholds(scores):

    metric_rows = []

    decision_rows = []

    print("\nSIMILARITY THRESHOLD SWEEP")

    for threshold in THRESHOLD_CANDIDATES:

        passed = (
            scores["similarity"] >= threshold
        )

        golden_mask = (
            scores["scope"] == "golden"
        )

        oos_mask = (
            scores["scope"] == "oos"
        )

        near_mask = (
            scores["domain"] == "near"
        )

        far_mask = (
            scores["domain"] == "far"
        )

        golden_answered = int(
            (golden_mask & passed).sum()
        )

        golden_refused = int(
            (golden_mask & ~passed).sum()
        )

        oos_refused = int(
            (oos_mask & ~passed).sum()
        )

        oos_answered = int(
            (oos_mask & passed).sum()
        )

        near_refused = int(
            (near_mask & ~passed).sum()
        )

        far_refused = int(
            (far_mask & ~passed).sum()
        )

        combined_correct = (
            golden_answered + oos_refused
        )

        assert (
            golden_answered + golden_refused
            == 16
        )

        assert (
            oos_refused + oos_answered
            == 8
        )

        metric_rows.append({
            "threshold": threshold,
            "golden_answered": golden_answered,
            "golden_refused": golden_refused,
            "oos_answered": oos_answered,
            "oos_refused": oos_refused,
            "golden_answered_share": (
                golden_answered / 16
            ),
            "oos_refusal_share": (
                oos_refused / 8
            ),
            "near_refusal_share": (
                near_refused / int(near_mask.sum())
            ),
            "far_refusal_share": (
                far_refused / int(far_mask.sum())
            ),
            "combined_correct": combined_correct,
            "combined_correct_rate": (
                combined_correct / 24
            )
        })

        for row in scores.to_dict(
            orient="records"
        ):

            similarity = float(
                row["similarity"]
            )

            threshold_passed = passes_threshold(
                similarity,
                threshold
            )

            expected_pass = (
                row["scope"] == "golden"
            )

            decision_rows.append({
                **row,
                "threshold": threshold,
                "threshold_passed": threshold_passed,
                "decision": (
                    "answer"
                    if threshold_passed
                    else "refuse"
                ),
                "correct_behaviour": (
                    threshold_passed == expected_pass
                )
            })

    sweep = pd.DataFrame(metric_rows)

    decisions = pd.DataFrame(
        decision_rows
    )

    assert len(sweep) == 6

    assert len(decisions) == 144

    assert (
        sweep["golden_answered"]
        .is_monotonic_decreasing
    )

    assert (
        sweep["oos_refused"]
        .is_monotonic_increasing
    )

    print(
        sweep.to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}"
        )
    )

    return sweep, decisions


# ============================================================
# SELECT THE BEST THRESHOLD
# ============================================================

def select_threshold(sweep):

    ranked = sweep.sort_values(
        by=[
            "combined_correct",
            "threshold"
        ],
        ascending=[
            False,
            True
        ]
    )

    best = ranked.iloc[0]

    selected = {
        "threshold": float(
            best["threshold"]
        ),
        "golden_questions": 16,
        "oos_questions": 8,
        "golden_answered": int(
            best["golden_answered"]
        ),
        "golden_refused": int(
            best["golden_refused"]
        ),
        "oos_answered": int(
            best["oos_answered"]
        ),
        "oos_refused": int(
            best["oos_refused"]
        ),
        "golden_answered_share": float(
            best["golden_answered_share"]
        ),
        "oos_refusal_share": float(
            best["oos_refusal_share"]
        ),
        "combined_correct_rate": float(
            best["combined_correct_rate"]
        ),
        "combined_correct": int(
            best["combined_correct"]
        ),
        "selection_rule": (
            "Highest combined correct-behaviour "
            "rate; lower threshold on ties"
        ),
        "similarity_metric": (
            "1 minus dense cosine distance"
        ),
        "retrieval_strategy": (
            load_best_strategy()
        ),
        "context_top_k": CONTEXT_TOP_K,
        "refusal_message": REFUSAL_MESSAGE
    }

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    THRESHOLD_PATH.write_text(
        json.dumps(
            selected,
            indent=2
        ) + "\n",
        encoding="utf-8"
    )

    assert (
        load_selected_threshold()
        == selected["threshold"]
    )

    print("\nSELECTED THRESHOLD")

    print(
        json.dumps(
            selected,
            indent=2
        )
    )

    return selected


# ============================================================
# INDEPENDENT SWEEP VERIFICATION
# ============================================================

def verify_sweep(
    scores,
    sweep,
    decisions,
    selected
):

    print("\nINDEPENDENT THRESHOLD VERIFICATION")

    for threshold in THRESHOLD_CANDIDATES:

        subset = decisions.loc[
            decisions["threshold"] == threshold
        ]

        assert len(subset) == 24

        correct = int(
            subset["correct_behaviour"].sum()
        )

        metric = sweep.loc[
            sweep["threshold"] == threshold
        ].iloc[0]

        assert (
            correct
            == int(metric["combined_correct"])
        )

        assert np.isclose(
            correct / 24,
            metric["combined_correct_rate"],
            atol=1e-12,
            rtol=0
        )

    maximum_correct = int(
        sweep["combined_correct"].max()
    )

    tied = sweep.loc[
        sweep["combined_correct"]
        == maximum_correct
    ]

    expected_threshold = float(
        tied["threshold"].min()
    )

    assert (
        selected["threshold"]
        == expected_threshold
    )

    assert len(scores) == 24

    print("Six threshold rows: PASSED")

    print("144 threshold decisions: PASSED")

    print("Combined rate calculation: PASSED")

    print("Lower-threshold tie-break: PASSED")


# ============================================================
# GENERATE ACTUAL RAG ANSWERS
# ============================================================

def evaluate_answers(
    scores,
    selected
):

    rows = []

    threshold = float(
        selected["threshold"]
    )

    print("\nEND-TO-END RAG EVALUATION")

    print("Threshold:", threshold)

    print(
        "Retriever:",
        selected["retrieval_strategy"]
    )

    for index, item in enumerate(
        scores.to_dict(orient="records"),
        start=1
    ):

        question = item["question"]

        print("\n" + "-" * 65)

        print(f"Question {index}/24")

        print("ID:", item["question_id"])

        print("Scope:", item["scope"])

        print("Question:", question)

        start = perf_counter()

        result = answer(question)

        elapsed = perf_counter() - start

        expected_pass = passes_threshold(
            float(item["similarity"]),
            threshold
        )

        assert (
            result["threshold_passed"]
            == expected_pass
        )

        assert np.isclose(
            result["dense_similarity"],
            item["similarity"],
            atol=1e-5,
            rtol=0
        )

        if not expected_pass:

            assert result["refused"] is True

            assert result["generated"] is False

            assert (
                result["answer"]
                == REFUSAL_MESSAGE
            )

        if result["refused"]:

            assert (
                result["answer"]
                == REFUSAL_MESSAGE
            )

        sources = result["sources"]

        expected_doc_id = item[
            "expected_doc_id"
        ]

        retrieval_hit = (
            expected_doc_id in sources
            if item["scope"] == "golden"
            and expected_pass
            else None
        )

        print(
            "Dense similarity:",
            f"{result['dense_similarity']:.6f}"
        )

        print(
            "Threshold passed:",
            result["threshold_passed"]
        )

        print(
            "LLM generated:",
            result["generated"]
        )

        print("Sources:", sources)

        print("Refused:", result["refused"])

        print("Answer:", result["answer"])

        print(
            "Elapsed seconds:",
            f"{elapsed:.4f}"
        )

        rows.append({
            "question_id": item["question_id"],
            "scope": item["scope"],
            "domain": item["domain"],
            "expected_doc_id": expected_doc_id,
            **result,
            "sources": json.dumps(sources),
            "retrieval_hit_at_3": retrieval_hit,
            "elapsed_seconds": elapsed
        })

    results = pd.DataFrame(rows)

    golden_answers = results.loc[
        results["scope"] == "golden"
    ].reset_index(drop=True)

    oos_answers = results.loc[
        results["scope"] == "oos"
    ].reset_index(drop=True)

    assert len(golden_answers) == 16

    assert len(oos_answers) == 8

    print("\nEND-TO-END ANSWER SUMMARY")

    print(
        "Golden questions generated:",
        int(golden_answers["generated"].sum())
    )

    print(
        "Golden final refusals:",
        int(golden_answers["refused"].sum())
    )

    print(
        "OOS questions generated:",
        int(oos_answers["generated"].sum())
    )

    print(
        "OOS final refusals:",
        int(oos_answers["refused"].sum())
    )

    print(
        "Total generation calls:",
        int(results["generated"].sum())
    )

    print(
        "Total elapsed seconds:",
        f"{results['elapsed_seconds'].sum():.4f}"
    )

    return golden_answers, oos_answers


# ============================================================
# MARKDOWN TABLE HELPER
# ============================================================

def markdown_table(df):

    columns = [
        str(column)
        for column in df.columns
    ]

    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join(
            ["---"] * len(columns)
        ) + " |"
    ]

    for row in df.itertuples(
        index=False,
        name=None
    ):

        values = []

        for value in row:

            if isinstance(
                value,
                (float, np.floating)
            ):

                value = f"{float(value):.6f}"

            else:

                value = str(value)

            values.append(
                value.replace("|", "\\|")
                .replace("\n", " ")
            )

        lines.append(
            "| " + " | ".join(values) + " |"
        )

    return "\n".join(lines)


# ============================================================
# SAVE REPORTS
# ============================================================

def save_reports(
    scores,
    sweep,
    decisions,
    selected,
    golden_answers,
    oos_answers
):

    outputs = {
        "rag_similarity_scores.csv": scores,
        "rag_threshold_sweep.csv": sweep,
        "rag_threshold_decisions.csv": decisions,
        "rag_golden_answers.csv": golden_answers,
        "rag_oos_answers.csv": oos_answers
    }

    for filename, table in outputs.items():

        table.to_csv(
            REPORT_DIR / filename,
            index=False
        )

    threshold_table = sweep[
        [
            "threshold",
            "golden_answered",
            "oos_refused",
            "golden_answered_share",
            "oos_refusal_share",
            "combined_correct_rate"
        ]
    ]

    similarity_table = scores[
        [
            "question_id",
            "domain",
            "question",
            "dense_doc_id",
            "similarity"
        ]
    ]

    answer_columns = [
        "question_id",
        "question",
        "threshold_passed",
        "generated",
        "refused",
        "sources",
        "answer"
    ]

    false_refusals = golden_answers.loc[
        ~golden_answers["threshold_passed"]
    ]

    false_accepts = oos_answers.loc[
        oos_answers["threshold_passed"]
    ]

    error_columns = [
        "question_id",
        "question",
        "dense_similarity",
        "dense_doc_id"
    ]

    low = sweep.iloc[0]

    high = sweep.iloc[-1]

    golden_final_refusals = int(
        golden_answers["refused"].sum()
    )

    oos_final_refusals = int(
        oos_answers["refused"].sum()
    )

    section = f"""## Task 4 — Grounded RAG and Similarity Guardrail

### RAG architecture

The customer question is first evaluated
using the highest dense cosine similarity.

Similarity is calculated as 1 minus distance
from the cosine ChromaDB collection.

Questions below the calibrated threshold
receive the exact standard refusal without
calling the generative model.

Questions passing the threshold retrieve
the top {CONTEXT_TOP_K} policies using
the selected Task 3 strategy:
`{selected['retrieval_strategy']}`.

The indexed policy strings and customer
question are inserted into the augmented
prompt in `prompts/rag_answer.txt`.

The local Qwen2.5-0.5B-Instruct model
generates the response.

### Standard refusal

{REFUSAL_MESSAGE}

### Evaluation datasets

- Golden in-scope questions: 16
- Out-of-scope questions: 8
- Near-domain questions: {int((scores['domain'] == 'near').sum())}
- Far-domain questions: {int((scores['domain'] == 'far').sum())}
- Total questions: 24

The out-of-scope questions are stored in
`data/oos_questions.json`.

### Dense similarity scores

{markdown_table(similarity_table)}

### Threshold calibration methodology

Six thresholds are evaluated: 0.25, 0.30,
0.35, 0.40, 0.45 and 0.50.

A question passes when its top dense
cosine similarity is greater than or
equal to the threshold.

The golden answered share is the number
of golden questions passing the threshold
divided by 16.

The OOS refusal share is the number of
out-of-scope questions below the threshold
divided by 8.

Combined correct-behaviour rate is:

(golden questions passing + OOS questions refused) / 24.

These metrics evaluate threshold decisions,
not the factual correctness of LLM answers.

### Threshold sweep results

{markdown_table(threshold_table)}

### Selected threshold

- Threshold: **{selected['threshold']:.2f}**
- Golden questions passing: {selected['golden_answered']}/16
- Golden questions refused by threshold: {selected['golden_refused']}/16
- OOS questions refused by threshold: {selected['oos_refused']}/8
- OOS questions passing: {selected['oos_answered']}/8
- Golden answered share: {selected['golden_answered_share']:.6f}
- OOS refusal share: {selected['oos_refusal_share']:.6f}
- Combined correct decisions: {selected['combined_correct']}/24
- Combined correct-behaviour rate: {selected['combined_correct_rate']:.6f}

The threshold maximizes the combined
correct-behaviour rate. Exact ties select
the lower threshold.

### Threshold trade-off

At threshold {low['threshold']:.2f},
{int(low['golden_answered'])} golden
questions pass and {int(low['oos_answered'])}
out-of-scope questions pass.

At threshold {high['threshold']:.2f},
{int(high['golden_refused'])} golden
questions are refused and
{int(high['oos_refused'])} out-of-scope
questions are refused.

A threshold that is too low increases the
risk of unsupported questions reaching the
language model, potentially causing
hallucinated policy answers.

A threshold that is too high rejects
legitimate customer questions, reducing
assistant usefulness.

### Golden questions incorrectly refused by threshold

{markdown_table(false_refusals[error_columns]) if not false_refusals.empty else "None."}

### Out-of-scope questions incorrectly accepted by threshold

{markdown_table(false_accepts[error_columns]) if not false_accepts.empty else "None."}

### Actual golden-question responses

{markdown_table(golden_answers[answer_columns])}

### Actual out-of-scope responses

{markdown_table(oos_answers[answer_columns])}

### End-to-end refusal observations

- Golden final standard refusals: {golden_final_refusals}/16
- OOS final standard refusals: {oos_final_refusals}/8

Final refusal counts can differ from
threshold refusal counts because the LLM
can independently produce the standard
refusal after passing the guardrail.

Only the exact standard refusal or an
explicit pipeline refusal is counted as
a final refusal in this implementation.
Other natural-language uncertainty
responses require manual review.

### Verification

- Golden dataset size: PASSED
- OOS dataset size: PASSED
- Near-domain and far-domain counts: PASSED
- Unique questions: PASSED
- Prompt augmentation: PASSED
- Dense cosine conversion: PASSED
- Six threshold evaluations: PASSED
- 144 threshold decisions: PASSED
- Threshold boundary checks: PASSED
- Combined-rate calculation: PASSED
- Lower-threshold tie-break: PASSED
- Exact standard refusal: PASSED
- No LLM generation below threshold: PASSED
- End-to-end evaluation of 24 questions: PASSED

### Limitations

Cosine similarity measures semantic
relatedness rather than factual
answerability. Near-domain unsupported
questions can still receive high scores.

The selected threshold is calibrated
using only 24 questions and is not
independently validated.

Passing the threshold does not guarantee
that the retrieved context is sufficient
or that the generated answer is correct.

The context is restricted to three
retrieved policies. Retrieval failures
can propagate into answer-generation
failures.

Answer accuracy and groundedness will
be evaluated separately in Task 6.

Prompt-injection and harmful-content
guardrails are implemented separately
in Task 5.

### Reproduction

    PYTHONPATH=. python scripts/partD_rag_evaluation.py
"""

    assert REPORT_PATH.is_file()

    previous = REPORT_PATH.read_text(
        encoding="utf-8"
    )

    assert "## Task 3" in previous

    # Preserve Task 5 and Task 6 if present.

    next_task = re.search(
        r"(?m)^## Task [56]\b",
        previous
    )

    remaining = ""

    if next_task:

        remaining = previous[
            next_task.start():
        ]

        previous = previous[
            :next_task.start()
        ]

    # Replace Task 4 on reruns without
    # modifying the completed Task 3 analysis.

    if "\n## Task 4" in previous:

        previous = previous.split(
            "\n## Task 4",
            1
        )[0]

    final_report = (
        previous.rstrip()
        + "\n\n"
        + section.rstrip()
        + "\n"
    )

    if remaining:

        final_report += (
            "\n"
            + remaining.rstrip()
            + "\n"
        )

    REPORT_PATH.write_text(
        final_report,
        encoding="utf-8"
    )

    print("\nGENERATED REPORTS")

    for filename in outputs:

        print(REPORT_DIR / filename)

    print(THRESHOLD_PATH)

    print(REPORT_PATH)


# ============================================================
# MAIN EXECUTION
# ============================================================

def main():

    np.random.seed(SEED)

    torch.manual_seed(SEED)

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("=" * 65)

    print("ZOMATO AI SUPPORT ASSISTANT")

    print("PART D TASK 4 — GROUNDED RAG")

    print("=" * 65)

    golden, oos = load_evaluation_data()

    verify_components()

    scores = calculate_similarity_scores(
        golden,
        oos
    )

    sweep, decisions = sweep_thresholds(
        scores
    )

    selected = select_threshold(
        sweep
    )

    verify_sweep(
        scores,
        sweep,
        decisions,
        selected
    )

    golden_answers, oos_answers = (
        evaluate_answers(
            scores,
            selected
        )
    )

    save_reports(
        scores,
        sweep,
        decisions,
        selected,
        golden_answers,
        oos_answers
    )

    print("\n" + "=" * 65)

    print("FINAL TASK 4 SUMMARY")

    print("Golden questions: 16")

    print("Out-of-scope questions: 8")

    print("Thresholds evaluated: 6")

    print("Threshold decisions: 144")

    print(
        "Selected threshold:",
        selected["threshold"]
    )

    print(
        "Combined correct-behaviour rate:",
        f"{selected['combined_correct_rate']:.6f}"
    )

    print("All technical assertions: PASSED")

    print(
        "PART D TASK 4 COMPLETED SUCCESSFULLY"
    )

    print("=" * 65)


if __name__ == "__main__":

    main()


from pathlib import Path
import time

import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix
)

from app.llm import MODEL_NAME, load_llm

from app.triage import (
    LABELS,
    INVALID_LABEL,
    select_few_shot_examples,
    build_prompt_templates,
    classify_ticket,
    verify_json_parser
)


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data/tickets.csv"

REPORT_DIR = ROOT / "reports"

REPORT_PATH = (
    REPORT_DIR / "partD_support_assistant.md"
)

SEED = 42
SAMPLE_SIZE = 100


# ============================================================
# STEP 1: LOAD EVALUATION DATA
# ============================================================

def load_tickets():

    assert DATA_PATH.is_file()

    tickets = pd.read_csv(DATA_PATH)

    assert len(tickets) == 600

    required_columns = [
        "ticket_id",
        "text",
        "category"
    ]

    assert set(required_columns).issubset(
        tickets.columns
    )

    assert not tickets[
        required_columns
    ].isna().any().any()

    assert tickets["ticket_id"].is_unique

    assert set(tickets["category"]) == set(LABELS)

    evaluation = tickets.sample(
        n=SAMPLE_SIZE,
        random_state=SEED
    ).reset_index(drop=True)

    assert len(evaluation) == SAMPLE_SIZE

    assert evaluation["ticket_id"].is_unique

    print("\nEVALUATION DATASET")

    print("Total tickets:", len(tickets))

    print("Evaluation tickets:", len(evaluation))

    print(
        "Distinct evaluation texts:",
        evaluation["text"].nunique()
    )

    print("\nEvaluation category distribution:")

    print(
        evaluation["category"]
        .value_counts()
        .to_string()
    )

    print("Evaluation sample assertions: PASSED")

    return tickets, evaluation


# ============================================================
# STEP 2: RUN MODEL INFERENCE
# ============================================================

def evaluate_prompt(
    evaluation,
    prompt,
    prompt_name
):

    results = []

    start = time.perf_counter()

    print("\n" + "=" * 65)

    print(f"EVALUATING {prompt_name.upper()}")

    print("=" * 65)

    for index, row in enumerate(
        evaluation.itertuples(index=False),
        start=1
    ):

        inference_start = time.perf_counter()

        result = classify_ticket(
            str(row.text),
            prompt
        )

        latency = (
            time.perf_counter() - inference_start
        )

        predicted = result["category"]

        actual = str(row.category)

        correct = (
            result["valid"]
            and predicted == actual
        )

        results.append({
            "prompt": prompt_name,
            "ticket_id": int(row.ticket_id),
            "text": str(row.text),
            "actual_category": actual,
            "predicted_category": predicted,
            "valid": bool(result["valid"]),
            "correct": bool(correct),
            "raw_response": result["raw_response"],
            "latency_seconds": latency
        })

        if (
            index == 1
            or index % 10 == 0
            or index == len(evaluation)
        ):

            correct_count = sum(
                item["correct"]
                for item in results
            )

            invalid_count = sum(
                not item["valid"]
                for item in results
            )

            elapsed = time.perf_counter() - start

            print(
                f"{index:3d}/{len(evaluation)} | "
                f"Correct: {correct_count:3d} | "
                f"Invalid: {invalid_count:3d} | "
                f"Elapsed: {elapsed:.1f}s"
            )

    predictions = pd.DataFrame(results)

    assert len(predictions) == SAMPLE_SIZE

    print(
        f"\nTotal evaluation time: "
        f"{time.perf_counter() - start:.2f}s"
    )

    return predictions


# ============================================================
# STEP 3: CALCULATE EVALUATION METRICS
# ============================================================

def calculate_metrics(
    predictions,
    prompt_name
):

    actual = predictions[
        "actual_category"
    ].tolist()

    predicted = predictions[
        "predicted_category"
    ].tolist()

    accuracy = float(
        accuracy_score(actual, predicted)
    )

    invalid_count = int(
        (~predictions["valid"]).sum()
    )

    invalid_rate = (
        invalid_count / len(predictions)
    )

    correct_count = int(
        predictions["correct"].sum()
    )

    assert np.isclose(
        accuracy,
        correct_count / len(predictions)
    )

    precision, recall, f1, support = (
        precision_recall_fscore_support(
            actual,
            predicted,
            labels=LABELS,
            zero_division=0
        )
    )

    class_metrics = pd.DataFrame({
        "prompt": prompt_name,
        "category": LABELS,
        "precision": precision,
        "recall": recall,
        "F1": f1,
        "support": support
    })

    # Required 6 x 6 confusion matrix.
    # Invalid predictions are excluded from its cells
    # but remain errors in overall accuracy and recall.

    matrix = confusion_matrix(
        actual,
        predicted,
        labels=LABELS
    )

    assert matrix.shape == (6, 6)

    assert int(matrix.sum()) == (
        len(predictions) - invalid_count
    )

    assert int(np.trace(matrix)) == correct_count

    confusion = pd.DataFrame(
        matrix,
        index=LABELS,
        columns=LABELS
    )

    confusion.index.name = "actual"

    invalid_by_class = (
        predictions.loc[~predictions["valid"]]
        .groupby("actual_category")
        .size()
        .reindex(LABELS, fill_value=0)
    )

    invalid_table = pd.DataFrame({
        "category": LABELS,
        "invalid_count": invalid_by_class.to_numpy()
    })

    assert int(
        invalid_table["invalid_count"].sum()
    ) == invalid_count

    summary = {
        "prompt": prompt_name,
        "evaluated": len(predictions),
        "correct": correct_count,
        "invalid_count": invalid_count,
        "accuracy": accuracy,
        "invalid_rate": invalid_rate,
        "macro_precision": float(np.mean(precision)),
        "macro_recall": float(np.mean(recall)),
        "macro_F1": float(np.mean(f1)),
        "mean_latency_seconds": float(
            predictions["latency_seconds"].mean()
        )
    }

    print(f"\n{prompt_name.upper()} RESULTS")

    print(f"Accuracy: {accuracy:.4%}")

    print(f"Invalid-output rate: {invalid_rate:.4%}")

    print("\nPER-CLASS METRICS")

    print(
        class_metrics.round(6).to_string(
            index=False
        )
    )

    print("\n6 x 6 CONFUSION MATRIX")

    print(confusion.to_string())

    print("\nINVALID OUTPUTS BY CLASS")

    print(invalid_table.to_string(index=False))

    print("Metric assertions: PASSED")

    return (
        summary,
        class_metrics,
        confusion,
        invalid_table
    )


# ============================================================
# STEP 4: MARKDOWN TABLE HELPER
# ============================================================

def markdown_table(df):

    columns = [str(c) for c in df.columns]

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

                formatted = f"{float(value):.6f}"

            else:

                formatted = str(value)

            formatted = formatted.replace(
                "|", "\\|"
            ).replace("\n", " ")

            values.append(formatted)

        lines.append(
            "| " + " | ".join(values) + " |"
        )

    return "\n".join(lines)


# ============================================================
# STEP 5: ANALYSE PROMPT PERFORMANCE
# ============================================================

def compare_prompts(
    zero_summary,
    few_summary,
    zero_predictions,
    few_predictions
):

    accuracy_change = (
        few_summary["accuracy"]
        - zero_summary["accuracy"]
    ) * 100

    invalid_change = (
        few_summary["invalid_rate"]
        - zero_summary["invalid_rate"]
    ) * 100

    zero_correct = zero_predictions[
        "correct"
    ].to_numpy(dtype=bool)

    few_correct = few_predictions[
        "correct"
    ].to_numpy(dtype=bool)

    improved = int(
        ((~zero_correct) & few_correct).sum()
    )

    regressed = int(
        (zero_correct & (~few_correct)).sum()
    )

    assert (
        improved - regressed
        == few_summary["correct"]
        - zero_summary["correct"]
    )

    if accuracy_change > 0:

        accuracy_statement = (
            "Few-shot prompting improved accuracy"
        )

    elif accuracy_change < 0:

        accuracy_statement = (
            "Few-shot prompting reduced accuracy"
        )

    else:

        accuracy_statement = (
            "Few-shot prompting left accuracy unchanged"
        )

    paragraph = (
        f"{accuracy_statement}. "
        f"Accuracy changed from "
        f"{zero_summary['accuracy']:.2%} to "
        f"{few_summary['accuracy']:.2%} "
        f"({accuracy_change:+.2f} percentage points). "
        f"The invalid-output rate changed from "
        f"{zero_summary['invalid_rate']:.2%} to "
        f"{few_summary['invalid_rate']:.2%} "
        f"({invalid_change:+.2f} percentage points). "
        f"On the same 100 tickets, {improved} previously "
        f"incorrect predictions became correct, while "
        f"{regressed} previously correct predictions "
        f"became incorrect. The examples demonstrated "
        f"the required JSON format and category boundaries. "
        f"The measured changes apply to this model, "
        f"prompt design and synthetic evaluation sample; "
        f"they do not establish generalisation to "
        f"unseen real-world customer complaints."
    )

    print("\nPROMPT COMPARISON")

    print(paragraph)

    return paragraph


# ============================================================
# STEP 6: SAVE ALL RESULTS
# ============================================================

def save_results(
    evaluation,
    examples,
    zero_predictions,
    few_predictions,
    zero_result,
    few_result,
    comparison_paragraph
):

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    zero_summary, zero_class, zero_cm, zero_invalid = (
        zero_result
    )

    few_summary, few_class, few_cm, few_invalid = (
        few_result
    )

    summary = pd.DataFrame([
        zero_summary,
        few_summary
    ])

    all_predictions = pd.concat(
        [zero_predictions, few_predictions],
        ignore_index=True
    )

    all_class_metrics = pd.concat(
        [zero_class, few_class],
        ignore_index=True
    )

    assert len(all_predictions) == 200

    assert len(all_class_metrics) == 12

    outputs = {
        "triage_metrics.csv": summary,
        "triage_predictions.csv": all_predictions,
        "triage_class_metrics.csv": all_class_metrics,
        "triage_evaluation_sample.csv": evaluation,
        "triage_few_shot_examples.csv": examples,
        "triage_zero_shot_confusion.csv": (
            zero_cm.reset_index()
        ),
        "triage_few_shot_confusion.csv": (
            few_cm.reset_index()
        ),
        "triage_invalid_by_class.csv": pd.concat(
            [
                zero_invalid.assign(prompt="zero_shot"),
                few_invalid.assign(prompt="few_shot")
            ],
            ignore_index=True
        )
    }

    for filename, table in outputs.items():

        table.to_csv(
            REPORT_DIR / filename,
            index=False
        )

    section = f"""## Task 1 — Prompt-Engineered Ticket Triage

### Model and inference configuration

- Model: {MODEL_NAME}
- Device: CPU
- Random seed: 42
- Decoding: deterministic greedy generation
- Sampling: disabled
- Maximum generated tokens: 40
- Evaluation tickets: {len(evaluation)}
- Total model responses: {len(all_predictions)}

### Evaluation protocol

The evaluation sample was generated using
`tickets.sample(100, random_state=42)`.

Both prompts were evaluated on the same tickets
in the same order.

The six few-shot examples were selected from
ticket texts absent from the evaluation sample.
Text-disjointness was asserted using exact strings
rather than ticket IDs.

The zero-shot and few-shot templates are stored
under the prompts directory.

### Few-shot examples

{markdown_table(examples[["ticket_id", "text", "category"]])}

### JSON validation

Only a JSON object containing exactly one key,
category, with an allowed label was accepted.

Unparsable JSON, Markdown-wrapped JSON, unknown
labels and additional keys were counted as invalid
outputs and incorrect predictions.

No invalid output was silently repaired.

### Overall performance

{markdown_table(summary)}

### Zero-shot per-class metrics

{markdown_table(zero_class)}

### Zero-shot confusion matrix

Rows represent actual categories.
Columns represent predicted categories.

{markdown_table(zero_cm.reset_index())}

Invalid outputs by actual category:

{markdown_table(zero_invalid)}

### Few-shot per-class metrics

{markdown_table(few_class)}

### Few-shot confusion matrix

Rows represent actual categories.
Columns represent predicted categories.

{markdown_table(few_cm.reset_index())}

Invalid outputs by actual category:

{markdown_table(few_invalid)}

Both confusion matrices contain only the six
allowed categories. Invalid outputs are reported
separately, so each matrix total plus its invalid
count equals 100. Invalid outputs remain errors
in overall accuracy and per-class recall.

### Effect of few-shot prompting

{comparison_paragraph}

### Limitations

The evaluation uses synthetic tickets with
repeated complaint patterns. Although exact
example-text overlap is prevented, similar
underlying complaint templates may remain.

The small local language model can misclassify
tickets or produce invalid JSON. The results
must not be interpreted as production-level
customer support accuracy.

### Verification

- Evaluation sample size: PASSED
- Same evaluation tickets for both prompts: PASSED
- Six worked examples: PASSED
- Example-text disjointness: PASSED
- Strict JSON validation: PASSED
- Deterministic greedy decoding: ENABLED
- Both 6 x 6 confusion matrices: PASSED
- Invalid-output accounting: PASSED
- Total model responses: 200
"""

    header = (
        "# Part D — AI Support Assistant\n\n"
    )

    remaining = ""

    if REPORT_PATH.exists():

        previous = REPORT_PATH.read_text(
            encoding="utf-8"
        )

        # Preserve later tasks on reruns.

        if "\n## Task 2" in previous:

            remaining = (
                "\n\n## Task 2"
                + previous.split(
                    "\n## Task 2", 1
                )[1]
            )

    REPORT_PATH.write_text(
        header
        + section.rstrip()
        + remaining
        + "\n",
        encoding="utf-8"
    )

    print("\nGENERATED OUTPUT FILES")

    for filename in outputs:

        print(REPORT_DIR / filename)

    print(REPORT_PATH)

    print("\nReport generation: PASSED")


# ============================================================
# MAIN EXECUTION
# ============================================================

def main():

    np.random.seed(SEED)

    print("=" * 65)

    print("ZOMATO AI SUPPORT ASSISTANT")

    print("PART D TASK 1 — TICKET TRIAGE")

    print("=" * 65)

    verify_json_parser()

    tickets, evaluation = load_tickets()

    examples = select_few_shot_examples(
        tickets,
        evaluation
    )

    zero_prompt, few_prompt = (
        build_prompt_templates(examples)
    )

    # Load the model once before timing predictions.

    load_llm()

    zero_predictions = evaluate_prompt(
        evaluation,
        zero_prompt,
        "zero_shot"
    )

    zero_result = calculate_metrics(
        zero_predictions,
        "zero_shot"
    )

    few_predictions = evaluate_prompt(
        evaluation,
        few_prompt,
        "few_shot"
    )

    few_result = calculate_metrics(
        few_predictions,
        "few_shot"
    )

    assert zero_predictions[
        "ticket_id"
    ].tolist() == few_predictions[
        "ticket_id"
    ].tolist()

    assert zero_predictions[
        "actual_category"
    ].tolist() == few_predictions[
        "actual_category"
    ].tolist()

    print("\nSame evaluation sample: PASSED")

    comparison_paragraph = compare_prompts(
        zero_result[0],
        few_result[0],
        zero_predictions,
        few_predictions
    )

    save_results(
        evaluation,
        examples,
        zero_predictions,
        few_predictions,
        zero_result,
        few_result,
        comparison_paragraph
    )

    print("\n" + "=" * 65)

    print("FINAL TICKET TRIAGE SUMMARY")

    print(
        f"Zero-shot accuracy: "
        f"{zero_result[0]['accuracy']:.4%}"
    )

    print(
        f"Few-shot accuracy: "
        f"{few_result[0]['accuracy']:.4%}"
    )

    print(
        f"Zero-shot invalid rate: "
        f"{zero_result[0]['invalid_rate']:.4%}"
    )

    print(
        f"Few-shot invalid rate: "
        f"{few_result[0]['invalid_rate']:.4%}"
    )

    print("Total evaluated responses: 200")

    print("PART D TASK 1 COMPLETED SUCCESSFULLY")

    print("=" * 65)


if __name__ == "__main__":

    main()

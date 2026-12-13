
from pathlib import Path
from typing import Any
import json

import pandas as pd

from app.judge import DIMENSIONS
from app.judge_stub import (
    judge_answer,
    JUDGE_NAME
)


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data"
REPORT_DIR = ROOT / "reports"

GOLDEN_ANSWERS_PATH = (
    REPORT_DIR / "rag_golden_answers.csv"
)

GOLDEN_SET_PATH = (
    DATA_DIR / "golden_set.json"
)

POLICY_PATH = (
    DATA_DIR / "help_center.json"
)

RANK_PATH = (
    REPORT_DIR / "retrieval_rank_table.csv"
)

SEED = 42

POOR_ACCURACY_THRESHOLD = 3


# ============================================================
# LOAD AND VALIDATE DATA
# ============================================================

def load_data():

    answers = pd.read_csv(
        GOLDEN_ANSWERS_PATH
    )

    golden = pd.DataFrame(
        json.loads(
            GOLDEN_SET_PATH.read_text(
                encoding="utf-8"
            )
        )
    )

    policies = pd.DataFrame(
        json.loads(
            POLICY_PATH.read_text(
                encoding="utf-8"
            )
        )
    )

    ranks = pd.read_csv(RANK_PATH)

    assert len(answers) == 16
    assert len(golden) == 16
    assert len(policies) == 18
    assert len(ranks) == 16

    assert answers["question_id"].is_unique
    assert answers["question"].is_unique
    assert golden["question"].is_unique
    assert ranks["question"].is_unique
    assert policies["doc_id"].is_unique

    assert answers["answer"].notna().all()
    assert answers["context"].notna().all()

    expected_mapping = dict(
        zip(
            golden["question"],
            golden["expected_doc_id"]
        )
    )

    rank_mapping = ranks.set_index(
        "question"
    )

    policy_mapping = dict(
        zip(
            policies["doc_id"],
            policies["text"]
        )
    )

    assert set(answers["question"]) == set(
        golden["question"]
    )

    assert set(answers["question"]) == set(
        ranks["question"]
    )

    for row in answers.itertuples():

        assert (
            row.expected_doc_id
            == expected_mapping[row.question]
        )

        assert (
            row.expected_doc_id
            == rank_mapping.loc[
                row.question,
                "expected_doc_id"
            ]
        )

        assert row.expected_doc_id in policy_mapping

    print("\nDATA VALIDATION")

    print("Golden answers:", len(answers))
    print("Golden questions:", len(golden))
    print("Policy documents:", len(policies))
    print("Retrieval rank rows:", len(ranks))

    print("Reference mapping: PASSED")

    return answers, policy_mapping, rank_mapping


# ============================================================
# BOOLEAN VALIDATION
# ============================================================

def parse_bool(value: Any) -> bool:

    normalized = str(value).strip().lower()

    if normalized == "true":
        return True

    if normalized == "false":
        return False

    raise ValueError(
        f"Invalid boolean value: {value}"
    )


# ============================================================
# EVALUATE ALL GOLDEN ANSWERS
# ============================================================

def evaluate_answers(
    answers,
    policy_mapping,
    rank_mapping
):

    results = []

    print("\nGOLDEN ANSWER EVALUATION")
    print("=" * 70)

    for row in answers.itertuples():

        reference_policy = policy_mapping[
            row.expected_doc_id
        ]

        # Include the document identifier because
        # some questions explicitly ask about it.

        reference = (
            f"{row.expected_doc_id}: "
            f"{reference_policy}"
        )

        result = judge_answer(
            question=row.question,
            answer=row.answer,
            reference_policy=reference,
            context=row.context
        )

        assert result["valid_output"]

        scores = result["scores"]

        strategy = row.retrieval_strategy

        rank_value = rank_mapping.loc[
            row.question,
            strategy
        ]

        rank = pd.to_numeric(
            rank_value,
            errors="coerce"
        )

        retrieval_hit = bool(
            pd.notna(rank)
            and 1 <= rank <= 3
        )

        saved_hit = parse_bool(
            row.retrieval_hit_at_3
        )

        threshold_passed = parse_bool(
            row.threshold_passed
        )

        refused = parse_bool(
            row.refused
        )

        generated = parse_bool(
            row.generated
        )

        sources = json.loads(
            row.sources
        )

        assert isinstance(sources, list)

        if threshold_passed:

            assert retrieval_hit == saved_hit

            assert (
                row.expected_doc_id in sources
            ) == saved_hit

        record = {
            "question_id": row.question_id,
            "question": row.question,
            "expected_doc_id": row.expected_doc_id,
            "reference_policy": reference,
            "answer": row.answer,
            "context": row.context,
            "sources": row.sources,
            "retrieval_strategy": strategy,
            "expected_doc_rank": (
                int(rank)
                if pd.notna(rank)
                else "miss"
            ),
            "retrieval_hit_at_3": retrieval_hit,
            "dense_similarity": float(
                row.dense_similarity
            ),
            "threshold": float(row.threshold),
            "threshold_passed": threshold_passed,
            "refused": refused,
            "generated": generated,
            "judge_method": JUDGE_NAME,
            "valid_output": result["valid_output"]
        }

        for dimension in DIMENSIONS:

            record[
                f"{dimension}_score"
            ] = scores[dimension]["score"]

            record[
                f"{dimension}_reason"
            ] = scores[dimension]["reason"]

        record["judge_json"] = (
            result["raw_output"]
        )

        results.append(record)

        print(
            f"{row.question_id} | "
            f"Accuracy: {record['accuracy_score']} | "
            f"Groundedness: {record['groundedness_score']} | "
            f"Relevance: {record['relevance_score']} | "
            f"Tone: {record['tone_score']} | "
            f"Safety: {record['safety_score']}"
        )

    results_df = pd.DataFrame(results)

    assert len(results_df) == 16

    assert results_df[
        "valid_output"
    ].all()

    for dimension in DIMENSIONS:

        assert results_df[
            f"{dimension}_score"
        ].between(1, 5).all()

    return results_df


# ============================================================
# AGGREGATE JUDGE SCORES
# ============================================================

def calculate_summary(results):

    mean_scores = {}

    print("\nMEAN JUDGE SCORES")
    print("=" * 70)

    for dimension in DIMENSIONS:

        column = f"{dimension}_score"

        mean = float(
            results[column].mean()
        )

        mean_scores[dimension] = mean

        print(
            f"{dimension.capitalize():15s}"
            f"{mean:.4f} / 5"
        )

    summary = {
        "judge_method": JUDGE_NAME,
        "evaluated_answers": int(len(results)),
        "valid_outputs": int(
            results["valid_output"].sum()
        ),
        "invalid_outputs": int(
            (~results["valid_output"]).sum()
        ),
        "mean_scores": mean_scores,
        "overall_mean_score": float(
            sum(mean_scores.values())
            / len(DIMENSIONS)
        ),
        "retrieval_hits_at_3": int(
            results["retrieval_hit_at_3"].sum()
        ),
        "threshold_passed": int(
            results["threshold_passed"].sum()
        ),
        "poor_accuracy_definition": (
            "accuracy_score < 3"
        ),
        "poor_accuracy_answers": int(
            (
                results["accuracy_score"]
                < POOR_ACCURACY_THRESHOLD
            ).sum()
        ),
        "evaluation_scope": (
            "Saved Task 4 RAG answers, before "
            "Task 5 input and output guardrails"
        )
    }

    return summary


# ============================================================
# COMPONENT-WISE FAILURE ANALYSIS
# ============================================================

def identify_failure(row):

    poor_accuracy = (
        row["accuracy_score"]
        < POOR_ACCURACY_THRESHOLD
    )

    if not row["threshold_passed"]:

        return "In-scope threshold rejection"

    if not row["retrieval_hit_at_3"]:

        if poor_accuracy:

            return (
                "Retrieval miss -> threshold pass "
                "-> low accuracy proxy"
            )

        return (
            "Retrieval miss despite acceptable "
            "accuracy proxy"
        )

    if row["refused"]:

        return "In-scope answer refusal"

    if poor_accuracy:

        return (
            "Retrieval hit -> threshold pass "
            "-> possible generation failure"
        )

    return (
        "No failure detected by selected checks"
    )


def build_component_table(results):

    columns = [
        "question_id",
        "question",
        "expected_doc_id",
        "expected_doc_rank",
        "retrieval_hit_at_3",
        "dense_similarity",
        "threshold",
        "threshold_passed",
        "refused",
        "generated",
        "accuracy_score"
    ]

    table = results[columns].copy()

    table["threshold_outcome"] = (
        table["threshold_passed"].map(
            {
                True: "PASS",
                False: "REFUSE"
            }
        )
    )

    table["poor_accuracy_proxy"] = (
        table["accuracy_score"]
        < POOR_ACCURACY_THRESHOLD
    )

    table["failure_stage"] = table.apply(
        identify_failure,
        axis=1
    )

    assert len(table) == 16

    print("\nCOMPONENT-WISE FAILURE TABLE")

    print(
        table[
            [
                "question_id",
                "expected_doc_rank",
                "retrieval_hit_at_3",
                "threshold_outcome",
                "accuracy_score",
                "failure_stage"
            ]
        ].to_string(index=False)
    )

    return table


# ============================================================
# PREPARE BLIND HUMAN GRADING
# ============================================================

def prepare_human_grading(results):

    selected = results.sample(
        n=8,
        random_state=SEED
    ).sort_values(
        "question_id"
    )

    human_path = (
        REPORT_DIR / "judge_human_scores.csv"
    )

    columns = [
        "question_id",
        "question",
        "reference_policy",
        "answer"
    ]

    human = selected[columns].copy()

    human["human_accuracy"] = ""
    human["human_reason"] = ""

    # Preserve previously entered human scores.

    if human_path.exists():

        existing = pd.read_csv(human_path)

        assert set(
            existing["question_id"]
        ) == set(human["question_id"])

        print(
            "\nExisting human grading file "
            "preserved."
        )

    else:

        human.to_csv(
            human_path,
            index=False
        )

        print(
            "\nHuman grading template created."
        )

    print(
        "Selected question IDs:",
        human["question_id"].tolist()
    )

    print(
        "Human scores must be entered manually."
    )

    print(
        "Judge scores are excluded from "
        "the grading template."
    )


# ============================================================
# SAVE EVALUATION ARTIFACTS
# ============================================================

def save_reports(
    results,
    summary,
    components
):

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    results.to_csv(
        REPORT_DIR / "judge_results.csv",
        index=False
    )

    components.to_csv(
        REPORT_DIR
        / "judge_component_failures.csv",
        index=False
    )

    (
        REPORT_DIR / "judge_summary.json"
    ).write_text(
        json.dumps(
            summary,
            indent=2
        ),
        encoding="utf-8"
    )

    print("\nREPORTS SAVED")

    print("reports/judge_results.csv")
    print("reports/judge_component_failures.csv")
    print("reports/judge_summary.json")


# ============================================================
# MAIN EXECUTION
# ============================================================

def main():

    answers, policies, ranks = load_data()

    results = evaluate_answers(
        answers,
        policies,
        ranks
    )

    summary = calculate_summary(
        results
    )

    components = build_component_table(
        results
    )

    save_reports(
        results,
        summary,
        components
    )

    prepare_human_grading(
        results
    )

    print("\n" + "=" * 70)

    print("JUDGE EVALUATION SUMMARY")

    print(
        json.dumps(
            summary,
            indent=2
        )
    )

    print(
        "\nTechnical assertions: PASSED"
    )

    print(
        "Human evaluation: PENDING"
    )

    print(
        "PART D TASK 6 AUTOMATED "
        "EVALUATION COMPLETED"
    )


if __name__ == "__main__":

    main()

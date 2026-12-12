
from pathlib import Path
from time import perf_counter
import json
import re

import numpy as np
import pandas as pd
import torch

from app.retrieval import (
    EMBEDDING_MODEL,
    CROSS_ENCODER_MODEL,
    RRF_K,
    load_policy_documents,
    get_collection,
    tokenize,
    dense_retrieve,
    bm25_retrieve,
    reciprocal_rank_fusion,
    rerank_candidates
)


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data"

REPORT_DIR = ROOT / "reports"

GOLDEN_PATH = DATA_DIR / "golden_set.json"

REPORT_PATH = (
    REPORT_DIR / "partD_support_assistant.md"
)

SEED = 42

TOP_K = 10

STRATEGIES = [
    "dense",
    "bm25",
    "hybrid",
    "reranked"
]


# ============================================================
# LOAD GOLDEN QUESTIONS
# ============================================================

def load_golden_questions():

    golden = json.loads(
        GOLDEN_PATH.read_text(
            encoding="utf-8"
        )
    )

    documents = load_policy_documents()

    valid_ids = {
        doc["doc_id"]
        for doc in documents
    }

    assert isinstance(golden, list)

    assert len(golden) == 16

    assert len({
        row["question"]
        for row in golden
    }) == 16

    for row in golden:

        assert row["question"].strip()

        assert (
            row["expected_doc_id"]
            in valid_ids
        )

    print("\nGOLDEN SET VALIDATION")

    print("Questions:", len(golden))

    print("Unique questions: PASSED")

    print("Expected policy IDs: PASSED")

    return golden


# ============================================================
# VERIFY RETRIEVAL IMPLEMENTATIONS
# ============================================================

def verify_retrieval_components():

    print("\nRETRIEVAL COMPONENT CHECKS")

    assert tokenize(
        "ZPOL-GC-04"
    ) == [
        "zpol",
        "gc",
        "04"
    ]

    assert tokenize(
        "ZF-330"
    ) == [
        "zf",
        "330"
    ]

    assert tokenize(
        "Refund, PAYMENT! 123."
    ) == [
        "refund",
        "payment",
        "123"
    ]

    print("Regex tokenization: PASSED")

    no_match = bm25_retrieve(
        "zzzznonexistenttoken987654"
    )

    assert no_match == []

    print("BM25 positive-score filter: PASSED")

    sparse = bm25_retrieve(
        "What does ZPOL-GC-04 say?"
    )

    assert all(
        row["bm25_score"] > 0
        for row in sparse
    )

    assert any(
        row["doc_id"] == "ZPOL-GC-04"
        for row in sparse
    )

    print("Policy identifier retrieval: PASSED")

    # Independent RRF test

    document_a = {
        "doc_id": "A",
        "indexed_text": "Policy A",
        "category": "AA"
    }

    document_b = {
        "doc_id": "B",
        "indexed_text": "Policy B",
        "category": "BB"
    }

    document_c = {
        "doc_id": "C",
        "indexed_text": "Policy C",
        "category": "CC"
    }

    dense = [
        document_a,
        document_b
    ]

    sparse = [
        document_b,
        document_c
    ]

    fused = reciprocal_rank_fusion(
        dense,
        sparse,
        top_k=10,
        k=60
    )

    expected = {
        "A": 1 / 61,
        "B": 1 / 62 + 1 / 61,
        "C": 1 / 62
    }

    assert len(fused) == 3

    assert fused[0]["doc_id"] == "B"

    for row in fused:

        assert np.isclose(
            row["rrf_score"],
            expected[row["doc_id"]],
            atol=1e-12,
            rtol=0
        )

    print("Independent RRF calculation: PASSED")

    collection = get_collection()

    assert collection.count() == 18

    print("Persistent collection count: PASSED")


# ============================================================
# EXPECTED DOCUMENT RANK
# ============================================================

def expected_rank(
    results,
    expected_doc_id
):

    for rank, row in enumerate(
        results[:TOP_K],
        start=1
    ):

        if row["doc_id"] == expected_doc_id:

            return rank

    return "miss"


# ============================================================
# RESULT VALIDATION
# ============================================================

def validate_results(
    results,
    valid_ids,
    strategy
):

    assert len(results) <= TOP_K

    ids = [
        row["doc_id"]
        for row in results
    ]

    assert len(ids) == len(set(ids))

    assert set(ids).issubset(valid_ids)

    assert [
        row["rank"]
        for row in results
    ] == list(
        range(1, len(results) + 1)
    )

    score_keys = {
        "dense": "similarity",
        "bm25": "bm25_score",
        "hybrid": "rrf_score",
        "reranked": "cross_encoder_score"
    }

    scores = [
        row[score_keys[strategy]]
        for row in results
    ]

    assert np.isfinite(scores).all()

    assert scores == sorted(
        scores,
        reverse=True
    )

    if strategy == "bm25":

        assert all(
            score > 0
            for score in scores
        )


# ============================================================
# EVALUATE ALL 16 QUESTIONS
# ============================================================

def evaluate_retrievers(golden):

    documents = load_policy_documents()

    valid_ids = {
        doc["doc_id"]
        for doc in documents
    }

    rank_rows = []

    detailed_rows = []

    timing_rows = []

    print("\nGOLDEN QUESTION EVALUATION")

    for question_id, item in enumerate(
        golden,
        start=1
    ):

        question = item["question"]

        expected_id = item["expected_doc_id"]

        print("\n" + "-" * 65)

        print(
            f"Question {question_id}/16"
        )

        print("Question:", question)

        print("Expected:", expected_id)

        # Dense retrieval

        start = perf_counter()

        dense = dense_retrieve(
            question,
            top_k=TOP_K
        )

        dense_time = (
            perf_counter() - start
        )

        # BM25 retrieval

        start = perf_counter()

        sparse = bm25_retrieve(
            question,
            top_k=TOP_K
        )

        sparse_time = (
            perf_counter() - start
        )

        # Hybrid fusion

        start = perf_counter()

        hybrid = reciprocal_rank_fusion(
            dense,
            sparse,
            top_k=TOP_K,
            k=RRF_K
        )

        fusion_time = (
            perf_counter() - start
        )

        # Cross-encoder reranking

        start = perf_counter()

        reranked = rerank_candidates(
            question,
            hybrid,
            top_k=TOP_K
        )

        rerank_time = (
            perf_counter() - start
        )

        # Reranking must not introduce new documents.

        assert {
            row["doc_id"]
            for row in hybrid
        } == {
            row["doc_id"]
            for row in reranked
        }

        strategy_results = {
            "dense": dense,
            "bm25": sparse,
            "hybrid": hybrid,
            "reranked": reranked
        }

        rank_row = {
            "question_id": question_id,
            "question": question,
            "expected_doc_id": expected_id
        }

        for strategy, results in (
            strategy_results.items()
        ):

            validate_results(
                results,
                valid_ids,
                strategy
            )

            rank = expected_rank(
                results,
                expected_id
            )

            rank_row[strategy] = rank

            print(
                f"{strategy:10s}: {rank}"
            )

            for row in results:

                detailed_rows.append({
                    "question_id": question_id,
                    "question": question,
                    "expected_doc_id": expected_id,
                    "strategy": strategy,
                    **row
                })

        rank_rows.append(rank_row)

        timing_rows.append({
            "question_id": question_id,
            "dense_seconds": dense_time,
            "bm25_seconds": sparse_time,
            "hybrid_seconds": (
                dense_time
                + sparse_time
                + fusion_time
            ),
            "reranked_seconds": (
                dense_time
                + sparse_time
                + fusion_time
                + rerank_time
            )
        })

    rank_table = pd.DataFrame(rank_rows)

    detailed_table = pd.DataFrame(
        detailed_rows
    )

    timing_table = pd.DataFrame(
        timing_rows
    )

    assert len(rank_table) == 16

    assert rank_table[
        "question_id"
    ].is_unique

    return (
        rank_table,
        detailed_table,
        timing_table
    )


# ============================================================
# CALCULATE HIT RATE AND MRR
# ============================================================

def calculate_metrics(
    rank_table,
    timing_table
):

    rows = []

    for strategy in STRATEGIES:

        ranks = [
            None if rank == "miss"
            else int(rank)
            for rank in rank_table[strategy]
        ]

        hit_at_1 = sum(
            rank == 1
            for rank in ranks
        )

        hit_at_3 = sum(
            rank is not None
            and rank <= 3
            for rank in ranks
        )

        hit_at_10 = sum(
            rank is not None
            and rank <= 10
            for rank in ranks
        )

        misses = sum(
            rank is None
            for rank in ranks
        )

        reciprocal_ranks = [
            0.0 if rank is None
            else 1.0 / rank
            for rank in ranks
        ]

        mrr = float(
            np.mean(reciprocal_ranks)
        )

        total = len(ranks)

        assert total == 16

        assert hit_at_10 + misses == total

        assert (
            hit_at_1
            <= hit_at_3
            <= hit_at_10
        )

        assert 0 <= mrr <= 1

        rows.append({
            "strategy": strategy,
            "questions": total,
            "hits_at_1": hit_at_1,
            "hits_at_3": hit_at_3,
            "hits_at_10": hit_at_10,
            "misses": misses,
            "hit_rate_at_1": hit_at_1 / total,
            "hit_rate_at_3": hit_at_3 / total,
            "hit_rate_at_10": hit_at_10 / total,
            "mrr": mrr,
            "mean_seconds": float(
                timing_table[
                    f"{strategy}_seconds"
                ].mean()
            )
        })

    metrics = pd.DataFrame(rows)

    # Primary selection: Hit Rate@3.
    # Secondary selection: MRR.
    # Exact ties prefer the simpler retriever.

    metrics["complexity_order"] = (
        metrics["strategy"].map({
            "dense": 0,
            "bm25": 1,
            "hybrid": 2,
            "reranked": 3
        })
    )

    metrics = metrics.sort_values(
        by=[
            "hit_rate_at_3",
            "mrr",
            "complexity_order"
        ],
        ascending=[
            False,
            False,
            True
        ]
    ).reset_index(drop=True)

    metrics = metrics.drop(
        columns="complexity_order"
    )

    print("\nRETRIEVAL STRATEGY LEADERBOARD")

    print(
        metrics.to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}"
        )
    )

    return metrics


# ============================================================
# INDEPENDENT METRIC VERIFICATION
# ============================================================

def verify_metrics(
    rank_table,
    metrics
):

    for strategy in STRATEGIES:

        numeric_ranks = pd.to_numeric(
            rank_table[strategy],
            errors="coerce"
        )

        independent_hit = float(
            numeric_ranks.le(3).sum()
            / len(rank_table)
        )

        independent_mrr = float(
            (1.0 / numeric_ranks)
            .fillna(0)
            .mean()
        )

        row = metrics.loc[
            metrics["strategy"] == strategy
        ].iloc[0]

        assert np.isclose(
            independent_hit,
            row["hit_rate_at_3"],
            atol=1e-12,
            rtol=0
        )

        assert np.isclose(
            independent_mrr,
            row["mrr"],
            atol=1e-12,
            rtol=0
        )

    print("\nIndependent metric checks: PASSED")


# ============================================================
# FAILURE ANALYSIS HELPERS
# ============================================================

def numeric_rank(rank):

    if rank == "miss":

        return 11

    return int(rank)


def analyze_failures(
    rank_table,
    detailed_table
):

    documents = {
        doc["doc_id"]: doc
        for doc in load_policy_documents()
    }

    cases = []

    for row in rank_table.to_dict(
        orient="records"
    ):

        ranks = {
            strategy: numeric_rank(
                row[strategy]
            )
            for strategy in STRATEGIES
        }

        worst_rank = max(
            ranks.values()
        )

        failures = [
            strategy
            for strategy in STRATEGIES
            if ranks[strategy] > 3
        ]

        cases.append({
            **row,
            "worst_rank": worst_rank,
            "failure_count": len(failures)
        })

    cases.sort(
        key=lambda row: (
            -row["failure_count"],
            -row["worst_rank"],
            row["question_id"]
        )
    )

    failed_cases = [
        row for row in cases
        if row["failure_count"] > 0
    ]

    # Analyze at least two distinct questions.
    # If fewer than two failures exist,
    # use the lowest-ranked remaining questions.

    selected = failed_cases[:2]

    for row in cases:

        if len(selected) >= 2:

            break

        if not any(
            existing["question_id"]
            == row["question_id"]
            for existing in selected
        ):

            selected.append(row)

    analysis_rows = []

    print("\nRETRIEVAL FAILURE ANALYSIS")

    for case in selected:

        question_id = case["question_id"]

        question = case["question"]

        expected_id = case["expected_doc_id"]

        policy = documents[expected_id]

        query_tokens = set(
            tokenize(question)
        )

        policy_tokens = set(
            tokenize(policy["indexed_text"])
        )

        common_tokens = sorted(
            query_tokens & policy_tokens
        )

        unmatched_query_tokens = sorted(
            query_tokens - policy_tokens
        )

        failed_strategies = [
            strategy
            for strategy in STRATEGIES
            if numeric_rank(
                case[strategy]
            ) > 3
        ]

        successful_strategies = [
            strategy
            for strategy in STRATEGIES
            if numeric_rank(
                case[strategy]
            ) <= 3
        ]

        top_competitors = []

        for strategy in STRATEGIES:

            subset = detailed_table.loc[
                (
                    detailed_table["question_id"]
                    == question_id
                )
                &
                (
                    detailed_table["strategy"]
                    == strategy
                )
                &
                (
                    detailed_table["rank"]
                    == 1
                )
            ]

            if not subset.empty:

                top_id = subset.iloc[0]["doc_id"]

                top_competitors.append(
                    f"{strategy}: {top_id}"
                )

        if not failed_strategies:

            finding = (
                "No top-3 failure for this question. "
                "Selected as a lowest-ranked case."
            )

        elif (
            "bm25" in failed_strategies
            and "dense" in successful_strategies
        ):

            finding = (
                "Possible vocabulary mismatch: "
                "semantic retrieval succeeds while "
                "keyword retrieval fails. Inspect "
                "the unmatched query terms."
            )

        elif (
            "dense" in failed_strategies
            and "bm25" in successful_strategies
        ):

            finding = (
                "Possible exact-term matching issue: "
                "BM25 succeeds while dense retrieval "
                "fails. Inspect shared identifiers "
                "and distinctive keywords."
            )

        elif not successful_strategies:

            finding = (
                "No retriever fixes the top-3 failure. "
                "Inspect vocabulary mismatch, missing "
                "exact terms and competing policies. "
                "A query rewrite or alias list may help."
            )

        else:

            finding = (
                "Ranking or vocabulary mismatch "
                "requires inspection of the expected "
                "policy and competing documents."
            )

        analysis = {
            "question_id": question_id,
            "question": question,
            "expected_doc_id": expected_id,
            "expected_policy": policy["indexed_text"],
            "dense_rank": case["dense"],
            "bm25_rank": case["bm25"],
            "hybrid_rank": case["hybrid"],
            "reranked_rank": case["reranked"],
            "common_tokens": ", ".join(
                common_tokens
            ),
            "unmatched_query_tokens": ", ".join(
                unmatched_query_tokens
            ),
            "failed_strategies": (
                ", ".join(failed_strategies)
                or "None"
            ),
            "successful_strategies": (
                ", ".join(successful_strategies)
                or "None"
            ),
            "top_ranked_documents": "; ".join(
                top_competitors
            ),
            "preliminary_finding": finding
        }

        analysis_rows.append(analysis)

        print("\n" + "-" * 65)

        for key, value in analysis.items():

            print(f"{key}: {value}")

    assert len(analysis_rows) >= 2

    return pd.DataFrame(analysis_rows)


# ============================================================
# MARKDOWN TABLE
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
# SAVE RESULTS AND DOCUMENTATION
# ============================================================

def save_results(
    rank_table,
    detailed_table,
    timing_table,
    metrics,
    failure_table
):

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    outputs = {
        "retrieval_rank_table.csv": rank_table,
        "retrieval_detailed_results.csv": detailed_table,
        "retrieval_strategy_metrics.csv": metrics,
        "retrieval_failure_analysis.csv": failure_table,
        "retrieval_strategy_timing.csv": timing_table
    }

    for filename, table in outputs.items():

        table.to_csv(
            REPORT_DIR / filename,
            index=False
        )

    best = metrics.iloc[0]

    best_strategy = {
        "strategy": str(best["strategy"]),
        "hit_rate_at_3": float(
            best["hit_rate_at_3"]
        ),
        "mrr": float(best["mrr"]),
        "golden_questions": 16,
        "top_k": TOP_K,
        "rrf_k": RRF_K,
        "selection_rule": (
            "Highest Hit Rate@3, then highest MRR, "
            "then simpler retriever on exact ties"
        ),
        "embedding_model": EMBEDDING_MODEL,
        "cross_encoder_model": CROSS_ENCODER_MODEL
    }

    (
        REPORT_DIR / "retrieval_best_strategy.json"
    ).write_text(
        json.dumps(
            best_strategy,
            indent=2
        ) + "\n",
        encoding="utf-8"
    )

    failure_sections = []

    for row in failure_table.to_dict(
        orient="records"
    ):

        failure_sections.append(
            f"""
#### Question {row['question_id']}

- Question: {row['question']}
- Expected policy: {row['expected_doc_id']}
- Policy text: {row['expected_policy']}
- Dense rank: {row['dense_rank']}
- BM25 rank: {row['bm25_rank']}
- Hybrid rank: {row['hybrid_rank']}
- Reranked rank: {row['reranked_rank']}
- Shared tokens: {row['common_tokens']}
- Unmatched query tokens: {row['unmatched_query_tokens']}
- Failed retrievers: {row['failed_strategies']}
- Successful retrievers: {row['successful_strategies']}
- Top-ranked documents: {row['top_ranked_documents']}

Preliminary analysis: {row['preliminary_finding']}

Manual semantic interpretation is required
before finalizing this failure analysis.
""".strip()
        )

    failure_text = "\n\n".join(
        failure_sections
    )

    section = f"""## Task 3 — Retrieval Strategies and Measurement

### Retrieval configuration

All four retrieval strategies use the same
18 indexed policy strings in the format
`<doc_id>: <text>`.

| Retriever | Implementation |
| --- | --- |
| Dense | Normalized MiniLM embeddings and cosine ChromaDB |
| BM25 | BM25Okapi with letter-and-digit regex tokens |
| Hybrid | Reciprocal Rank Fusion of dense and BM25 top 10 |
| Reranked | Cross-encoder reranking of hybrid top 10 |

The tokenizer uses `re.findall(r"[a-z0-9]+", text.lower())`.
For example, ZPOL-GC-04 becomes zpol, gc and 04.
Only documents with positive BM25 scores are returned.

Reciprocal Rank Fusion uses k = {RRF_K} and
one-based ranks. A document missing from one
retriever receives zero contribution from that
retriever.

The cross-encoder model is
`{CROSS_ENCODER_MODEL}` and runs on CPU.
It reranks existing hybrid candidates without
introducing additional documents.

### Evaluation protocol

The evaluation uses all 16 questions in
`data/golden_set.json`.

Each retriever returns at most 10 policies.
The expected document's rank is recorded.
A document absent from the top 10 is a miss.

Hit Rate@3 is the proportion of questions
whose expected policy appears at ranks 1 to 3.

MRR is the mean reciprocal rank, with a
contribution of zero for missing documents.

### Golden-set rank table

{markdown_table(rank_table)}

### Retrieval strategy comparison

{markdown_table(metrics)}

### Best retriever

Selected strategy: **{best_strategy['strategy']}**

- Hit Rate@3: {best_strategy['hit_rate_at_3']:.6f}
- MRR: {best_strategy['mrr']:.6f}

Selection prioritizes Hit Rate@3 because
Task 4 will retrieve a small context for
answer generation. MRR is the secondary
criterion. Exact ties prefer the simpler
retriever.

### Failure analysis

{failure_text}

### Verification

- Golden questions: 16
- Retrieval strategies: 4
- Expected-document rank outcomes: 64
- Regex tokenizer assertions: PASSED
- Positive BM25 score filter: PASSED
- Independent RRF calculation: PASSED
- Unique candidate IDs: PASSED
- Candidate ranking order: PASSED
- Cross-encoder candidate preservation: PASSED
- Independent Hit Rate@3 calculation: PASSED
- Independent MRR calculation: PASSED

### Limitations

The golden set contains only 16 questions
and is used for both comparison and retriever
selection. These results are not an independent
estimate of performance on unseen questions.

Cross-encoder reranking cannot recover a
relevant document missing from the hybrid
candidate set.

Timing measurements include possible first-use
model initialization and are not a controlled
production latency benchmark.

The preliminary failure analyses require
manual review of policy meaning and vocabulary.

### Reproduction

Run from the repository root:

    PYTHONPATH=. python scripts/partD_retrieval_evaluation.py
"""

    assert REPORT_PATH.is_file()

    previous = REPORT_PATH.read_text(
        encoding="utf-8"
    )

    assert "## Task 2" in previous

    # Preserve subsequent tasks on reruns.

    next_task = re.search(
        r"(?m)^## Task [456]\b",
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

    if "\n## Task 3" in previous:

        previous = previous.split(
            "\n## Task 3",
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

    print(
        REPORT_DIR
        / "retrieval_best_strategy.json"
    )

    print(REPORT_PATH)

    print("\nSELECTED RETRIEVER")

    print(
        json.dumps(
            best_strategy,
            indent=2
        )
    )


# ============================================================
# MAIN
# ============================================================

def main():

    np.random.seed(SEED)

    torch.manual_seed(SEED)

    print("=" * 65)

    print("ZOMATO AI SUPPORT ASSISTANT")

    print(
        "PART D TASK 3 — RETRIEVAL EVALUATION"
    )

    print("=" * 65)

    golden = load_golden_questions()

    verify_retrieval_components()

    (
        rank_table,
        detailed_table,
        timing_table
    ) = evaluate_retrievers(golden)

    print("\nCOMPLETE GOLDEN RANK TABLE")

    print(
        rank_table.to_string(
            index=False
        )
    )

    metrics = calculate_metrics(
        rank_table,
        timing_table
    )

    verify_metrics(
        rank_table,
        metrics
    )

    failure_table = analyze_failures(
        rank_table,
        detailed_table
    )

    save_results(
        rank_table,
        detailed_table,
        timing_table,
        metrics,
        failure_table
    )

    print("\n" + "=" * 65)

    print("Golden questions evaluated: 16")

    print("Retrieval strategies evaluated: 4")

    print("Rank outcomes: 64")

    print("All technical assertions: PASSED")

    print(
        "PART D TASK 3 TECHNICAL EVALUATION COMPLETED"
    )

    print(
        "Manual failure-analysis review pending."
    )

    print("=" * 65)


if __name__ == "__main__":

    main()

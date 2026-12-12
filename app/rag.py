
from pathlib import Path
from functools import lru_cache
from typing import Any
import json
import math

from app.llm import generate_text

from app.retrieval import (
    dense_retrieve,
    retrieve
)


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

PROMPT_PATH = ROOT / "prompts" / "rag_answer.txt"

STRATEGY_PATH = (
    ROOT / "reports" / "retrieval_best_strategy.json"
)

THRESHOLD_PATH = (
    ROOT / "reports" / "rag_selected_threshold.json"
)

REFUSAL_MESSAGE = (
    "I don't have information about that. "
    "Please contact support."
)

CONTEXT_TOP_K = 3

MAX_NEW_TOKENS = 128

THRESHOLD_CANDIDATES = (
    0.25,
    0.30,
    0.35,
    0.40,
    0.45,
    0.50
)


# ============================================================
# LOAD RAG PROMPT
# ============================================================

@lru_cache(maxsize=1)
def load_rag_prompt() -> str:

    template = PROMPT_PATH.read_text(
        encoding="utf-8"
    )

    assert "{context}" in template

    assert "{question}" in template

    assert (
        "Answer only using the context below. "
        "If the answer is not in the context, "
        "say you do not know"
    ) in template

    return template


# ============================================================
# LOAD BEST RETRIEVAL STRATEGY
# ============================================================

@lru_cache(maxsize=1)
def load_best_strategy() -> str:

    configuration = json.loads(
        STRATEGY_PATH.read_text(
            encoding="utf-8"
        )
    )

    strategy = str(
        configuration["strategy"]
    )

    valid_strategies = {
        "dense",
        "bm25",
        "hybrid",
        "reranked"
    }

    if strategy not in valid_strategies:

        raise ValueError(
            f"Invalid retrieval strategy: {strategy}"
        )

    return strategy


# ============================================================
# LOAD CALIBRATED THRESHOLD
# ============================================================

def load_selected_threshold() -> float:

    if not THRESHOLD_PATH.is_file():

        raise FileNotFoundError(
            "Selected threshold does not exist. "
            "Run scripts/partD_rag_evaluation.py first."
        )

    configuration = json.loads(
        THRESHOLD_PATH.read_text(
            encoding="utf-8"
        )
    )

    threshold = float(
        configuration["threshold"]
    )

    if threshold not in THRESHOLD_CANDIDATES:

        raise ValueError(
            f"Unexpected threshold: {threshold}"
        )

    return threshold


# ============================================================
# DENSE COSINE SIMILARITY
# ============================================================

def get_top_dense_similarity(
    question: str
) -> dict[str, Any]:

    if not question.strip():

        raise ValueError(
            "Question cannot be empty."
        )

    results = dense_retrieve(
        question,
        top_k=1
    )

    if not results:

        return {
            "doc_id": None,
            "distance": None,
            "similarity": -1.0
        }

    top = results[0]

    distance = float(
        top["distance"]
    )

    similarity = 1.0 - distance

    assert math.isfinite(similarity)

    assert math.isclose(
        similarity,
        float(top["similarity"]),
        abs_tol=1e-6,
        rel_tol=0
    )

    return {
        "doc_id": top["doc_id"],
        "distance": distance,
        "similarity": similarity
    }


# ============================================================
# THRESHOLD GUARDRAIL
# ============================================================

def passes_threshold(
    similarity: float,
    threshold: float
) -> bool:

    if not math.isfinite(similarity):

        raise ValueError(
            "Similarity must be finite."
        )

    if not math.isfinite(threshold):

        raise ValueError(
            "Threshold must be finite."
        )

    if not -1.0 <= threshold <= 1.0:

        raise ValueError(
            "Threshold must be between -1 and 1."
        )

    return similarity >= threshold


# ============================================================
# BUILD RETRIEVED CONTEXT
# ============================================================

def build_context(
    documents: list[dict]
) -> str:

    if not documents:

        raise ValueError(
            "No policy documents supplied."
        )

    context = "\n\n".join(
        str(document["indexed_text"])
        for document in documents
    )

    return context


# ============================================================
# BUILD AUGMENTED PROMPT
# ============================================================

def build_rag_prompt(
    question: str,
    documents: list[dict]
) -> str:

    template = load_rag_prompt()

    context = build_context(
        documents
    )

    prompt = template.format(
        context=context,
        question=question
    )

    return prompt


# ============================================================
# STANDARD REFUSAL RESULT
# ============================================================

def refusal_result(
    question: str,
    dense_result: dict[str, Any],
    threshold: float,
    strategy: str,
    reason: str,
    sources: list[str] | None = None,
    context: str = "",
    generated: bool = False
) -> dict[str, Any]:

    return {
        "question": question,
        "answer": REFUSAL_MESSAGE,
        "refused": True,
        "refusal_reason": reason,
        "threshold_passed": passes_threshold(
            float(dense_result["similarity"]),
            threshold
        ),
        "dense_similarity": float(
            dense_result["similarity"]
        ),
        "dense_doc_id": dense_result["doc_id"],
        "threshold": threshold,
        "retrieval_strategy": strategy,
        "sources": sources or [],
        "context": context,
        "generated": generated
    }


# ============================================================
# COMPLETE RAG PIPELINE
# ============================================================

def answer(
    question: str,
    threshold: float | None = None
) -> dict[str, Any]:

    question = question.strip()

    if not question:

        raise ValueError(
            "Question cannot be empty."
        )

    if threshold is None:

        threshold = load_selected_threshold()

    strategy = load_best_strategy()

    # Step 1: calculate dense cosine similarity.

    dense_result = get_top_dense_similarity(
        question
    )

    similarity = float(
        dense_result["similarity"]
    )

    # Step 2: refuse below the threshold.
    # No generation or reranking is performed.

    if not passes_threshold(
        similarity,
        threshold
    ):

        return refusal_result(
            question=question,
            dense_result=dense_result,
            threshold=threshold,
            strategy=strategy,
            reason="below_similarity_threshold"
        )

    # Step 3: retrieve with the winning strategy.

    documents = retrieve(
        question,
        strategy=strategy,
        top_k=CONTEXT_TOP_K
    )

    if not documents:

        return refusal_result(
            question=question,
            dense_result=dense_result,
            threshold=threshold,
            strategy=strategy,
            reason="no_retrieved_context"
        )

    sources = [
        str(document["doc_id"])
        for document in documents
    ]

    context = build_context(
        documents
    )

    # Step 4: build the augmented prompt.

    prompt = build_rag_prompt(
        question,
        documents
    )

    # Step 5: generate using the existing local LLM.

    response = generate_text(
        prompt,
        max_new_tokens=MAX_NEW_TOKENS,
        system_prompt=(
            "You are a customer support policy "
            "assistant. Follow the supplied policy "
            "context and do not invent information."
        )
    ).strip()

    # Step 6: handle an empty generation.

    if not response:

        return refusal_result(
            question=question,
            dense_result=dense_result,
            threshold=threshold,
            strategy=strategy,
            reason="empty_model_output",
            sources=sources,
            context=context,
            generated=True
        )

    # Step 7: detect the model's standard refusal.

    if response == REFUSAL_MESSAGE:

        return refusal_result(
            question=question,
            dense_result=dense_result,
            threshold=threshold,
            strategy=strategy,
            reason="model_refusal",
            sources=sources,
            context=context,
            generated=True
        )

    # Step 8: return answer and retrieval metadata.

    return {
        "question": question,
        "answer": response,
        "refused": False,
        "refusal_reason": None,
        "threshold_passed": True,
        "dense_similarity": similarity,
        "dense_doc_id": dense_result["doc_id"],
        "threshold": threshold,
        "retrieval_strategy": strategy,
        "sources": sources,
        "context": context,
        "generated": True
    }

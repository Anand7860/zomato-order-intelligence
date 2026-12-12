
from pathlib import Path
from functools import lru_cache
from typing import Any

import json
import re

import numpy as np
import torch
import chromadb
from chromadb.api.types import Metadata

from sentence_transformers import SentenceTransformer


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

POLICY_PATH = ROOT / "data/help_center.json"

CHROMA_PATH = ROOT / "chroma_store"

COLLECTION_NAME = "zomato_help_center"

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

EMBEDDING_DIMENSION = 384

DEVICE = "cpu"

SEED = 42


# ============================================================
# STEP 1: LOAD POLICY DOCUMENTS
# ============================================================

def load_policy_documents() -> list[dict]:

    assert POLICY_PATH.is_file(), (
        "Policy dataset not found."
    )

    documents = json.loads(
        POLICY_PATH.read_text(encoding="utf-8")
    )

    assert isinstance(documents, list)

    assert len(documents) == 18

    processed = []

    seen_ids = set()

    for document in documents:

        doc_id = document["doc_id"]

        text = document["text"]

        assert isinstance(doc_id, str)

        assert isinstance(text, str)

        assert text.strip()

        assert re.fullmatch(
            r"ZPOL-[A-Z]{2}-\d{2}",
            doc_id
        )

        assert doc_id not in seen_ids

        seen_ids.add(doc_id)

        category = doc_id.split("-")[1]

        indexed_text = f"{doc_id}: {text}"

        processed.append({
            "doc_id": doc_id,
            "text": text,
            "indexed_text": indexed_text,
            "category": category
        })

    assert len(seen_ids) == 18

    return processed


# ============================================================
# STEP 2: LOAD EMBEDDING MODEL
# ============================================================

@lru_cache(maxsize=1)
def load_embedding_model():

    torch.manual_seed(SEED)

    torch.set_num_threads(4)

    print(
        f"Loading embedding model: "
        f"{EMBEDDING_MODEL}"
    )

    model = SentenceTransformer(
        EMBEDDING_MODEL,
        device=DEVICE
    )

    model.eval()

    dimension = (
        model.get_sentence_embedding_dimension()
    )

    assert dimension == EMBEDDING_DIMENSION

    print("Embedding model loaded successfully.")

    return model


# ============================================================
# STEP 3: GENERATE NORMALIZED EMBEDDINGS
# ============================================================

def embed_texts(
    texts: list[str]
) -> np.ndarray:

    assert len(texts) > 0

    assert all(
        isinstance(text, str) and text.strip()
        for text in texts
    )

    model = load_embedding_model()

    embeddings = model.encode(
        texts,
        batch_size=16,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False
    )

    embeddings = np.asarray(
        embeddings,
        dtype=np.float32
    )

    expected_shape = (
        len(texts),
        EMBEDDING_DIMENSION
    )

    assert embeddings.shape == expected_shape

    assert np.isfinite(embeddings).all()

    norms = np.linalg.norm(
        embeddings,
        axis=1
    )

    assert np.allclose(
        norms,
        1.0,
        atol=1e-6,
        rtol=0
    ), "Embeddings are not unit vectors."

    return embeddings


# ============================================================
# STEP 4: CONNECT TO PERSISTENT CHROMADB
# ============================================================

@lru_cache(maxsize=1)
def get_chroma_client():

    CHROMA_PATH.mkdir(
        parents=True,
        exist_ok=True
    )

    client = chromadb.PersistentClient(
        path=str(CHROMA_PATH)
    )

    return client


def get_collection():

    client = get_chroma_client()

    collection = client.get_collection(
        name=COLLECTION_NAME,
        embedding_function=None
    )

    return collection


# ============================================================
# STEP 5: BUILD VECTOR INDEX
# ============================================================

def build_vector_index(
    documents: list[dict]
):

    assert len(documents) == 18

    indexed_texts = [
        doc["indexed_text"]
        for doc in documents
    ]

    embeddings = embed_texts(
        indexed_texts
    )

    ids = [
        doc["doc_id"]
        for doc in documents
    ]

    metadata: list[Metadata] = [
    {
        "category": str(doc["category"])
    }
    for doc in documents
   ]
    client = get_chroma_client()

    existing_names = [
        collection.name
        for collection in client.list_collections()
    ]

    # Rebuild only our own collection.
    # Other ChromaDB collections remain untouched.

    if COLLECTION_NAME in existing_names:

        client.delete_collection(
            name=COLLECTION_NAME
        )

        print(
            "Existing policy collection removed."
        )

    collection = client.create_collection(
        name=COLLECTION_NAME,
        embedding_function=None,
        configuration={
            "hnsw": {
                "space": "cosine"
            }
        }
    )

    collection.add(
        ids=ids,
        documents=indexed_texts,
        embeddings=embeddings.tolist(),
        metadatas=metadata
    )

    assert collection.count() == len(documents)

    return collection, embeddings


# ============================================================
# STEP 6: DENSE COSINE RETRIEVAL
# ============================================================

def dense_retrieve(
    question: str,
    top_k: int = 10,
    category: str | None = None
) -> list[dict]:

    if not question.strip():

        raise ValueError(
            "Question must not be empty."
        )

    if top_k < 1:

        raise ValueError(
            "top_k must be at least 1."
        )

    collection = get_collection()

    query_embedding = embed_texts(
        [question]
    )

    query_arguments: dict[str, Any] = {
        "query_embeddings": (
            query_embedding.tolist()
        ),
        "n_results": min(
            top_k,
            collection.count()
        ),
        "include": [
            "documents",
            "metadatas",
            "distances"
        ]
    }

    if category is not None:

        query_arguments["where"] = {
            "category": category.upper()
        }

    result = collection.query(
        **query_arguments
    )

    ids = result["ids"][0]

    documents = result["documents"]

    metadatas = result["metadatas"]

    distances = result["distances"]

    assert documents is not None

    assert metadatas is not None

    assert distances is not None

    retrieved = []

    for doc_id, text, metadata, distance in zip(
        ids,
        documents[0],
        metadatas[0],
        distances[0]
    ):

        distance = float(distance)

        similarity = 1.0 - distance

        assert np.isfinite(similarity)

        assert -1.000001 <= similarity <= 1.000001

        retrieved.append({
            "doc_id": doc_id,
            "indexed_text": text,
            "category": metadata["category"],
            "distance": distance,
            "similarity": similarity
        })

    # Deterministic tie-breaking by document ID.

    retrieved.sort(
        key=lambda row: (
            -row["similarity"],
            row["doc_id"]
        )
    )

    for rank, document in enumerate(
        retrieved,
        start=1
    ):

        document["rank"] = rank

    return retrieved



# ============================================================
# PART D TASK 3: ADVANCED RETRIEVAL STRATEGIES
# ============================================================

from collections import defaultdict

from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder


CROSS_ENCODER_MODEL = (
    "cross-encoder/ms-marco-MiniLM-L6-v2"
)

RRF_K = 60
RETRIEVAL_TOP_K = 10


# ============================================================
# TOKENIZATION
# ============================================================

def tokenize(text: str) -> list[str]:

    return re.findall(
        r"[a-z0-9]+",
        text.lower()
    )


# ============================================================
# BM25 INDEX
# ============================================================

@lru_cache(maxsize=1)
def load_bm25_index():

    documents = load_policy_documents()

    tokenized_corpus = [
        tokenize(doc["indexed_text"])
        for doc in documents
    ]

    assert len(tokenized_corpus) == 18

    assert all(tokenized_corpus)

    bm25 = BM25Okapi(tokenized_corpus)

    return documents, bm25


# ============================================================
# SPARSE RETRIEVAL: BM25
# ============================================================

def bm25_retrieve(
    question: str,
    top_k: int = RETRIEVAL_TOP_K
) -> list[dict]:

    if not question.strip():

        raise ValueError(
            "Question cannot be empty."
        )

    if top_k < 1:

        raise ValueError(
            "top_k must be at least 1."
        )

    documents, bm25 = load_bm25_index()

    query_tokens = tokenize(question)

    if not query_tokens:

        return []

    scores = np.asarray(
        bm25.get_scores(query_tokens),
        dtype=float
    )

    assert len(scores) == len(documents)

    assert np.isfinite(scores).all()

    results = []

    for document, score in zip(
        documents,
        scores
    ):

        # Only positive BM25 scores are allowed.

        if score <= 0:

            continue

        results.append({
            "doc_id": document["doc_id"],
            "indexed_text": document["indexed_text"],
            "category": document["category"],
            "bm25_score": float(score)
        })

    results.sort(
        key=lambda row: (
            -row["bm25_score"],
            row["doc_id"]
        )
    )

    results = results[:top_k]

    for rank, row in enumerate(
        results,
        start=1
    ):

        row["rank"] = rank

    return results


# ============================================================
# RECIPROCAL RANK FUSION
# ============================================================

def reciprocal_rank_fusion(
    dense_results: list[dict],
    sparse_results: list[dict],
    top_k: int = RETRIEVAL_TOP_K,
    k: int = RRF_K
) -> list[dict]:

    if k < 1 or top_k < 1:

        raise ValueError(
            "k and top_k must be positive."
        )

    scores: dict[str, float] = defaultdict(float)

    document_lookup: dict[str, dict] = {}

    dense_ranks: dict[str, int] = {}

    sparse_ranks: dict[str, int] = {}

    # Dense ranking contribution

    for rank, row in enumerate(
        dense_results[:10],
        start=1
    ):

        doc_id = row["doc_id"]

        scores[doc_id] += 1.0 / (k + rank)

        document_lookup[doc_id] = row

        dense_ranks[doc_id] = rank

    # Sparse ranking contribution

    for rank, row in enumerate(
        sparse_results[:10],
        start=1
    ):

        doc_id = row["doc_id"]

        scores[doc_id] += 1.0 / (k + rank)

        document_lookup[doc_id] = row

        sparse_ranks[doc_id] = rank

    results = []

    for doc_id, score in scores.items():

        document = document_lookup[doc_id]

        results.append({
            "doc_id": doc_id,
            "indexed_text": document["indexed_text"],
            "category": document["category"],
            "rrf_score": float(score),
            "dense_rank": dense_ranks.get(doc_id),
            "bm25_rank": sparse_ranks.get(doc_id)
        })

    results.sort(
        key=lambda row: (
            -row["rrf_score"],
            row["doc_id"]
        )
    )

    results = results[:top_k]

    for rank, row in enumerate(
        results,
        start=1
    ):

        row["rank"] = rank

    return results


# ============================================================
# HYBRID RETRIEVAL
# ============================================================

def hybrid_retrieve(
    question: str,
    top_k: int = RETRIEVAL_TOP_K
) -> list[dict]:

    dense_results = dense_retrieve(
        question,
        top_k=10
    )

    sparse_results = bm25_retrieve(
        question,
        top_k=10
    )

    return reciprocal_rank_fusion(
        dense_results=dense_results,
        sparse_results=sparse_results,
        top_k=top_k,
        k=RRF_K
    )


# ============================================================
# CROSS-ENCODER MODEL
# ============================================================

@lru_cache(maxsize=1)
def load_cross_encoder():

    torch.manual_seed(42)

    torch.set_num_threads(4)

    model = CrossEncoder(
        CROSS_ENCODER_MODEL,
        device="cpu"
    )

    assert model.model is not None, "Cross-Encoder model failed to load."
    model.model.eval()

    return model


# ============================================================
# CROSS-ENCODER RERANKING
# ============================================================

def rerank_candidates(
    question: str,
    candidates: list[dict],
    top_k: int = RETRIEVAL_TOP_K
) -> list[dict]:

    if not question.strip():

        raise ValueError(
            "Question cannot be empty."
        )

    if top_k < 1:

        raise ValueError(
            "top_k must be positive."
        )

    candidates = candidates[:10]

    if not candidates:

        return []

    model = load_cross_encoder()

    pairs = [
        (
            question,
            row["indexed_text"]
        )
        for row in candidates
    ]

    scores = np.asarray(
        model.predict(
            pairs,
            batch_size=16,
            show_progress_bar=False,
            convert_to_numpy=True
        ),
        dtype=float
    ).reshape(-1)

    assert len(scores) == len(candidates)

    assert np.isfinite(scores).all()

    results = []

    for row, score in zip(
        candidates,
        scores
    ):

        result = dict(row)

        result["hybrid_rank"] = row["rank"]

        result["cross_encoder_score"] = float(score)

        results.append(result)

    results.sort(
        key=lambda row: (
            -row["cross_encoder_score"],
            row["doc_id"]
        )
    )

    results = results[:top_k]

    for rank, row in enumerate(
        results,
        start=1
    ):

        row["rank"] = rank

    return results


# ============================================================
# COMPLETE RERANKED RETRIEVER
# ============================================================

def reranked_retrieve(
    question: str,
    top_k: int = RETRIEVAL_TOP_K
) -> list[dict]:

    candidates = hybrid_retrieve(
        question,
        top_k=10
    )

    return rerank_candidates(
        question,
        candidates,
        top_k=top_k
    )


# ============================================================
# UNIFIED RETRIEVAL INTERFACE
# ============================================================

def retrieve(
    question: str,
    strategy: str = "dense",
    top_k: int = RETRIEVAL_TOP_K
) -> list[dict]:

    retrievers = {
        "dense": dense_retrieve,
        "bm25": bm25_retrieve,
        "hybrid": hybrid_retrieve,
        "reranked": reranked_retrieve
    }

    if strategy not in retrievers:

        raise ValueError(
            f"Unknown retrieval strategy: {strategy}"
        )

    return retrievers[strategy](
        question,
        top_k=top_k
    )

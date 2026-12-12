
from pathlib import Path
import json

import numpy as np
import pandas as pd

from langchain_text_splitters import (
    RecursiveCharacterTextSplitter
)

from app.retrieval import (
    EMBEDDING_MODEL,
    EMBEDDING_DIMENSION,
    COLLECTION_NAME,
    CHROMA_PATH,
    load_policy_documents,
    build_vector_index,
    get_collection,
    embed_texts,
    dense_retrieve
)


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

REPORT_DIR = ROOT / "reports"

REPORT_PATH = REPORT_DIR / "partD_support_assistant.md"

SEED = 42
CHUNK_SIZE = 300
CHUNK_OVERLAP = 0


# ============================================================
# STEP 1: CORPUS INSPECTION
# ============================================================

def inspect_corpus(documents):

    print("\nPOLICY CORPUS INSPECTION")

    print("Total documents:", len(documents))

    corpus = pd.DataFrame(documents)

    corpus["text_length"] = corpus["text"].str.len()

    corpus["indexed_length"] = (
        corpus["indexed_text"].str.len()
    )

    max_text_length = int(
        corpus["text_length"].max()
    )

    max_indexed_length = int(
        corpus["indexed_length"].max()
    )

    print(
        "Longest original policy:",
        max_text_length,
        "characters"
    )

    print(
        "Longest indexed policy:",
        max_indexed_length,
        "characters"
    )

    print("\nPOLICY CATEGORY DISTRIBUTION")

    print(
        corpus["category"]
        .value_counts()
        .sort_index()
        .to_string()
    )

    print("\nDOCUMENT LENGTHS")

    print(
        corpus[
            [
                "doc_id",
                "category",
                "text_length",
                "indexed_length"
            ]
        ].to_string(index=False)
    )

    print("\nFIRST INDEXED DOCUMENT")

    print(documents[0]["indexed_text"])

    assert len(corpus) == 18

    assert corpus["doc_id"].is_unique

    assert (
        corpus["indexed_length"]
        ==
        corpus["text_length"]
        + corpus["doc_id"].str.len()
        + 2
    ).all()

    print("Corpus assertions: PASSED")

    return (
        corpus,
        max_text_length,
        max_indexed_length
    )


# ============================================================
# STEP 2: CHUNKING VERIFICATION
# ============================================================

def verify_chunking(documents):

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP
    )

    results = []

    print("\nTEXT SPLITTING VERIFICATION")

    print("Chunk size:", CHUNK_SIZE)

    print("Chunk overlap:", CHUNK_OVERLAP)

    for document in documents:

        original_chunks = splitter.split_text(
            document["text"]
        )

        indexed_chunks = splitter.split_text(
            document["indexed_text"]
        )

        assert len(original_chunks) == 1

        assert len(indexed_chunks) == 1

        assert (
            original_chunks[0]
            == document["text"]
        )

        assert (
            indexed_chunks[0]
            == document["indexed_text"]
        )

        results.append({
            "doc_id": document["doc_id"],
            "original_chunks": len(original_chunks),
            "indexed_chunks": len(indexed_chunks)
        })

    chunk_table = pd.DataFrame(results)

    original_total = int(
        chunk_table["original_chunks"].sum()
    )

    indexed_total = int(
        chunk_table["indexed_chunks"].sum()
    )

    assert original_total == 18

    assert indexed_total == 18

    print("Original policy chunks:", original_total)

    print("Indexed policy chunks:", indexed_total)

    print("One document equals one chunk: PASSED")

    print("Policy text preservation: PASSED")

    return chunk_table


# ============================================================
# STEP 3: VERIFY EMBEDDINGS
# ============================================================

def verify_embeddings(embeddings):

    print("\nEMBEDDING VERIFICATION")

    print("Model:", EMBEDDING_MODEL)

    print("Embedding shape:", embeddings.shape)

    print("Data type:", embeddings.dtype)

    norms = np.linalg.norm(
        embeddings,
        axis=1
    )

    min_norm = float(norms.min())

    max_norm = float(norms.max())

    max_deviation = float(
        np.max(np.abs(norms - 1.0))
    )

    assert embeddings.shape == (
        18,
        EMBEDDING_DIMENSION
    )

    assert np.isfinite(embeddings).all()

    assert np.allclose(
        norms,
        1.0,
        atol=1e-6,
        rtol=0
    )

    print(f"Minimum norm: {min_norm:.8f}")

    print(f"Maximum norm: {max_norm:.8f}")

    print(
        f"Maximum unit-norm deviation: "
        f"{max_deviation:.10f}"
    )

    print("Embedding dimension: PASSED")

    print("Unit vector normalization: PASSED")

    return {
        "rows": int(embeddings.shape[0]),
        "dimensions": int(embeddings.shape[1]),
        "minimum_norm": min_norm,
        "maximum_norm": max_norm,
        "maximum_norm_deviation": max_deviation
    }


# ============================================================
# STEP 4: VERIFY STORED COLLECTION
# ============================================================

def verify_collection(
    documents,
    original_embeddings
):

    collection = get_collection()

    print("\nCHROMADB COLLECTION VERIFICATION")

    print("Collection:", collection.name)

    print("Storage path:", CHROMA_PATH)

    print("Collection count:", collection.count())

    assert collection.name == COLLECTION_NAME

    assert collection.count() == 18

    configuration = collection.configuration

    hnsw_config = configuration.get("hnsw")

    assert hnsw_config is not None

    assert hnsw_config.get("space") == "cosine"

    print("Distance metric: cosine")

    stored = collection.get(
        include=[
            "documents",
            "metadatas",
            "embeddings"
        ]
    )

    stored_ids = stored["ids"]

    stored_documents = stored["documents"]

    stored_metadata = stored["metadatas"]

    stored_embeddings = stored["embeddings"]

    assert stored_documents is not None

    assert stored_metadata is not None

    assert stored_embeddings is not None

    expected = {
        doc["doc_id"]: doc
        for doc in documents
    }

    assert set(stored_ids) == set(expected)

    stored_vectors = np.asarray(
        stored_embeddings,
        dtype=np.float32
    )

    assert stored_vectors.shape == (
        18,
        EMBEDDING_DIMENSION
    )

    expected_vectors = {
        doc["doc_id"]: vector
        for doc, vector in zip(
            documents,
            original_embeddings
        )
    }

    for index, doc_id in enumerate(stored_ids):

        assert (
            stored_documents[index]
            == expected[doc_id]["indexed_text"]
        )

        metadata = stored_metadata[index]

        assert metadata is not None

        assert (
            metadata["category"]
            == expected[doc_id]["category"]
        )

        assert np.allclose(
            stored_vectors[index],
            expected_vectors[doc_id],
            atol=1e-6,
            rtol=0
        )

    stored_norms = np.linalg.norm(
        stored_vectors,
        axis=1
    )

    assert np.allclose(
        stored_norms,
        1.0,
        atol=1e-6,
        rtol=0
    )

    print("Cosine configuration: PASSED")

    print("Stored document IDs: PASSED")

    print("Indexed document strings: PASSED")

    print("Category metadata: PASSED")

    print("Stored embedding consistency: PASSED")

    print("Stored vector normalization: PASSED")

    return collection.count()


# ============================================================
# STEP 5: METADATA-FILTERED RETRIEVAL
# ============================================================

def verify_filtered_query(
    documents,
    embeddings
):

    question = (
        "How long does it take to receive "
        "my refund after a cancelled order?"
    )

    category = "RF"

    expected_count = sum(
        doc["category"] == category
        for doc in documents
    )

    assert expected_count > 0

    print("\nMETADATA-FILTERED RETRIEVAL")

    print("Question:", question)

    print(
        "Metadata filter:",
        {"category": category}
    )

    print(
        "Available refund policies:",
        expected_count
    )

    results = dense_retrieve(
        question,
        top_k=3,
        category=category
    )

    assert len(results) == min(
        3,
        expected_count
    )

    assert all(
        row["category"] == category
        for row in results
    )

    query_vector = embed_texts(
        [question]
    )[0]

    document_vectors = {
        doc["doc_id"]: vector
        for doc, vector in zip(
            documents,
            embeddings
        )
    }

    for row in results:

        manual_similarity = float(
            np.dot(
                query_vector,
                document_vectors[row["doc_id"]]
            )
        )

        assert np.isclose(
            row["similarity"],
            manual_similarity,
            atol=1e-5,
            rtol=0
        )

        row["manual_cosine"] = manual_similarity

        print(f"\nRank: {row['rank']}")

        print(f"Document ID: {row['doc_id']}")

        print(f"Category: {row['category']}")

        print(
            f"Cosine distance: "
            f"{row['distance']:.6f}"
        )

        print(
            f"Cosine similarity: "
            f"{row['similarity']:.6f}"
        )

        print(
            f"Manual cosine: "
            f"{manual_similarity:.6f}"
        )

        print(f"Policy: {row['indexed_text']}")

    similarities = [
        row["similarity"]
        for row in results
    ]

    assert similarities == sorted(
        similarities,
        reverse=True
    )

    print("\nMetadata filter: PASSED")

    print("Cosine conversion: PASSED")

    print("Independent dot-product check: PASSED")

    print("Retrieval ranking: PASSED")

    return (
        question,
        category,
        pd.DataFrame(results)
    )


# ============================================================
# STEP 6: VERIFY UNFILTERED RETRIEVAL
# ============================================================

def verify_unfiltered_query():

    question = (
        "What is the policy for changing "
        "my registered mobile number?"
    )

    results = dense_retrieve(
        question,
        top_k=3
    )

    assert len(results) == 3

    print("\nUNFILTERED RETRIEVAL")

    print("Question:", question)

    for row in results:

        print(
            f"{row['rank']}. "
            f"{row['doc_id']} | "
            f"Similarity: "
            f"{row['similarity']:.6f}"
        )

    print("Unfiltered retrieval: PASSED")

    return question, pd.DataFrame(results)


# ============================================================
# STEP 7: MARKDOWN TABLE HELPER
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
# STEP 8: SAVE RESULTS AND REPORT
# ============================================================

def save_results(
    corpus,
    max_text_length,
    max_indexed_length,
    chunk_table,
    embedding_stats,
    collection_count,
    filtered_question,
    filter_category,
    filtered_results,
    unfiltered_question,
    unfiltered_results
):

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    corpus.to_csv(
        REPORT_DIR / "retrieval_corpus.csv",
        index=False
    )

    chunk_table.to_csv(
        REPORT_DIR / "retrieval_chunking.csv",
        index=False
    )

    filtered_results.to_csv(
        REPORT_DIR / "retrieval_filtered_query.csv",
        index=False
    )

    unfiltered_results.to_csv(
        REPORT_DIR / "retrieval_unfiltered_query.csv",
        index=False
    )

    statistics = {
        "embedding_model": EMBEDDING_MODEL,
        "collection": COLLECTION_NAME,
        "distance_metric": "cosine",
        "document_count": collection_count,
        "max_original_length": max_text_length,
        "max_indexed_length": max_indexed_length,
        "chunk_size": CHUNK_SIZE,
        "chunk_overlap": CHUNK_OVERLAP,
        "original_chunks": int(
            chunk_table["original_chunks"].sum()
        ),
        "indexed_chunks": int(
            chunk_table["indexed_chunks"].sum()
        ),
        **embedding_stats
    }

    statistics_path = (
        REPORT_DIR / "retrieval_index_stats.json"
    )

    statistics_path.write_text(
        json.dumps(
            statistics,
            indent=2
        ) + "\n",
        encoding="utf-8"
    )

    category_counts = (
        corpus["category"]
        .value_counts()
        .sort_index()
        .rename_axis("category")
        .reset_index(name="documents")
    )

    section = f"""## Task 2 — Retrieval Index

### Corpus construction

The retrieval corpus contains {collection_count}
policy documents from data/help_center.json.

Every document is indexed using the format
`<doc_id>: <text>`.

Including policy identifiers allows retrieval
using both natural language and policy references.

The same indexed strings will be used by all
retrieval strategies and the similarity-threshold
guardrail.

### Policy category distribution

{markdown_table(category_counts)}

### Document lengths

| Measurement | Actual result |
| --- | ---: |
| Total policy documents | {collection_count} |
| Longest original policy | {max_text_length} characters |
| Longest indexed policy | {max_indexed_length} characters |
| Chunk size | {CHUNK_SIZE} characters |
| Chunk overlap | {CHUNK_OVERLAP} characters |
| Original policy chunks | {statistics['original_chunks']} |
| Indexed policy chunks | {statistics['indexed_chunks']} |

### Chunking verification

{markdown_table(chunk_table)}

All 18 original policy texts and all 18 indexed
strings remain single chunks with the recursive
character splitter.

Each policy is a short, self-contained unit.
Further splitting could separate conditions,
exceptions or time limits from their policy
statement and identifier, reducing retrieval
quality. One document is therefore one chunk.

### Embedding configuration

- Model: {EMBEDDING_MODEL}
- Device: CPU
- Normalized embeddings: enabled
- Embedding dimensions: {embedding_stats['dimensions']}
- Embedding matrix: ({embedding_stats['rows']}, {embedding_stats['dimensions']})
- Minimum vector norm: {embedding_stats['minimum_norm']:.8f}
- Maximum vector norm: {embedding_stats['maximum_norm']:.8f}
- Maximum norm deviation: {embedding_stats['maximum_norm_deviation']:.10f}
- Unit-norm tolerance: 1e-6

The same embedding model and normalization
function are used for policy documents and
customer questions.

### Persistent vector database

- Database: ChromaDB
- Storage directory: chroma_store/
- Collection: {COLLECTION_NAME}
- Distance metric: cosine
- Collection count: {collection_count}
- Metadata: category extracted from the policy ID

ChromaDB returns cosine distance. Cosine
similarity is calculated as 1 minus distance.

The database is excluded from Git and can be
rebuilt using:

```bash
PYTHONPATH=. python scripts/partD_build_index.py
```

### Metadata-filtered retrieval

Question: {filtered_question}

Metadata filter: category = {filter_category}

{markdown_table(filtered_results)}

All returned documents belong to the requested
refund category. The similarity scores were
independently verified against the dot product
of normalized query and document embeddings.

### Unfiltered retrieval

Question: {unfiltered_question}

{markdown_table(unfiltered_results)}

### Verification

- Corpus validation: PASSED
- Unique document identifiers: PASSED
- Original and indexed document lengths: MEASURED
- One document per chunk: PASSED
- Policy text preservation: PASSED
- Embedding dimension: PASSED
- Unit vector normalization: PASSED
- Cosine configuration: PASSED
- Collection count: PASSED
- Stored document strings: PASSED
- Stored category metadata: PASSED
- Stored embedding consistency: PASSED
- Metadata-filtered retrieval: PASSED
- Independent cosine calculation: PASSED
- Unfiltered retrieval: PASSED

### Limitations

The corpus contains only 18 synthetic policies.
Retrieval scores indicate semantic similarity,
not answer correctness or calibrated probability.

Retrieval quality will be measured independently
using the 16 golden questions in Task 3.
"""

    assert REPORT_PATH.is_file(), (
        "Task 1 report must exist before Task 2."
    )

    previous = REPORT_PATH.read_text(
        encoding="utf-8"
    )

    assert "## Task 1" in previous

    remaining = ""

    # Preserve Task 3 and subsequent sections
    # if this script is executed again.

    if "\n## Task 3" in previous:

        remaining = (
            "\n\n## Task 3"
            + previous.split(
                "\n## Task 3",
                1
            )[1]
        )

    # Replace existing Task 2 instead of
    # duplicating the section.

    if "\n## Task 2" in previous:

        previous = previous.split(
            "\n## Task 2",
            1
        )[0]

    elif "\n## Task 3" in previous:

        previous = previous.split(
            "\n## Task 3",
            1
        )[0]

    REPORT_PATH.write_text(
        previous.rstrip()
        + "\n\n"
        + section.rstrip()
        + remaining
        + "\n",
        encoding="utf-8"
    )

    print("\nGENERATED OUTPUT FILES")

    for filename in [
        "retrieval_corpus.csv",
        "retrieval_chunking.csv",
        "retrieval_filtered_query.csv",
        "retrieval_unfiltered_query.csv",
        "retrieval_index_stats.json",
        "partD_support_assistant.md"
    ]:

        print(REPORT_DIR / filename)

    print("Report generation: PASSED")


# ============================================================
# MAIN EXECUTION
# ============================================================

def main():

    np.random.seed(SEED)

    print("=" * 65)

    print("ZOMATO AI SUPPORT ASSISTANT")

    print("PART D TASK 2 — RETRIEVAL INDEX")

    print("=" * 65)

    documents = load_policy_documents()

    (
        corpus,
        max_text_length,
        max_indexed_length
    ) = inspect_corpus(documents)

    chunk_table = verify_chunking(
        documents
    )

    print("\nBUILDING PERSISTENT VECTOR INDEX")

    collection, embeddings = (
        build_vector_index(documents)
    )

    print(
        "Documents inserted:",
        collection.count()
    )

    embedding_stats = verify_embeddings(
        embeddings
    )

    collection_count = verify_collection(
        documents,
        embeddings
    )

    (
        filtered_question,
        filter_category,
        filtered_results
    ) = verify_filtered_query(
        documents,
        embeddings
    )

    (
        unfiltered_question,
        unfiltered_results
    ) = verify_unfiltered_query()

    save_results(
        corpus,
        max_text_length,
        max_indexed_length,
        chunk_table,
        embedding_stats,
        collection_count,
        filtered_question,
        filter_category,
        filtered_results,
        unfiltered_question,
        unfiltered_results
    )

    print("\n" + "=" * 65)

    print("FINAL RETRIEVAL INDEX SUMMARY")

    print("Documents:", collection_count)

    print(
        "Embedding dimensions:",
        EMBEDDING_DIMENSION
    )

    print("Distance metric: cosine")

    print(
        "Original policy chunks:",
        int(chunk_table["original_chunks"].sum())
    )

    print(
        "Indexed policy chunks:",
        int(chunk_table["indexed_chunks"].sum())
    )

    print("Metadata filtering: PASSED")

    print(
        "PART D TASK 2 COMPLETED SUCCESSFULLY"
    )

    print("=" * 65)


if __name__ == "__main__":

    main()

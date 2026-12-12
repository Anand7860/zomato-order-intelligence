from typing import Any, cast
from pathlib import Path
from importlib.metadata import version
import platform
import json
import sys
import time

import numpy as np
import pandas as pd
import torch

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM
)

from sentence_transformers import (
    SentenceTransformer,
    CrossEncoder
)

import chromadb

from rank_bm25 import BM25Okapi

from langchain_text_splitters import (
    RecursiveCharacterTextSplitter
)


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

LLM_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"

EMBEDDING_MODEL = (
    "sentence-transformers/all-MiniLM-L6-v2"
)

RERANKER_MODEL = (
    "cross-encoder/ms-marco-MiniLM-L6-v2"
)

DEVICE = "cpu"
SEED = 42


# ============================================================
# STEP 1: ENVIRONMENT VALIDATION
# ============================================================

def check_environment():

    print("\nSYSTEM ENVIRONMENT")

    print("Python:", sys.version)

    print("Platform:", platform.platform())

    print("Architecture:", platform.machine())

    print("PyTorch:", torch.__version__)

    print(
        "MPS available:",
        torch.backends.mps.is_available()
    )

    print("Selected device:", DEVICE)

    packages = [
        "numpy",
        "pandas",
        "scipy",
        "scikit-learn",
        "torch",
        "transformers",
        "sentence-transformers",
        "chromadb",
        "rank-bm25",
        "langchain-text-splitters"
    ]

    print("\nINSTALLED PACKAGE VERSIONS")

    for package in packages:

        print(
            f"{package}=={version(package)}"
        )

    print("\nEnvironment imports: PASSED")


# ============================================================
# STEP 2: VALIDATE PART D DATASETS
# ============================================================

def check_datasets():

    tickets_path = ROOT / "data/tickets.csv"

    help_path = ROOT / "data/help_center.json"

    golden_path = ROOT / "data/golden_set.json"

    for path in [
        tickets_path,
        help_path,
        golden_path
    ]:

        assert path.is_file(), f"Missing: {path}"

    tickets = pd.read_csv(tickets_path)

    assert len(tickets) == 600

    assert {
        "ticket_id",
        "text",
        "category"
    }.issubset(tickets.columns)

    assert not tickets[
        ["ticket_id", "text", "category"]
    ].isna().any().any()

    assert tickets["ticket_id"].is_unique

    expected_categories = {
        "delivery_delay",
        "refund",
        "wrong_item",
        "payment_failure",
        "food_quality",
        "account"
    }

    assert set(
        tickets["category"]
    ) == expected_categories

    with help_path.open(
        encoding="utf-8"
    ) as file:

        documents = json.load(file)

    with golden_path.open(
        encoding="utf-8"
    ) as file:

        golden = json.load(file)

    assert len(documents) == 18

    assert len(golden) == 16

    assert all(
        "doc_id" in doc and "text" in doc
        for doc in documents
    )

    print("\nPART D DATASET VALIDATION")

    print("Support tickets:", len(tickets))

    print(
        "Distinct ticket texts:",
        tickets["text"].nunique()
    )

    print("Policy documents:", len(documents))

    print("Golden questions:", len(golden))

    print("\nTICKET CATEGORY DISTRIBUTION")

    print(
        tickets["category"]
        .value_counts()
        .to_string()
    )

    print("\nFIRST FIVE TICKETS")

    print(
        tickets.head().to_string(index=False)
    )

    print("\nFIRST POLICY DOCUMENT")

    print(
        json.dumps(
            documents[0],
            indent=2,
            ensure_ascii=False
        )
    )

    print("\nFIRST GOLDEN QUESTION")

    print(
        json.dumps(
            golden[0],
            indent=2,
            ensure_ascii=False
        )
    )

    print("\nDataset assertions: PASSED")

    return documents


# ============================================================
# STEP 3: LOCAL LLM SMOKE TEST
# ============================================================

def check_llm():

    print("\nLOCAL LLM TEST")

    print("Model:", LLM_MODEL)

    print("Loading tokenizer and model...")

    start = time.perf_counter()

    tokenizer = AutoTokenizer.from_pretrained(
        LLM_MODEL
    )

    model = cast(
    Any,
    AutoModelForCausalLM.from_pretrained(
        LLM_MODEL
    )
)

    model.to(torch.device(DEVICE))

    model.eval()

    load_time = time.perf_counter() - start

    print(
        f"Model loading time: {load_time:.2f}s"
    )

    parameter_count = sum(
        p.numel()
        for p in model.parameters()
    )

    print(
        f"Model parameters: {parameter_count:,}"
    )

    messages = [
        {
            "role": "system",
            "content": (
                "You are a customer support assistant. "
                "Follow the user's instructions."
            )
        },
        {
            "role": "user",
            "content": (
                "Classify this ticket into exactly one "
                "category: refund or delivery_delay. "
                "Return only a JSON object with the key "
                "category. Ticket: My refund has not "
                "arrived in my bank account."
            )
        }
    ]

    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    assert isinstance(prompt, str)

    inputs = tokenizer(
        prompt,
        return_tensors="pt"
    ).to(DEVICE)

    start = time.perf_counter()

    with torch.inference_mode():

        output = model.generate(
            **inputs,
            max_new_tokens=40,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id
        )

    inference_time = (
        time.perf_counter() - start
    )

    input_length = inputs["input_ids"].shape[1]

    generated_tokens = output[
        0, input_length:
    ]

    response = tokenizer.decode(
        generated_tokens,
        skip_special_tokens=True
    ).strip()

    assert response

    print("\nTEST PROMPT RESPONSE")

    print(response)

    print(
        f"Inference time: {inference_time:.2f}s"
    )

    print(
        "Generated tokens:",
        generated_tokens.numel()
    )

    try:

        parsed = json.loads(response)

        valid = (
            isinstance(parsed, dict)
            and set(parsed.keys()) == {"category"}
            and parsed["category"] in {
                "refund",
                "delivery_delay"
            }
        )

        print("Valid JSON response:", valid)

        if valid:

            print(
                "Correct test classification:",
                parsed["category"] == "refund"
            )

    except (json.JSONDecodeError, TypeError):

        print("Valid JSON response: False")

    print("Local LLM generation: PASSED")


# ============================================================
# STEP 4: EMBEDDING MODEL TEST
# ============================================================

def check_embeddings(documents):

    print("\nEMBEDDING MODEL TEST")

    print("Model:", EMBEDDING_MODEL)

    model = SentenceTransformer(
        EMBEDDING_MODEL,
        device=DEVICE
    )

    texts = [
        f"{doc['doc_id']}: {doc['text']}"
        for doc in documents
    ]

    embeddings = model.encode(
        texts,
        normalize_embeddings=True,
        convert_to_numpy=True
    )

    embeddings = np.asarray(
        embeddings,
        dtype=np.float32
    )

    assert embeddings.shape == (18, 384)

    norms = np.linalg.norm(
        embeddings,
        axis=1
    )

    np.testing.assert_allclose(
        norms,
        1.0,
        atol=1e-6,
        rtol=0
    )

    print(
        "Embedding matrix shape:",
        embeddings.shape
    )

    print(
        f"Minimum vector norm: {norms.min():.8f}"
    )

    print(
        f"Maximum vector norm: {norms.max():.8f}"
    )

    print("Embedding dimensions: PASSED")

    print("Unit vector assertions: PASSED")


# ============================================================
# STEP 5: CROSS-ENCODER TEST
# ============================================================

def check_reranker():

    print("\nCROSS-ENCODER TEST")

    print("Model:", RERANKER_MODEL)

    model = CrossEncoder(
        RERANKER_MODEL,
        device=DEVICE
    )

    pairs = [
        (
            "When will I receive my refund?",
            "Refunds are processed within five days."
        ),
        (
            "When will I receive my refund?",
            "Pizza is available with extra cheese."
        )
    ]

    scores = np.asarray(
        model.predict(pairs),
        dtype=np.float64
    ).reshape(-1)

    assert scores.shape == (2,)

    assert np.isfinite(scores).all()

    print(
        f"Relevant document score: {scores[0]:.6f}"
    )

    print(
        f"Irrelevant document score: {scores[1]:.6f}"
    )

    print(
        "Relevant document ranked higher:",
        bool(scores[0] > scores[1])
    )

    print("Cross-encoder inference: PASSED")


# ============================================================
# STEP 6: CHROMADB TEST
# ============================================================

def check_chromadb():

    print("\nCHROMADB TEST")

    # Temporary in-memory collection.
    # Does not modify the final vector database.

    client = chromadb.EphemeralClient()

    collection = client.create_collection(
        name="environment_smoke_test",
        metadata={"hnsw:space": "cosine"}
    )

    collection.add(
        ids=["doc1", "doc2"],
        embeddings=[
            [1.0, 0.0],
            [0.0, 1.0]
        ],
        documents=[
            "Refund policy",
            "Food quality policy"
        ]
    )

    results = collection.query(
        query_embeddings=[[1.0, 0.0]],
        n_results=2
    )

    assert collection.count() == 2

    assert results["ids"][0][0] == "doc1"

    print("Collection count:", collection.count())

    print("Retrieved IDs:", results["ids"])

    print("Distances:", results["distances"])

    print("ChromaDB query: PASSED")


# ============================================================
# STEP 7: BM25 AND TEXT SPLITTER TEST
# ============================================================

def check_retrieval_tools():

    print("\nBM25 TEST")

    corpus = [
        ["refund", "payment", "bank"],
        ["food", "quality", "pizza"],
        ["delivery", "rider", "delay"]
    ]

    bm25 = BM25Okapi(corpus)

    scores = bm25.get_scores(["refund"])

    assert int(np.argmax(scores)) == 0

    print("BM25 scores:", scores)

    print("BM25 retrieval: PASSED")

    print("\nTEXT SPLITTER TEST")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=300,
        chunk_overlap=0
    )

    sample = (
        "Refunds are processed according "
        "to the applicable refund policy."
    )

    chunks = splitter.split_text(sample)

    assert len(chunks) == 1

    print("Generated chunks:", len(chunks))

    print("Text splitter: PASSED")


# ============================================================
# MAIN EXECUTION
# ============================================================

def main():

    np.random.seed(SEED)

    torch.manual_seed(SEED)

    torch.set_num_threads(4)

    print("=" * 65)

    print("ZOMATO AI SUPPORT ASSISTANT")

    print("PART D - ENVIRONMENT VERIFICATION")

    print("=" * 65)

    check_environment()

    documents = check_datasets()

    check_llm()

    check_embeddings(documents)

    check_reranker()

    check_chromadb()

    check_retrieval_tools()

    print("\n" + "=" * 65)

    print("ALL PART D ENVIRONMENT CHECKS PASSED")

    print("=" * 65)


if __name__ == "__main__":

    main()

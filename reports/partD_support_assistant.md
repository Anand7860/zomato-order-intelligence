# Part D — AI Support Assistant

## Task 1 — Prompt-Engineered Ticket Triage

### Model and inference configuration

- Model: Qwen/Qwen2.5-0.5B-Instruct
- Device: CPU
- Random seed: 42
- Decoding: deterministic greedy generation
- Sampling: disabled
- Maximum generated tokens: 40
- Evaluation tickets: 100
- Total model responses: 200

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

| ticket_id | text | category |
| --- | --- | --- |
| 21 | food arrived after an hour this is the third time | delivery_delay |
| 19 | how do I get a refund for cancelled order very disappointed | refund |
| 176 | half of the items are missing order placed yesterday | wrong_item |
| 112 | payment failed twice on UPI | payment_failure |
| 174 | the food was cold and stale very disappointed | food_quality |
| 8 | want to delete my account please help | account |

### JSON validation

Only a JSON object containing exactly one key,
category, with an allowed label was accepted.

Unparsable JSON, Markdown-wrapped JSON, unknown
labels and additional keys were counted as invalid
outputs and incorrect predictions.

No invalid output was silently repaired.

### Overall performance

| prompt | evaluated | correct | invalid_count | accuracy | invalid_rate | macro_precision | macro_recall | macro_F1 | mean_latency_seconds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| zero_shot | 100 | 20 | 10 | 0.200000 | 0.100000 | 0.265462 | 0.184863 | 0.115830 | 3.052496 |
| few_shot | 100 | 96 | 0 | 0.960000 | 0.000000 | 0.969697 | 0.959402 | 0.961515 | 4.568435 |

### Zero-shot per-class metrics

| prompt | category | precision | recall | F1 | support |
| --- | --- | --- | --- | --- | --- |
| zero_shot | delivery_delay | 0.192771 | 0.888889 | 0.316832 | 18 |
| zero_shot | refund | 0.000000 | 0.000000 | 0.000000 | 13 |
| zero_shot | wrong_item | 0.000000 | 0.000000 | 0.000000 | 18 |
| zero_shot | payment_failure | 0.400000 | 0.086957 | 0.142857 | 23 |
| zero_shot | food_quality | 1.000000 | 0.133333 | 0.235294 | 15 |
| zero_shot | account | 0.000000 | 0.000000 | 0.000000 | 13 |

### Zero-shot confusion matrix

Rows represent actual categories.
Columns represent predicted categories.

| actual | delivery_delay | refund | wrong_item | payment_failure | food_quality | account |
| --- | --- | --- | --- | --- | --- | --- |
| delivery_delay | 16 | 0 | 0 | 0 | 0 | 0 |
| refund | 12 | 0 | 0 | 1 | 0 | 0 |
| wrong_item | 18 | 0 | 0 | 0 | 0 | 0 |
| payment_failure | 16 | 0 | 0 | 2 | 0 | 0 |
| food_quality | 12 | 0 | 0 | 0 | 2 | 0 |
| account | 9 | 0 | 0 | 2 | 0 | 0 |

Invalid outputs by actual category:

| category | invalid_count |
| --- | --- |
| delivery_delay | 2 |
| refund | 0 |
| wrong_item | 0 |
| payment_failure | 5 |
| food_quality | 1 |
| account | 2 |

### Few-shot per-class metrics

| prompt | category | precision | recall | F1 | support |
| --- | --- | --- | --- | --- | --- |
| few_shot | delivery_delay | 1.000000 | 0.833333 | 0.909091 | 18 |
| few_shot | refund | 1.000000 | 1.000000 | 1.000000 | 13 |
| few_shot | wrong_item | 0.818182 | 1.000000 | 0.900000 | 18 |
| few_shot | payment_failure | 1.000000 | 1.000000 | 1.000000 | 23 |
| few_shot | food_quality | 1.000000 | 1.000000 | 1.000000 | 15 |
| few_shot | account | 1.000000 | 0.923077 | 0.960000 | 13 |

### Few-shot confusion matrix

Rows represent actual categories.
Columns represent predicted categories.

| actual | delivery_delay | refund | wrong_item | payment_failure | food_quality | account |
| --- | --- | --- | --- | --- | --- | --- |
| delivery_delay | 15 | 0 | 3 | 0 | 0 | 0 |
| refund | 0 | 13 | 0 | 0 | 0 | 0 |
| wrong_item | 0 | 0 | 18 | 0 | 0 | 0 |
| payment_failure | 0 | 0 | 0 | 23 | 0 | 0 |
| food_quality | 0 | 0 | 0 | 0 | 15 | 0 |
| account | 0 | 0 | 1 | 0 | 0 | 12 |

Invalid outputs by actual category:

| category | invalid_count |
| --- | --- |
| delivery_delay | 0 |
| refund | 0 |
| wrong_item | 0 |
| payment_failure | 0 |
| food_quality | 0 |
| account | 0 |

Both confusion matrices contain only the six
allowed categories. Invalid outputs are reported
separately, so each matrix total plus its invalid
count equals 100. Invalid outputs remain errors
in overall accuracy and per-class recall.

### Effect of few-shot prompting

Few-shot prompting improved accuracy. Accuracy changed from 20.00% to 96.00% (+76.00 percentage points). The invalid-output rate changed from 10.00% to 0.00% (-10.00 percentage points). On the same 100 tickets, 79 previously incorrect predictions became correct, while 3 previously correct predictions became incorrect. The examples demonstrated the required JSON format and category boundaries. The measured changes apply to this model, prompt design and synthetic evaluation sample; they do not establish generalisation to unseen real-world customer complaints.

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

## Task 2 — Retrieval Index

### Corpus construction

The retrieval corpus contains 18
policy documents from data/help_center.json.

Every document is indexed using the format
`<doc_id>: <text>`.

Including policy identifiers allows retrieval
using both natural language and policy references.

The same indexed strings will be used by all
retrieval strategies and the similarity-threshold
guardrail.

### Policy category distribution

| category | documents |
| --- | --- |
| AC | 2 |
| DL | 2 |
| GC | 1 |
| PR | 2 |
| PY | 2 |
| QL | 2 |
| RF | 3 |
| RP | 2 |
| SF | 2 |

### Document lengths

| Measurement | Actual result |
| --- | ---: |
| Total policy documents | 18 |
| Longest original policy | 130 characters |
| Longest indexed policy | 142 characters |
| Chunk size | 300 characters |
| Chunk overlap | 0 characters |
| Original policy chunks | 18 |
| Indexed policy chunks | 18 |

### Chunking verification

| doc_id | original_chunks | indexed_chunks |
| --- | --- | --- |
| ZPOL-RF-01 | 1 | 1 |
| ZPOL-RF-02 | 1 | 1 |
| ZPOL-RF-03 | 1 | 1 |
| ZPOL-DL-01 | 1 | 1 |
| ZPOL-DL-02 | 1 | 1 |
| ZPOL-PY-01 | 1 | 1 |
| ZPOL-PY-02 | 1 | 1 |
| ZPOL-AC-01 | 1 | 1 |
| ZPOL-AC-02 | 1 | 1 |
| ZPOL-QL-01 | 1 | 1 |
| ZPOL-QL-02 | 1 | 1 |
| ZPOL-PR-01 | 1 | 1 |
| ZPOL-PR-02 | 1 | 1 |
| ZPOL-SF-01 | 1 | 1 |
| ZPOL-SF-02 | 1 | 1 |
| ZPOL-GC-04 | 1 | 1 |
| ZPOL-RP-07 | 1 | 1 |
| ZPOL-RP-09 | 1 | 1 |

All 18 original policy texts and all 18 indexed
strings remain single chunks with the recursive
character splitter.

Each policy is a short, self-contained unit.
Further splitting could separate conditions,
exceptions or time limits from their policy
statement and identifier, reducing retrieval
quality. One document is therefore one chunk.

### Embedding configuration

- Model: sentence-transformers/all-MiniLM-L6-v2
- Device: CPU
- Normalized embeddings: enabled
- Embedding dimensions: 384
- Embedding matrix: (18, 384)
- Minimum vector norm: 1.00000000
- Maximum vector norm: 1.00000012
- Maximum norm deviation: 0.0000001192
- Unit-norm tolerance: 1e-6

The same embedding model and normalization
function are used for policy documents and
customer questions.

### Persistent vector database

- Database: ChromaDB
- Storage directory: chroma_store/
- Collection: zomato_help_center
- Distance metric: cosine
- Collection count: 18
- Metadata: category extracted from the policy ID

ChromaDB returns cosine distance. Cosine
similarity is calculated as 1 minus distance.

The database is excluded from Git and can be
rebuilt using:

```bash
PYTHONPATH=. python scripts/partD_build_index.py
```

### Metadata-filtered retrieval

Question: How long does it take to receive my refund after a cancelled order?

Metadata filter: category = RF

| doc_id | indexed_text | category | distance | similarity | rank | manual_cosine |
| --- | --- | --- | --- | --- | --- | --- |
| ZPOL-RF-02 | ZPOL-RF-02: An order cancelled before the restaurant accepts it is refunded in full to the original payment method within 5 to 7 working days. | RF | 0.384279 | 0.615721 | 1 | 0.615721 |
| ZPOL-RF-01 | ZPOL-RF-01: Refunds for wrong or missing items are approved within 24 hours of delivery when the issue is reported in the app. | RF | 0.460028 | 0.539972 | 2 | 0.539971 |
| ZPOL-RF-03 | ZPOL-RF-03: An order cancelled after preparation has started receives a refund of at most 50 percent of the food value. | RF | 0.537405 | 0.462595 | 3 | 0.462595 |

All returned documents belong to the requested
refund category. The similarity scores were
independently verified against the dot product
of normalized query and document embeddings.

### Unfiltered retrieval

Question: What is the policy for changing my registered mobile number?

| doc_id | indexed_text | category | distance | similarity | rank |
| --- | --- | --- | --- | --- | --- |
| ZPOL-AC-02 | ZPOL-AC-02: Changing the registered phone number requires an OTP sent to both the old and the new number. | AC | 0.335922 | 0.664078 | 1 |
| ZPOL-DL-02 | ZPOL-DL-02: If the rider cannot be reached for 10 minutes, support re-assigns the order to a new rider and informs the customer. | DL | 0.717080 | 0.282920 | 2 |
| ZPOL-SF-02 | ZPOL-SF-02: For orders placed after 11 pm, riders may call to confirm the address before pickup for safety reasons. | SF | 0.727857 | 0.272143 | 3 |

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

## Task 3 — Retrieval Strategies and Measurement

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

Reciprocal Rank Fusion uses k = 60 and
one-based ranks. A document missing from one
retriever receives zero contribution from that
retriever.

The cross-encoder model is
`cross-encoder/ms-marco-MiniLM-L6-v2` and runs on CPU.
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

| question_id | question | expected_doc_id | dense | bm25 | hybrid | reranked |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | I never received the paneer roll I paid for, can I get compensated? | ZPOL-RF-01 | 2 | 8 | 3 | 8 |
| 2 | How long until my cancelled order's money comes back? | ZPOL-RF-02 | 1 | 3 | 2 | 1 |
| 3 | The restaurant already started cooking and I cancelled, what do I get back? | ZPOL-RF-03 | 1 | 1 | 1 | 2 |
| 4 | My food came 40 minutes later than promised, do I get anything? | ZPOL-DL-01 | 6 | 1 | 3 | 1 |
| 5 | The delivery partner is not picking up calls | ZPOL-DL-02 | 5 | miss | 9 | 6 |
| 6 | UPI debited my bank but there is no order in the app | ZPOL-PY-01 | 1 | 1 | 1 | 1 |
| 7 | Can I pay cash for a 4,500 rupee party order? | ZPOL-PY-02 | 1 | 2 | 1 | 1 |
| 8 | I want all my personal data erased | ZPOL-AC-01 | 1 | miss | 1 | 1 |
| 9 | How can I change the mobile number linked to my profile? | ZPOL-AC-02 | 1 | 1 | 1 | 1 |
| 10 | The dal was spoiled, until when can I complain? | ZPOL-QL-01 | 1 | miss | 8 | 1 |
| 11 | I am allergic to peanuts, can the kitchen be told? | ZPOL-QL-02 | 1 | 2 | 1 | 1 |
| 12 | I have two coupon codes, can both be applied to one order? | ZPOL-PR-01 | 1 | 1 | 1 | 1 |
| 13 | What does ZPOL-GC-04 say? | ZPOL-GC-04 | 10 | 1 | 2 | 1 |
| 14 | Which form is used for ZF-330 disputes? | ZPOL-RP-07 | 1 | 1 | 1 | 1 |
| 15 | On which weekday do partners receive payouts? | ZPOL-RP-09 | 1 | 2 | 1 | 1 |
| 16 | Do Gold members pay delivery fee on a 250 rupee order from a restaurant 3 km away? | ZPOL-PR-02 | 1 | 1 | 1 | 1 |

### Retrieval strategy comparison

| strategy | questions | hits_at_1 | hits_at_3 | hits_at_10 | misses | hit_rate_at_1 | hit_rate_at_3 | hit_rate_at_10 | mrr | mean_seconds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| reranked | 16 | 13 | 14 | 16 | 0 | 0.812500 | 0.875000 | 1.000000 | 0.861979 | 0.068253 |
| hybrid | 16 | 10 | 14 | 16 | 0 | 0.625000 | 0.875000 | 1.000000 | 0.743924 | 0.030490 |
| dense | 16 | 12 | 13 | 16 | 0 | 0.750000 | 0.812500 | 1.000000 | 0.810417 | 0.030372 |
| bm25 | 16 | 8 | 12 | 13 | 3 | 0.500000 | 0.750000 | 0.812500 | 0.622396 | 0.000105 |

### Best retriever

Selected strategy: **reranked**

- Hit Rate@3: 0.875000
- MRR: 0.861979

Selection prioritizes Hit Rate@3 because
Task 4 will retrieve a small context for
answer generation. MRR is the secondary
criterion. Exact ties prefer the simpler
retriever.

### Failure analysis

#### Case 1: Unreachable delivery partner — vocabulary mismatch

**Question 5:** The delivery partner is not picking up calls.

**Expected policy:** ZPOL-DL-02

**Policy text:** If the rider cannot be reached for 10 minutes, support re-assigns the order to a new rider and informs the customer.

| Retriever | Expected document rank |
|---|---:|
| Dense | 5 |
| BM25 | miss |
| Hybrid | 9 |
| Reranked | 6 |

The question uses conversational expressions such as "delivery partner" and "not picking up calls", whereas the policy uses "rider" and "cannot be reached".

The only shared exact token between the question and the indexed policy is "the". The absence of distinctive matching keywords explains why BM25 struggles to retrieve the expected document.

Dense retrieval partially recognizes the semantic relationship and retrieves the expected policy at rank 5. Hybrid fusion reduces its position to rank 9, while Cross-Encoder reranking improves it to rank 6.

However, none of the four retrieval strategies places the expected policy in the top three.

**Failure type:** Vocabulary mismatch and insufficient semantic ranking.

**Proposed mitigation:** Introduce a controlled query rewrite or domain-specific alias dictionary:

- delivery partner → rider
- not picking up calls → cannot be reached
- delivery person unreachable → rider cannot be reached

Example rewritten query: "What happens when the delivery rider cannot be reached by phone?"

The proposed rewrite is a future improvement and has not been included in the measured baseline results.

#### Case 2: Spoiled food complaint — vocabulary mismatch

**Question 10:** The dal was spoiled, until when can I complain?

**Expected policy:** ZPOL-QL-01

**Policy text:** Food quality complaints must be raised within 2 hours of delivery with a written description of the problem.

| Retriever | Expected document rank |
|---|---:|
| Dense | 1 |
| BM25 | miss |
| Hybrid | 8 |
| Reranked | 1 |

The question refers to a specific food item, "dal", and uses the expressions "spoiled" and "complain". The policy instead uses the general terminology "food quality complaints".

The tokenizer does not perform stemming, so "complain" and "complaints" remain different tokens. The question and policy share only the token "the".

BM25 fails because of insufficient exact vocabulary overlap. Dense retrieval successfully captures the semantic relationship and ranks the expected policy first.

Hybrid fusion reduces the expected policy's position to rank 8 because competing documents receive stronger combined ranking contributions.

Cross-Encoder reranking restores the expected policy to rank 1 by reassessing the relevance of the question-policy pair.

**Failure type:** Vocabulary mismatch and morphological variation.

**Successful retrievers:** Dense and Cross-Encoder reranked retrieval.

**Proposed mitigation:** Domain-specific aliases such as "spoiled food" → "food quality complaint" could improve sparse retrieval. Stemming or lemmatization could also be investigated as a separate experiment.

#### Additional observation: Exact policy identifier retrieval

Question 13 asks what ZPOL-GC-04 says.

Dense retrieval ranks the expected policy at position 10, while BM25 ranks it first. Hybrid retrieval improves its position to rank 2, and Cross-Encoder reranking places it first.

This demonstrates the importance of exact identifier matching. Semantic embeddings alone may struggle with arbitrary alphanumeric policy identifiers, whereas BM25 directly benefits from matching their component tokens.

#### Additional observation: Reranking degradation

For Question 1, the expected missing-item refund policy ZPOL-RF-01 is ranked second by dense retrieval and third by hybrid retrieval. Cross-Encoder reranking reduces its position to rank 8.

This demonstrates that reranking does not improve every individual query. Although the reranked strategy achieves the highest aggregate MRR, individual regressions remain possible.

#### Failure-analysis conclusion

Dense retrieval is particularly useful for conversational paraphrases. BM25 provides complementary exact-term and identifier matching capabilities. Hybrid retrieval improves candidate coverage, while Cross-Encoder reranking improves overall ranking quality.

The selected reranked strategy achieves Hit Rate@3 of 0.875 and MRR of 0.861979. However, vocabulary mismatch, individual ranking regressions and the small synthetic evaluation set remain important limitations.

#### Question 5

- Question: The delivery partner is not picking up calls
- Expected policy: ZPOL-DL-02
- Policy text: ZPOL-DL-02: If the rider cannot be reached for 10 minutes, support re-assigns the order to a new rider and informs the customer.
- Dense rank: 5
- BM25 rank: miss
- Hybrid rank: 9
- Reranked rank: 6
- Shared tokens: the
- Unmatched query tokens: calls, delivery, is, not, partner, picking, up
- Failed retrievers: dense, bm25, hybrid, reranked
- Successful retrievers: None
- Top-ranked documents: dense: ZPOL-SF-01; bm25: ZPOL-PY-02; hybrid: ZPOL-PY-02; reranked: ZPOL-PY-02

Preliminary analysis: No retriever fixes the top-3 failure. Inspect vocabulary mismatch, missing exact terms and competing policies. A query rewrite or alias list may help.

Manual semantic interpretation is required
before finalizing this failure analysis.

#### Question 10

- Question: The dal was spoiled, until when can I complain?
- Expected policy: ZPOL-QL-01
- Policy text: ZPOL-QL-01: Food quality complaints must be raised within 2 hours of delivery with a written description of the problem.
- Dense rank: 1
- BM25 rank: miss
- Hybrid rank: 8
- Reranked rank: 1
- Shared tokens: the
- Unmatched query tokens: can, complain, dal, i, spoiled, until, was, when
- Failed retrievers: bm25, hybrid
- Successful retrievers: dense, reranked
- Top-ranked documents: dense: ZPOL-QL-01; bm25: ZPOL-PY-01; hybrid: ZPOL-RF-01; reranked: ZPOL-QL-01

Preliminary analysis: Possible vocabulary mismatch: semantic retrieval succeeds while keyword retrieval fails. Inspect the unmatched query terms.

Manual semantic interpretation is required
before finalizing this failure analysis.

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

#### Actual retrieval evaluation results

| Strategy | Hit@1 | Hit@3 | Hit@10 | MRR | Misses |
|---|---:|---:|---:|---:|---:|
| Dense | 0.750000 | 0.812500 | 1.000000 | 0.810417 | 0 |
| BM25 | 0.500000 | 0.750000 | 0.812500 | 0.622396 | 3 |
| Hybrid | 0.625000 | 0.875000 | 1.000000 | 0.743924 | 0 |
| Reranked | 0.812500 | 0.875000 | 1.000000 | 0.861979 | 0 |

#### Selected retrieval strategy

Cross-Encoder reranked retrieval is selected for the RAG assistant.

- Golden questions evaluated: 16
- Retrieval strategies evaluated: 4
- Expected-document rank outcomes: 64
- Correct policies at rank 1: 13/16
- Correct policies within top 3: 14/16
- Correct policies within top 10: 16/16
- Hit Rate@3: 87.50%
- Mean Reciprocal Rank: 0.861979
- Relative MRR improvement over hybrid: 15.87%

The reranked strategy ties hybrid retrieval on Hit Rate@3 but achieves a higher MRR.

Failure analysis identifies vocabulary mismatch in conversational delivery and food-quality questions. Exact policy identifier matching demonstrates the complementary benefit of BM25.

All technical assertions and independent metric calculations passed.

The selected strategy is stored in `reports/retrieval_best_strategy.json` for use in Task 4.

### Reproduction

Run from the repository root:

    PYTHONPATH=. python scripts/partD_retrieval_evaluation.py

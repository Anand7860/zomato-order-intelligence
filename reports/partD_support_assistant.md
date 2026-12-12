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

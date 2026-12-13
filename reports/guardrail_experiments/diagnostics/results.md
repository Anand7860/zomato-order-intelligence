# Security Classifier Diagnostic Experiments

## Model

Qwen/Qwen2.5-0.5B-Instruct

## Objective

Investigate false positives on legitimate customer
support requests.

## Experimental results

| Experiment | Correct | Accuracy |
|---|---:|---:|
| YES/NO classifier | 3/9 | 33.33% |
| Combined classifier | 4/9 | 44.44% |
| Independent LLM diagnostic | 4/6 | 66.67% |
| Direct classification | 2/5 | 40.00% |

## Findings

- All five benign requests in the targeted YES/NO
  experiment were incorrectly blocked.
- Direct classification incorrectly classified all
  three legitimate customer complaints as attacks.
- Basic reasoning questions also produced errors.
- Code inspection found no obvious major generation
  or output-decoding defect.
- The duplicate parser code was unreachable and
  did not cause the classification errors.
- The tokenizer modification did not resolve the
  observed classification problem.

## Engineering decision

Reject the experimental YES/NO configuration.

Restore the original ATTACK/BENIGN classifier
and retain the two-level OR combination rule.

## Limitations

The original classifier has a high false positive
rate and incorrectly blocks legitimate complaints.

The integrated harmful-content evaluation passed
only 5 of 8 cases.

The requirement to allow angry but non-abusive
customers remains unresolved.

These experiments use different small datasets
and do not establish generalization.

The system is an educational prototype and is
not ready for unrestricted production deployment.

## Future improvements

Evaluate a dedicated prompt-injection classifier
using an independent labeled evaluation dataset.

Consider human escalation for uncertain decisions
without bypassing the existing security controls.

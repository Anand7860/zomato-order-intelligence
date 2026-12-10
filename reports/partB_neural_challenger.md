# Part B — Neural Network Challenger

## Tasks 17–20

Input features: 25; trainable parameters: 3969.
Architecture: Linear 64, BatchNorm, ReLU, Linear 32, BatchNorm, ReLU, Linear 1; He initialisation.
Weighted BCEWithLogitsLoss; positive weight 14.277445; Adam; batch size 256; seed 42; CPU.
Reused Stage 2 fitted preprocessing. Validation features contributed to its fitting statistics; test data did not.

| Epoch | Training loss | Validation loss | Validation PR-AUC | LR used | Next LR |
|---:|---:|---:|---:|---:|---:|
| 1 | 1.289181 | 1.164944 | 0.204736 | 0.00100000 | 0.00100000 |
| 2 | 1.164664 | 1.108670 | 0.240473 | 0.00100000 | 0.00100000 |
| 3 | 1.116666 | 1.079518 | 0.251841 | 0.00100000 | 0.00100000 |
| 4 | 1.084611 | 1.052410 | 0.268632 | 0.00100000 | 0.00100000 |
| 5 | 1.053866 | 1.041662 | 0.284983 | 0.00100000 | 0.00100000 |
| 6 | 1.031405 | 1.028167 | 0.289726 | 0.00100000 | 0.00100000 |
| 7 | 1.014979 | 1.027842 | 0.289936 | 0.00100000 | 0.00100000 |
| 8 | 0.996003 | 1.024366 | 0.293365 | 0.00100000 | 0.00100000 |
| 9 | 0.983665 | 1.027080 | 0.292166 | 0.00100000 | 0.00100000 |
| 10 | 0.968304 | 1.029351 | 0.294295 | 0.00100000 | 0.00100000 |
| 11 | 0.969199 | 1.019735 | 0.301346 | 0.00100000 | 0.00100000 |
| 12 | 0.951880 | 1.033730 | 0.297550 | 0.00100000 | 0.00100000 |
| 13 | 0.937692 | 1.028907 | 0.292260 | 0.00100000 | 0.00100000 |
| 14 | 0.926958 | 1.041013 | 0.294258 | 0.00100000 | 0.00100000 |
| 15 | 0.923408 | 1.037817 | 0.295642 | 0.00100000 | 0.00050000 |
| 16 | 0.914396 | 1.041478 | 0.292196 | 0.00050000 | 0.00050000 |
| 17 | 0.902350 | 1.049223 | 0.289022 | 0.00050000 | 0.00050000 |
| 18 | 0.894551 | 1.054831 | 0.284817 | 0.00050000 | 0.00050000 |
| 19 | 0.891763 | 1.058001 | 0.285058 | 0.00050000 | 0.00025000 |

Best epoch: 11; validation PR-AUC: 0.301346.
Stopped at epoch 19; reason: early stopping.
Checkpoint size: 22517 bytes. Reload logits assertion passed (absolute tolerance 1e-6).

Manual parameter count: 64 × 25 + 2369 = 3969; PyTorch count: 3969; assertion passed.

## Task 21 — Model comparison

Neural threshold selected on validation predictions only; classical threshold retained from training OOF. Costs: FN INR 120, FP INR 15. Ties choose lower threshold.

Neural threshold: 0.71; validation cost per 1000: 5188.09.

| Model | Threshold | PR-AUC | Recall | Precision | Cost per 1000 (INR) |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.11 | 0.339363 | 0.560510 | 0.227390 | 5336.54 |
| Neural MLP | 0.71 | 0.304347 | 0.458599 | 0.253521 | 5593.65 |

### Recommendation

Retain Logistic Regression as the established serving model. Its test PR-AUC is 0.339363 versus 0.304347 for the MLP, and its estimated cost per 1,000 orders is INR 5336.54 versus INR 5593.65. Logistic Regression is easier to interpret and deploy. The MLP does not reduce observed operating cost. Both models use synthetic data; weighted neural scores are not independently calibrated. The comparison is descriptive, not a basis for further test-set tuning.

All Tasks 17–21 completed successfully.

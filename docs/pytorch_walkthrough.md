# Phase 2: understanding the verified CPU training run

This guide describes the implementation actually run on 2026-12-01, not a proposed
architecture. The original UCI test partition was not evaluated in this phase.

## From a customer record to a tensor

The loader removes ID and keeps 23 original inputs. Four row-local derived
features are added: bill/limit ratio, payment/bill ratio, number of delayed months,
and change in billed amount. Those operations do not learn from other customers
or use the target. Invalid ratio denominators produce missing values.

The fixed, stratified seed-42 split yields 21,000 training and 4,500 validation
rows, reserving 4,500 rows without scoring them. Only training rows fit the
preprocessor. It median-imputes and standardizes 24 numeric columns, and
mode-imputes/one-hot-encodes SEX, EDUCATION and MARRIAGE into 13 indicators.
The same fitted transformation yields 37 input values per row. Arrays are
converted to float32 tensors for PyTorch; targets are float32 zeros and ones.
Feature engineering has not yet been proven useful by an ablation experiment.

## Architecture and settings

```text
[batch, 37]
  Linear(37, 64) -> ReLU -> Dropout(p=0.2)
  Linear(64, 32) -> ReLU
  Linear(32, 1)
[batch, 1] -> squeeze(1) -> [batch] logits
```

There are 4,545 trainable parameters: 2,432 + 2,080 + 33, including biases.
ReLU introduces nonlinearity. Dropout randomly masks 20% of first-layer hidden
activations during training to discourage dependence on particular activations.
`model.eval()` disables dropout for validation and prediction.

The single output is a **logit**, an unrestricted real number. A logit of 0 maps
to probability 0.5; positive logits map above 0.5. Training passes logits directly
to `BCEWithLogitsLoss`, which combines sigmoid and binary cross-entropy stably.
Applying sigmoid in the network as well would be the wrong input for that loss.
Inference applies sigmoid once to obtain default scores between 0 and 1.

Settings preserved from the initial implementation:

| Setting | Value |
| --- | --- |
| Device / compute threads | CPU / 2 |
| Initialization and loader seed | 42 |
| Batch size / shuffle | 256 / yes |
| Batches per epoch | 83; last batch has 8 rows |
| Optimizer | Adam |
| Learning rate | 0.001 |
| Weight decay | 0.0001 |
| Loss | Unweighted BCEWithLogitsLoss |
| Maximum epochs | 30 |
| Early stopping | Validation BCE; patience 5; min_delta 0.00001 |

CPU is sufficient for this small model and dataset. No GPU training occurred.
There is no class weighting or oversampling in this run. With about 22% defaults,
we first measure an ordinary loss and compare AP against the prior baseline.
Class weighting could change the error trade-off and probability interpretation;
it is a potential future experiment, not an improvement established here.

## One batch, step by step

1. `optimizer.zero_grad()` clears gradients from the previous batch. PyTorch
   accumulates gradients by default; this loop intends one update per batch.
2. The **forward pass**, `model(xb)`, applies the current weights, nonlinearities
   and dropout to the batch. With 256 customers, it produces 256 logits after
   `squeeze(1)`; targets also have shape `[256]`.
3. The loss compares those logits with the actual default labels. BCE strongly
   penalizes confident wrong predictions; the default reduction averages the batch.
4. `loss.backward()` follows the recorded computation graph and computes loss
   gradients for weights and biases. It does not change the weights itself.
5. `optimizer.step()` uses those gradients and Adam's running estimates of first
   and second gradient moments to update parameters, including the configured
   weight penalty. Later batches see the updated weights.

An epoch visits all 21,000 training rows. The logged training loss weights each
batch mean by batch size, so the final 8-row batch is not given the same weight
as a 256-row batch. Training loss uses dropout and weights that change throughout
the epoch. Validation uses fixed end-of-epoch weights, dropout off, and
`torch.no_grad()`, so it computes no gradients and makes no optimizer updates.
These two losses are useful together but are not measured under identical conditions.

## Actual training behavior

The CPU loop completed 27 epochs in 3.361 seconds; epoch 22 was selected with
validation BCE 0.432724. Epochs 23–27 did not improve enough to replace it, so
patience 5 stopped training and restored epoch 22. MLP execution including setup,
checkpointing and reload verification took 5.911 seconds. The full four-model
pipeline took 11.404 seconds after top-level imports. These are observed local
timings, not controlled performance benchmarks.

| Epoch | Training BCE | Validation BCE |
| --- | ---: | ---: |
| 1 | 0.538452 | 0.465394 |
| 22 (saved) | 0.427109 | 0.432724 |
| 27 (last) | 0.422750 | 0.434712 |

Both losses initially decrease, showing learning. Late in training, training loss
continues down while validation mostly plateaus and worsens slightly: evidence
consistent with mild overfitting, not a catastrophic divergence. Early stopping
limits this effect. The lower validation loss in epoch 1 is compatible with
dropout being off and evaluation using better end-of-epoch weights; it does not
by itself demonstrate leakage. The curves alone cannot prove the chosen capacity
or training budget is optimal or rule out underfitting relative to another model.

Generate the standalone PNG/SVG again without reading any customer data:

```bash
python plot_training.py --run results/phase2-cpu
```

## Validation comparison and its limits

All four models were run on the same split and training-fitted preprocessor:

| Model | Average precision (higher better) | Brier score (lower better) |
| --- | ---: | ---: |
| Constant training-prior baseline | 0.221111 | 0.172221 |
| Logistic regression | 0.510437 | 0.141751 |
| Random forest | **0.546373** | 0.136859 |
| PyTorch MLP | 0.544942 | **0.136327** |

The forest leads AP by 0.001430; the MLP leads Brier by 0.000531. AP measures
ranking over precision/recall thresholds; Brier measures mean squared probability
error, which reflects more than calibration alone. These metrics can disagree.
The MLP's checkpoint was selected by validation BCE, while model selection across
candidates uses validation AP. Epoch 22 is therefore the best BCE checkpoint under
our stopping rule; it is not guaranteed to maximize AP across all epochs.

This single split/seed establishes that the MLP trained and is competitive with
the existing forest in this experiment. It does not establish statistical
superiority, robustness to other populations or future data, or probability
calibration. Repeated validation decisions can be optimistic, and Phase 1 found
9 distinct feature patterns shared across training/validation. Duplicate-aware
sensitivity checks remain for Phase 3. Historical Taiwan data and demographic
inputs also require careful discussion; no real lending claim follows here.

## Checkpoint verification and tests

The selected weights are deep-copied when validation improves. Keeping a direct
reference would allow later updates to overwrite the supposed best checkpoint.
After training, those weights are restored, moved to CPU for saving, and saved
alongside input dimension, best epoch/loss and settings. The shared `build_mlp`
function avoids inconsistent architecture definitions in training and loading.

The checkpoint is an inference checkpoint. It omits Adam's state and data-loader
RNG state, so it is not sufficient for exact training resumption. Inference also
requires the matching persisted preprocessor and the original feature order.

Both the in-run reload and a separate verification process reproduced all 4,500
validation probabilities with maximum absolute difference **0.0** (allowed
rtol=1e-6, atol=1e-7). Recomputed BCE, AP and Brier also matched. The separate
process loads the saved preprocessor without fitting it and never scores test rows:

```bash
python verify_neural.py --data 'data/default of credit card clients.xls' --run results/phase2-cpu
python -m unittest discover -s tests -v
```

All 8 tests passed, including real weight updates and deterministic eval-mode
predictions, history recording, best-weight restoration under controlled
validation degradation, and failure on non-finite losses. Synthetic tests verify
software behavior; their values are not UCI predictive results.

## Three challenging interview questions

**1. Why did you stop at epoch 27 but report epoch 22, and why might a different
epoch have better average precision?**

We chose checkpoints by validation BCE with min_delta 1e-5. Epoch 22 was the
last qualifying best; five later epochs failed to improve it, so training stopped
and restored that snapshot. BCE measures probability loss, whereas AP measures
ranking, so their best epochs need not coincide. The stopping criterion was kept
fixed before this run instead of tuning it to beat the forest.

**2. How can the MLP have a better Brier score but worse AP than random forest?
Can you now claim its probabilities are calibrated?**

The MLP's Brier is 0.136327 versus 0.136859, while its AP is 0.544942 versus
0.546373. Probability accuracy and ranking are different properties, so this is
possible. Brier alone cannot establish calibration; we still need a reliability
diagram and calibration analysis. This small single-split difference also lacks
an uncertainty assessment.

**3. If preprocessing is correctly fitted on training only, why isn't validation
unbiased, and what exactly did checkpoint reload prove?**

Validation selects the epoch, model and threshold, so repeated decisions adapt to
it. Nine feature patterns also overlap training and validation. Reload proves
that saved weights plus the matching preprocessing reproduce the implemented
predictions; it does not establish generalization, absence of leakage, fairness,
or fitness for lending. Duplicate-aware validation and external evidence remain
separate work, and the previously inspected test partition is exploratory.

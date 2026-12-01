# CreditRisk ML: verified résumé and interview materials

These materials describe the completed local educational work, not a deployed
lending system. All reported performance is exploratory; no independent final
benchmark is available. Suggested extensions are separated at the end.

## Three truthful résumé bullets

- Built a reproducible CPU classification pipeline on 30,000 historical UCI
  credit-card records, comparing a prior baseline, logistic regression, random
  forest and a 4,545-parameter PyTorch MLP with training-fitted preprocessing.
- Investigated nine train/validation-overlapping feature patterns and performed
  grouped evaluation, feature ablation, reliability, calibration and threshold
  analyses, documenting mixed feature effects and exploratory evaluation limits.
- Packaged schema-validated CSV inference for random forest and PyTorch, binding
  saved models to preprocessing with artifact checksums and verifying checkpoint
  and inference consistency through automated tests.

If asked for a metric, say: "Exploratory ordinary-validation AP was approximately
0.546 for forest and 0.545 for MLP. These are reused validation results, not an
independent final estimate, and do not establish statistical superiority."
Do not write "production-grade credit scoring", "GPU trained", "fair lending",
"calibrated risk" or "achieved 0.55 on an unseen final test set".

## 30-second explanation

I built CreditRisk ML to predict next-month default on the historical UCI
credit-card dataset and understand the full ML workflow. I compared simple
baselines, random forest and a small PyTorch network, fitting preprocessing only
on training data. I also checked duplicate patterns, engineered-feature ablation,
calibration and threshold trade-offs. The models performed similarly on reused,
exploratory validation data. I packaged verified CPU inference and documented
the limits instead of claiming real lending suitability.

## Approximately two-minute explanation

CreditRisk ML is an educational classification project using 30,000 historical
Taiwan credit-card records to predict next-month default. About 22% of records
are defaults, so I compare against a constant-prior baseline and use average
precision rather than relying on accuracy alone.

I kept a reproducible seed-42 split and fitted imputation, scaling and one-hot
encoding only on training rows. With four engineered features, preprocessing
produces 37 inputs. I compared logistic regression, a 150-tree random forest and
a 37-to-64-to-32-to-1 PyTorch network. The network trained on CPU with Adam and
binary cross-entropy from logits, using validation loss for early stopping.
It stopped after 27 epochs and restored epoch 22. Reloading its checkpoint
reproduced validation predictions.

The forest and MLP had similar exploratory validation average precision, around
0.55. I did not treat that small difference as statistical superiority. I found
nine feature patterns shared between training and validation, including four
with conflicting labels. A grouped split kept identical inputs together, but I
documented that its score changes also reflect different validation rows.

Feature engineering had mixed effects, and separated sigmoid calibration slightly
worsened Brier score. Threshold analysis showed the review-volume trade-off:
on grouped validation, lowering the forest threshold from 0.50 to 0.20 increased
flagged accounts from 556 to 1,706 while catching more defaults. Error analysis
also showed poor recall among accounts without a recent delay.

Finally, I packaged CSV inference with strict schema checks and matching saved
preprocessing/model artifacts. The original test partition had already been
inspected, so I do not claim an independent final result. Historical population,
demographic inputs and absent temporal or external validation limit conclusions.

## Ten challenging questions and model answers

### 1. Walk through one PyTorch batch, including tensor shapes.

A full batch has shape [256,37]. Linear/ReLU/dropout/Linear/ReLU/Linear produces
[256,1], and squeeze(1) gives [256] logits matching float32 [256] targets.
zero_grad clears previous gradients; BCEWithLogitsLoss computes average binary
loss; backward computes parameter gradients through the graph; Adam.step updates
weights using those gradients and its accumulated moment estimates. The last
training batch has eight records. Epoch loss is weighted by batch size.

### 2. Why one logit and BCEWithLogitsLoss instead of sigmoid plus MSE?

Binary classification needs one output logit; sigmoid maps it to a class-1 score.
BCEWithLogitsLoss combines sigmoid and binary cross-entropy in a stable operation,
so I do not apply sigmoid before the training loss. MSE can train a binary model,
but it gives different optimization behavior; that alternative was not tested.
Sigmoid is applied once during inference. Scores are not established calibrated.

### 3. How did you verify early stopping actually saved the best weights?

Validation BCE, patience 5 and min_delta 1e-5 select snapshots. The real run stopped
at epoch 27 and restored epoch 22, not the final weights. A focused test forced
validation degradation while allowing actual training updates and verified the
saved tensors matched the earlier snapshot. Separate checkpoint and CSV inference
checks compare validation scores with tolerances. Deep-copying the snapshot is
essential because a reference could change with later optimizer updates.

### 4. What is the difference between eval() and no_grad(), and can you resume
training exactly from this checkpoint?

eval() disables dropout; no_grad() disables gradient recording. Both are used for
validation/inference and neither substitutes for the other. Our checkpoint stores
inference weights/settings and best-epoch metadata. Exact resumption would also
need optimizer and Python/NumPy/PyTorch/data-loader RNG states, which we do not
save. Fixed seeds do not guarantee identical results across environments.

### 5. Why is preprocessing fitted only on training, and does that eliminate leakage?

Imputation statistics, scaling and category vocabulary must not adapt to held-out
records. The preprocessor fits on training and transforms validation; inference
only loads/transforms it. Row-local features may be computed before splitting
because they use no other observations or labels. This prevents one leakage path,
but not duplicate-pattern overlap, bad feature timing or repeated validation use.
Grouped splitting removes exact feature overlap, not every dependence or bias.

### 6. Why not rely on accuracy or immediately use class weighting/SMOTE?

With about 22% defaults, predicting no defaults achieves about 78% accuracy but
zero default recall. AP compares ranking against a roughly 22% prior baseline.
Unweighted BCE and ordinary classical models give a transparent initial comparison.
Weighting/oversampling can alter error trade-offs and score interpretation; they
were not implemented or claimed to improve this project. Threshold analysis lets
us inspect trade-offs without inventing intervention costs.

### 7. Why retain forest with engineered features when ablation was mixed and the
MLP was close? Is it your best model?

It is a documented demonstration configuration preserving the established
workflow, not a globally optimal model. Forest AP improved with engineering on
both observed splits, while Brier effects and other models were mixed. Forest
ordinary AP was 0.546373 versus MLP 0.544942; one split/seed cannot establish
superiority. I retain the MLP training/inference path because it demonstrates the
learning objective, and preserve all original-feature results rather than hiding them.

### 8. Why did calibration leave AP unchanged but worsen Brier? Did you leak labels?

The calibrator fitted only 4,201 separate training-side observations, after fitting
preprocessing/forest on 16,798 others, with group-disjoint outer validation of
4,501 rows. Its positive-slope sigmoid preserved ranking, so AP stayed 0.557127.
Changing score values slightly worsened Brier, 0.133043 to 0.133158. Separation
prevents fitting evaluation labels but does not guarantee an improvement. Brier
alone does not prove calibration, and sparse reliability bins are uncertain.

### 9. Why use threshold 0.30? How do false positives and negatives differ here?

It was a predefined educational scenario, not the validation-F1 threshold or an
optimized lending policy. On grouped forest validation it flagged 1,075 accounts,
with precision 51.91% and recall 56.77%. False positives are 517 non-defaulting
accounts flagged for potential review; false negatives are 425 defaults missed.
At 0.50 review volume falls to 556 but missed defaults rise to 612. We did not
measure business costs, capacity constraints or customer consequences.

### 10. What did error analysis reveal, and what can your evaluation not establish?

At threshold 0.30, grouped forest recall was 92.06% with PAY_0>=1 and 19.62%
without recent delay. 385 of 425 false negatives were in the latter segment.
This is an observed blind spot, not a causal or fairness conclusion. Repeated
validation decisions, unknown customer linkage, one split/seed and historical
Taiwan demographics limit interpretation. The previously inspected test is
exploratory; no independent temporal/external or lending-suitability claim follows.

## Implemented versus future work

Implemented: four-model CPU comparison; train-fitted preprocessing; engineered
features and ablation; exact-pattern grouped holdout; separated sigmoid calibration;
reliability/PR/confusion plots; fixed-threshold and aggregate error analysis;
checkpoint verification; strict paired-artifact CSV inference; documented tests/logs.

Future: multi-seed/grouped-fold uncertainty analysis; individual feature ablations;
temporal/external evaluation if suitable independent data becomes available;
demographic-impact studies; full optimizer/RNG resume checkpoints if needed;
an educational demo only when separately requested. No production deployment,
business-benefit measurement, class weighting/SMOTE or fairness certification occurred.

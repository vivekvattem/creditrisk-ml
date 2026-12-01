# Initial exploratory run

Run on the original UCI data using `python train.py --data <file.xls> --output <directory> --skip-torch`; seed 42, train/validation/test = 21,000/4,500/4,500. Full metrics are in `baseline_results.json`. Positive fraction: about 22.1%.

Validation average precision: majority 0.2211, logistic regression 0.5104, random forest 0.5477. Random forest was selected on validation average precision. The threshold was chosen by validation F1. Its test average precision was 0.5471 and F1 was 0.5400 for this exploratory run.

This test partition was evaluated during development. Treat the values as exploratory, not as an independent final estimate after future changes. For a stronger final evaluation, predefine your final modeling choices and evaluate on an independent external or genuinely untouched dataset; changing the random seed alone does not make previously inspected data independent.

The PyTorch implementation was not run in the creation environment because installation ran out of disk space. Train and compare it on your own machine before claiming results. The synthetic smoke run and the original-data classical run verified loading, training, model selection, and reporting for the classical path.

# Phase 1 verification — 2026-12-01

On the user's Apple arm64 Mac, created `.venv` with Python 3.13.5 and installed
the existing requirements. Exact versions are in `requirements-lock.txt`.
Original UCI data: 30,000 rows, 23 inputs, 6,636 defaults (22.12%). The four
engineered features produce 27 columns, expanded to 37 after preprocessing.

Command:

```bash
.venv/bin/python -u train.py --data 'data/default of credit card clients.xls' --output results/phase1-classical --skip-torch --evaluate-test
```

| Model | Validation average precision | Validation Brier score |
| --- | ---: | ---: |
| Constant training-prior baseline | 0.221111 | 0.172221 |
| Logistic regression | 0.510437 | 0.141751 |
| Random forest | 0.546373 | 0.136859 |

Random forest remained the validation winner. Its AP was 0.001347 lower than
the inherited result; exact numerical reproduction was not achieved. The
original run lacks an environment snapshot, so the cause is unconfirmed.
Current versions include scikit-learn 1.9.1 and NumPy 2.5.5.

The explicitly enabled exploratory scoring path was checked: test AP 0.547562,
F1 0.542965, threshold 0.289123 selected by validation F1. These are **exploratory
test results**, not an independent final benchmark. Future runs now omit test
scoring unless `--evaluate-test` is supplied.

Measured script runtime after imports: 13.17 seconds; random-forest fit,
validation prediction and artifact saving: 8.80 seconds. These are local timings
from this run, not controlled performance benchmarks. Four safety tests passed
in 2.438 seconds. `pip check` passed. PyTorch 2.15.0 imported and passed a CPU
autograd sanity check, but the project's neural training loop has not been run.

The audit found 56 duplicate feature rows beyond the first occurrence, including
35 exact duplicates when the target is also included. Distinct feature patterns
shared across partitions: train/validation 9, train/test 12, validation/test 2.
This raises a possible validation-optimism concern; compare grouped or deduplicated
validation during Phase 3. Matching features alone do not prove the same person
appears twice. Keep these comparisons separate from the original-split run.

Original inputs contain no missing cells; the ratio features intentionally create
2,598 missing cells where denominators are invalid. Training-fitted median
imputation handles them. Education codes include 0, 5, 6 and marriage includes 0;
the current one-hot encoding retains those observed codes without assigning new
meanings.

Detailed decisions and compact machine-readable evidence are in
`logs.d/2026-12-01-phase1.md` and `logs.d/2026-12-01-phase1-results.json`.
Local models, console output and full results are in `results/phase1-classical/`.

# Phase 2 verification — 2026-12-01

Command (no test evaluation flag):

```bash
.venv/bin/python -u train.py --data 'data/default of credit card clients.xls' --output results/phase2-cpu --epochs 30 --device cpu
```

All four models were trained on the same original seed-42 split with 21,000
training rows and 4,500 validation rows. Training-only preprocessing yields
37 float32 neural inputs. Classical validation AP/Brier reproduced Phase 1:

| Model | Validation average precision | Validation Brier score |
| --- | ---: | ---: |
| Constant training-prior baseline | 0.221111 | 0.172221 |
| Logistic regression | 0.510437 | 0.141751 |
| Random forest | 0.546373 | 0.136859 |
| PyTorch MLP | 0.544942 | 0.136327 |

The MLP architecture/settings were retained: Linear(37,64), ReLU, Dropout(0.2),
Linear(64,32), ReLU, Linear(32,1), totaling 4,545 parameters. One output logit,
BCEWithLogitsLoss, Adam lr=0.001 and weight_decay=0.0001, shuffled batches of
256, two CPU threads, torch/loader seed 42, max 30 epochs. Unweighted loss;
no oversampling. Patience=5, improvement threshold=0.00001, selected by validation
BCE; model comparison still uses validation AP.

Completed 27 epochs; best epoch 22; validation BCE 0.4327239096. Early stopping
restored epoch 22 after five non-improving epochs. Last-epoch training/validation
BCE: 0.4227504009 / 0.4347119033; first epoch: 0.5384516201 / 0.4653940499.
Both curves improve initially, then training loss decreases while validation
plateaus/worsens slightly, consistent with mild late overfitting. Training dropout
and changing batch weights make the two losses imperfectly comparable.

Measured CPU loop time: 3.3606 s; MLP call including setup, saving and reload:
5.9110 s; full pipeline after top-level imports: 11.4035 s. These local timings
are not controlled performance benchmarks. Environment: Python 3.13.5, torch
2.15.0, NumPy 2.5.5, pandas 2.3.3, scikit-learn 1.9.1, joblib 1.6.0.
Matplotlib 3.11.2 was added for plotting; complete versions are locked.

Both in-run and separate-process checkpoint verification passed on all 4,500
validation rows: maximum absolute prediction difference 0.0, with rtol=1e-6 and
atol=1e-7. Separate-process BCE/AP/Brier also matched. The checkpoint stores
selected inference weights and metadata, not the optimizer/RNG state required
for exact resumption. The preprocessor must accompany it.

Eight tests passed in 1.953 s (four existing, four neural). pip check passed.
Added explicit invalid-epoch and non-finite-loss failures, shared architecture/
loading helpers, recorded stopping metadata, and a checkpoint round-trip check.
The controlled early-stopping test uses scripted validation losses with real
training updates to prove that the saved weights are from the best epoch.
There were no training or test-suite failures in this phase.

No UCI test scoring occurred: test_evaluated=false and no top-level test metrics
in the saved results. Existing synthetic CLI tests exercise test-flag behavior
only on temporary synthetic data. Earlier test results remain exploratory.
Nine shared training/validation feature patterns and repeated validation-based
decisions may make validation optimistic. The AP gap of 0.001430 favoring the
forest is not evidence of statistical significance. The MLP's 0.000531 Brier
advantage does not prove calibration. Phase 3 retains duplicate-aware validation,
feature ablation, calibration and diagnostic work.

Artifacts: `results/phase2-cpu/` contains results, checkpoint, preprocessor,
validation scores, history, checkpoint verification and standalone loss PNG/SVG.
Compact numerical history/evidence and decisions are preserved under `logs.d/`.
See `docs/pytorch_walkthrough.md` for the implementation and interview explanations.

# Phase 3 verification — 2026-12-01

Fixed the protocol before outcomes; see logs.d/2026-12-01-phase3.md. Command:

```bash
.venv/bin/python -u phase3.py --data 'data/default of credit card clients.xls' --output results/phase3 --epochs 30
.venv/bin/python plot_phase3.py --run results/phase3
```

Excluded all 4,500 original test rows before analysis. Used only the 25,500-row
original train+validation pool. Groups are exact matches across the 23 raw input
features, never target/ID/index. Nine patterns cross the ordinary boundary,
with 9 training and 9 validation rows; 5 patterns have matching labels, 4 conflict.
The pool has 25,460 distinct patterns, 38 repeated patterns (78 rows), 40 excess
rows beyond first occurrence and 15 conflicting-label patterns.

Original train/validation sizes: 21,000/4,500; default rates 22.119%/22.111%.
GroupShuffleSplit seed 42, holdout fraction 3/17 of groups: 20,999/4,501 rows;
default rates 22.177%/21.840%; shared groups zero. It is one grouped holdout;
changed memberships and balance confound any attribution to duplicate handling.

| Split | Features | Model | Validation AP | Brier |
| --- | --- | --- | ---: | ---: |
| Ordinary | Original | Prior | 0.221111 | 0.172221 |
| Ordinary | Engineered | Prior | 0.221111 | 0.172221 |
| Ordinary | Original | Logistic | 0.502530 | 0.145849 |
| Ordinary | Engineered | Logistic | 0.510437 | 0.141751 |
| Ordinary | Original | Forest | 0.544230 | 0.136773 |
| Ordinary | Engineered | Forest | 0.546373 | 0.136859 |
| Ordinary | Original | MLP | 0.544521 | 0.136165 |
| Ordinary | Engineered | MLP | 0.544942 | 0.136327 |
| Grouped | Original | Prior | 0.218396 | 0.170711 |
| Grouped | Engineered | Prior | 0.218396 | 0.170711 |
| Grouped | Original | Logistic | 0.511993 | 0.142514 |
| Grouped | Engineered | Logistic | 0.504172 | 0.140750 |
| Grouped | Original | Forest | 0.550877 | 0.134031 |
| Grouped | Engineered | Forest | 0.555036 | 0.132955 |
| Grouped | Original | MLP | 0.550432 | 0.132916 |
| Grouped | Engineered | MLP | 0.554305 | 0.133002 |

Same partitions, preprocessing rules and hyperparameters within each ablation
pair. Original inputs yield 33 transformed columns; engineered inputs yield 37.
MLP best/completed epochs: ordinary original 29/30; ordinary engineered 22/27;
grouped original 29/30; grouped engineered 29/30. All checkpoint checks passed.
Ordinary engineered metrics exactly reproduce Phase 2. Engineering improves
forest AP on both splits, but other model/metric effects are mixed. No final
feature selection, superiority or independence claim was made from these tables.

Calibration was fitted only on grouped training-side data: seed-43 grouped
80/20 split gives 16,798 model-fit and 4,201 calibration rows, evaluated on 4,501
outer validation rows; every pair has zero shared groups. Preprocessing fits
only model-fit rows. A fresh forest uses original settings. Sigmoid calibration
is logistic regression on clipped forest log odds (C=1, epsilon=1e-6), with slope
0.921880 and intercept -0.121881. On the same forest/evaluation rows, Brier
0.1330427894 becomes 0.1331576036; AP remains 0.5571265405. Calibration slightly
worsened Brier. Do not attribute differences against the larger-fit forest to
calibration. Reliability diagrams and bin counts are descriptive; sparse bins
and finite calibration data preclude strong calibration conclusions.

Grouped engineered forest at thresholds 0.20/0.30/0.50 has precision
39.74%/51.91%/66.73%, recall 68.97%/56.77%/37.74%, flagged count
1,706/1,075/556, FP 1,028/517/185 and FN 305/425/612. At 0.30, TN=3,001 and
TP=558. Among accounts with PAY_0>=1, recall is 464/504=92.06%; otherwise it
is 94/479=19.62%. This is a descriptive error pattern, not causal/fairness
evidence. Costs, interventions and real review utility were not estimated.

Total experiment time after imports 36.7572 s, sequential CPU; calibration
experiment 3.2921 s. No dependency changes: Python 3.13.5, NumPy 2.5.5,
pandas 2.3.3, sklearn 1.9.1, torch 2.15.0, joblib 1.6.0, Matplotlib 3.11.2.
All 14 tests passed in 1.935 s; pip check passed. PNG/SVG reliability, PR and
confusion figures were rendered and visually inspected. No training/test failures
occurred. Full results, per-run timings, predictions and split hashes are in
results/phase3; aggregate evidence/CSVs and audit decisions are in logs.d.

No further original-test evaluation was performed. Validation is reused and
exploratory. Single split/seed, pattern grouping without known customer linkage,
historical Taiwan population, demographic inputs and absent temporal/external
validation limit all findings. See docs/phase3_findings.md for the complete
analysis, five interview Q&As and remaining résumé work.

# Phase 4 verification — 2026-12-01

Retained an educational inference configuration: uncalibrated forest plus the
four engineered features, original seed-42 training split. The existing CPU MLP
remains an explicit alternative. Both inference paths use fixed threshold 0.30,
separate from the validation-F1 threshold in results.json. This is a workflow
choice, not a global optimum, statistical-superiority or real lending-policy claim.
Mixed ablation findings and the negative calibration result remain documented.

Commands executed:

```bash
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python -m pip --disable-pip-version-check --no-cache-dir check
.venv/bin/python -u train.py --data 'data/default of credit card clients.xls' --output results/phase4-cpu --epochs 30 --device cpu
.venv/bin/python verify_neural.py --data 'data/default of credit card clients.xls' --run results/phase4-cpu
.venv/bin/python verify_inference.py --data 'data/default of credit card clients.xls' --run results/phase4-cpu
.venv/bin/python predict.py --run results/phase4-cpu --input examples/synthetic_accounts.csv --output results/phase4-example-rf.csv
.venv/bin/python predict.py --run results/phase4-cpu --input examples/synthetic_accounts.csv --output results/phase4-example-mlp.csv --model pytorch_mlp
.venv/bin/python plot_training.py --run results/phase4-cpu
```

Fresh CPU training exactly reproduced every Phase 2 validation AP/Brier value:
prior 0.221111/0.172221, logistic 0.510437/0.141751, forest
0.546373/0.136859, MLP 0.544942/0.136327. These remain reused exploratory
validation scores. MLP completed 27 epochs, restored epoch 22, BCE
0.4327239096. Loop time 4.8168 s; MLP call 8.2511 s; full reported training
pipeline time after imports 19.1648 s (excludes final manifest export). Local
timings are not controlled benchmarks. No test performance was computed.

Standalone checkpoint verification reproduced all 4,500 validation probabilities
exactly (max difference 0.0). CSV inference, using matching saved preprocessing
and batched prediction, matched saved validation scores at max differences
1.110223e-16 for forest and 1.192093e-7 for MLP. Allowed tolerances were
1e-12/1e-12 and 1e-6/1e-7 (rtol/atol), respectively. All 4,500 binary flags
matched for each model at 0.30. Three fictional example rows were also scored
successfully by each actual CLI; these are software checks, not model evaluation.

All 25 tests passed in 2.248 s after fixing an initial test-fixture attribute
named run that shadowed TestCase.run. The failed transcript was retained. Eleven
new inference tests cover input schema/codes, blanks/negative bills, no refitting,
paired-model predictions, artifact integrity, partial batches, threshold boundary
and CLI failures. pip check passed; all 32 installed package pins matched the
unchanged lock. A no-index pip dry run accepted the lock. No clean-environment
reinstallation or external CI run was performed. Original archive extraction
using the documented zipfile CLI reproduced the expected Excel checksum.

New packaging: predict.py and verify_inference.py; versioned inference manifest
export with paired-file hashes; preserved validation references; completed-run
overwrite guard; fictional CSV examples; aggregate figures under docs/figures;
expanded .gitignore; rewritten runnable README; inference contract, publication
checklist and verified résumé/explanation/ten-question interview materials.
Inference is CPU-only, applies stored transforms and does not fit or calculate
metrics. Checkpoints omit optimizer/RNG state required for exact training resumption.

Artifacts and console/check output are in results/phase4-cpu and results/phase4-*.
Compact evidence/decisions are in logs.d/2026-12-01-phase4*. No demo, workspace
Git initialization, remote creation, publication or external messaging occurred.
Code-license choice, owner review of public files/log paths and fresh-machine/CI
installation remain before release. Historical Taiwan data, demographic inputs,
duplicate/validation dependence and absent temporal/external evidence still limit
all generalization, fairness and lending claims.

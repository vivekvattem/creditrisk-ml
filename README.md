# CreditRisk ML

Public repository: [vivekvattem/creditrisk-ml](https://github.com/vivekvattem/creditrisk-ml).

An educational, reproducible CPU project predicting next-month credit-card
default using the UCI Default of Credit Card Clients dataset. It compares a
constant-prior baseline, logistic regression, random forest and a small PyTorch
network, then investigates evaluation boundaries, probabilities and errors.

**All performance below is exploratory.** Validation has guided multiple choices;
the original test partition was inspected during earlier development and is not
an independent final benchmark. This is not a lending decision system. No demo,
production deployment, fairness certification or real lending suitability is claimed.

## Retained configuration

The default inference example uses the **uncalibrated random forest plus four
engineered features**, retaining the original seed-42 training split. This keeps
the established workflow reproducible; it is not a global optimum or proof that
forest is statistically superior to MLP. Feature engineering had mixed effects,
and the tested sigmoid calibration did not improve Brier score.

The **PyTorch MLP remains a first-class training and inference alternative**:

```text
37 inputs -> Linear(64) -> ReLU -> Dropout(0.2)
          -> Linear(32) -> ReLU -> Linear(1) -> logit
```

It has 4,545 parameters. Training uses BCEWithLogitsLoss, Adam (lr=0.001,
weight_decay=0.0001), shuffled batches of 256, seed 42 and two CPU threads.
Maximum 30 epochs; validation-BCE early stopping uses patience 5/min_delta=1e-5.
The verified run completed 27 epochs and restored epoch 22 (BCE 0.432724).
Sigmoid is applied once at inference. See the [PyTorch walkthrough](docs/pytorch_walkthrough.md).

Both inference paths use **threshold 0.30**, an educational flag scenario from
Phase 3. This is separate from the validation-F1 threshold in results.json;
predict.py uses the manifest threshold and does not claim a real review/lending policy.

## Mac setup

Tested on Apple arm64 with **Python 3.13.5**. Clone the public source and set up
the environment:

```bash
git clone https://github.com/vivekvattem/creditrisk-ml.git
cd creditrisk-ml
python3 --version
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --no-cache-dir -r requirements-lock.txt
python -m pip check
```

Use Python 3.13 for the recorded lock. The 32 pinned packages include NumPy 2.5.5,
pandas 2.3.3, scikit-learn 1.9.1, torch 2.15.0, joblib 1.6.0 and Matplotlib 3.11.2.
requirements.txt provides broader ranges for other compatible environments;
using different versions may change results. Inference requires the saved
scikit-learn version. Phase 4 verified the existing environment matched the full
lock and reproduced training; a fresh-machine/CI installation has not been verified.

## Obtain the original dataset

Use the [official UCI dataset page](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients).
UCI lists this dataset under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Citation: Yeh, I. (2009). *Default of Credit Card Clients* [Dataset]. UCI Machine
Learning Repository. https://doi.org/10.24432/C55S3H.

Download the original Excel manually into data/, or use the official archive:

```bash
mkdir -p data
curl --fail --location --retry 2 'https://archive.ics.uci.edu/static/public/350/default%2Bof%2Bcredit%2Bcard%2Bclients.zip' -o data/uci-default.zip
python -m zipfile -e data/uci-default.zip data
shasum -a 256 'data/default of credit card clients.xls'
```

The verified Excel SHA-256 is
`30c6be3abd8dcfd3e6096c828bad8c2f011238620f5369220bd60cfc82700933`.
It contains 30,000 records and 23 inputs; 6,636 defaults (22.12%). Raw files stay
in ignored data/. The Excel is unmodified; derived features are computed in memory.
Preserve attribution/license information if redistributing data or derived material.

## Train, verify and score CSVs

Use a fresh output directory; training refuses to replace a completed run.
None of these commands enables test scoring:

```bash
python train.py --data 'data/default of credit card clients.xls' --output results/my-run --epochs 30 --device cpu
python verify_neural.py --data 'data/default of credit card clients.xls' --run results/my-run
python verify_inference.py --data 'data/default of credit card clients.xls' --run results/my-run
python predict.py --run results/my-run --input examples/synthetic_accounts.csv --output results/my-run-rf.csv
python predict.py --run results/my-run --input examples/synthetic_accounts.csv --output results/my-run-mlp.csv --model pytorch_mlp
python plot_training.py --run results/my-run
python -m unittest discover -s tests -v
```

The three example records are **fictional**, not UCI customers or validation
evidence. Inference requires all 23 original feature columns, accepts an optional
text ID, and rejects targets, extra/missing fields, malformed rows, non-numeric
values, infinities and invalid codes. Blank cells use saved training-fitted
imputation. Negative bill amounts are allowed. Column order may vary.

Output columns: row_number, optional ID, default_score, prediction, model,
threshold. prediction is 1 when default_score >= 0.30. Scores are not established
calibrated probabilities or credit recommendations. See the exact
[CSV contract and artifact requirements](docs/inference.md).

Training saves a fitted preprocessor, classical models, MLP checkpoint/history,
validation score references, results and inference_manifest.json. The manifest
binds models, preprocessing and results by checksum and records schema/settings.
Inference loads/transforms without refitting; MLP prediction uses CPU/eval/no_grad.
Only load trusted local artifacts. Checksums detect accidental mixing, not authenticity.
Checkpoints omit optimizer/RNG state and cannot resume training exactly.

## Methodology and exploratory results

ID is removed. Four row-local features add bill/limit ratio, payment/bill ratio,
number of delayed months and bill change. The original split is stratified
70/15/15 with seed 42: 21,000 training / 4,500 validation / 4,500 reserved rows.
Only training fits median/mode imputation, numeric scaling and one-hot encoding.
Engineering yields 37 transformed columns; original features yield 33.

Classical settings: DummyClassifier(strategy='prior'); LogisticRegression
(max_iter=1000, random_state=42); RandomForestClassifier(n_estimators=150,
min_samples_leaf=5, n_jobs=2, random_state=42). Other estimator defaults come
from the locked scikit-learn version. MLP settings are listed above.

Validation AP selects the training report's model; validation F1 selects its
historical analysis threshold. MLP checkpoints use validation BCE, which need not
select the epoch with maximum AP. All validation has been reused for development.
The legacy --evaluate-test option exists for explicitly exploratory scoring;
it was not used on UCI data in Phases 2–4 and is not part of the reproduction workflow above.

Phase 4 reproduced every Phase 2 AP/Brier value below with zero metric difference.
The grouped column is the Phase 3 sensitivity experiment, not a new final benchmark:

| Model with engineering | Ordinary AP | Ordinary Brier | Grouped AP | Grouped Brier |
| --- | ---: | ---: | ---: | ---: |
| Constant prior | 0.221111 | 0.172221 | 0.218396 | 0.170711 |
| Logistic regression | 0.510437 | 0.141751 | 0.504172 | 0.140750 |
| Random forest | 0.546373 | 0.136859 | 0.555036 | 0.132955 |
| PyTorch MLP | 0.544942 | 0.136327 | 0.554305 | 0.133002 |

AP evaluates default ranking across precision/recall thresholds. Brier evaluates
overall probability error, not calibration alone. Forest/MLP differences are
small; no statistical-superiority conclusion follows from one split/seed.

![Exploratory forest and MLP precision-recall comparison](docs/figures/precision_recall.png)

### Duplicate-aware sensitivity and feature ablation

Phase 3 excluded all original test rows and used only the 25,500 development rows.
Groups match all 23 original inputs exactly, excluding target/ID/index. The pool
has 38 repeated patterns involving 78 rows; 15 patterns have conflicting labels.
Nine patterns cross the ordinary train/validation boundary (9 rows per side),
including four conflicting-label patterns. All copies/labels were retained together.

GroupShuffleSplit(seed=42, holdout fraction=3/17 of groups) has zero shared
patterns, 20,999 training / 4,501 validation rows. Validation default rate is
21.840%, versus 22.111% originally. Different memberships/balance confound
attributing score changes solely to duplicates. Grouping is one sensitivity split;
it neither identifies customers nor solves every leakage/dependence issue.

| Model | Ordinary original → engineered AP | Grouped original → engineered AP |
| --- | ---: | ---: |
| Logistic | 0.502530 → 0.510437 | 0.511993 → 0.504172 |
| Forest | 0.544230 → 0.546373 | 0.550877 → 0.555036 |
| MLP | 0.544521 → 0.544942 | 0.550432 → 0.554305 |

The baseline is unchanged. Engineering helps forest AP in both splits, but
grouped logistic AP drops and MLP Brier worsens slightly in both. This is mixed
evidence, not universal or per-feature benefit. Full AP/Brier tables are in
[Phase 3 findings](docs/phase3_findings.md) and [EXPERIMENT.md](EXPERIMENT.md).

### Probability quality, thresholds and errors

Reliability analysis uses 10 fixed bins with counts; sparse tails are uncertain.
A separate group-disjoint calibration experiment fitted preprocessing/forest on
16,798 rows and sigmoid calibration on 4,201 others, evaluating both versions on
4,501 reused grouped validation rows. Brier slightly worsened, 0.133043 → 0.133158;
AP stayed 0.557127 because ranking was preserved. The retained configuration is
uncalibrated. See the [reliability figure](docs/figures/reliability.png).

Illustrative grouped engineered forest thresholds:

| Threshold | Precision | Recall | Accounts flagged |
| --- | ---: | ---: | ---: |
| 0.20 | 39.74% | 68.97% | 1,706 |
| 0.30 | 51.91% | 56.77% | 1,075 |
| 0.50 | 66.73% | 37.74% | 556 |

At 0.30, TN/FP/FN/TP = 3,001/517/425/558; see the
[confusion matrices](docs/figures/confusion_matrix.png). False positives flag
non-defaulting accounts for potential unnecessary review; false negatives miss
defaults. Costs, interventions and business utility were not measured. Of 425
missed defaults, 385 had PAY_0<1. Recall was 92.06% with recent delay versus
19.62% without it: a descriptive blind spot, not a causal/fairness conclusion.

Run the sensitivity experiments separately:

```bash
python phase3.py --data 'data/default of credit card clients.xls' --output results/my-phase3-run --epochs 30
python plot_phase3.py --run results/my-phase3-run
```

## Verification and repository guide

Phase 4: 25 tests passed, pip check passed, and all 32 locked versions matched.
The fresh CPU training report took 19.165 seconds after imports; MLP loop 4.817 s.
These are observed local timings, not controlled benchmarks. Separate checkpoint
reload exactly matched 4,500 validation scores. CSV inference matched saved
validation scores within tolerance for both models, with identical binary flags:
maximum differences were 1.11e-16 for forest and 1.19e-7 for MLP. No additional
test performance was computed. [Phase 4 evidence](logs.d/2026-12-01-phase4-results.json)
records commands, versions, timings, the fixed test-fixture failure and outcomes.

![Exploratory PyTorch CPU loss history](docs/figures/loss_curve.png)

| Location | Purpose |
| --- | --- |
| train.py / predict.py | Train/export a paired run; validate and score CSVs |
| verify_neural.py / verify_inference.py | Checkpoint and CSV pipeline checks |
| phase3.py / plot_phase3.py | Sensitivity and probability/error diagnostics |
| plot_training.py | Render recorded MLP losses |
| tests/ / examples/ | Automated behavior checks and fictional input records |
| docs/ | Methodology, inference contract, interview material and figures |
| EXPERIMENT.md / logs.d/ | Historical findings and persistent measured audit trail |
| data/ / results/ | Ignored local datasets, models and predictions |

## Limitations and next steps

The dataset represents historical Taiwan customers with April–September 2005
inputs. Random/grouped splits do not establish future performance. No independent
temporal/external validation is available. SEX, EDUCATION, MARRIAGE and AGE are
used; demographic proxies and differential impacts have not been resolved or
certified fair. Repeated validation decisions, one seed, unknown customer linkage
and mixed ablation/calibration outcomes limit claims. Changing a split seed does
not erase prior test exposure. No real lending suitability is established.

Before staging public files, run the publication check:

```bash
python check_publication.py --list-files
```

This lists Git-tracked and nonignored candidate files and flags local artifacts,
personal home paths and selected credential patterns without printing secret values.
It also works before Git initialization using temporary metadata. It does not
commit or publish anything, and limited pattern checks are not an exhaustive
security guarantee. Common credential files and .private/ backups are ignored;
keep generated scores under results/ or predictions/. Public aggregate logs and
fictional examples remain included. The Phase 3 public evidence uses relative
source paths; its unmodified private original is retained locally.

See [verified résumé bullets, explanations and ten interview Q&As](docs/interview_preparation.md)
and the [publication checklist](docs/publication_checklist.md). A source-code license
has not yet been selected; the dataset license is separate. Owner file review and
a fresh-machine/CI check remain release-housekeeping tasks. No demo was built;
that is separate future work.

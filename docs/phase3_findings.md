# Phase 3: exploratory sensitivity, probability and error analysis

Verified on 2026-12-01, CPU, seed 42. The original 4,500 test rows were excluded
before these experiments. No new test predictions or test performance metrics
were computed. All results below are exploratory development results.

## Data boundaries and duplicate definition

The development pool contains the original 21,000 training and 4,500 validation
rows. Groups use exact equality of these **23 original input columns**:

```text
LIMIT_BAL, SEX, EDUCATION, MARRIAGE, AGE,
PAY_0, PAY_2, PAY_3, PAY_4, PAY_5, PAY_6,
BILL_AMT1, BILL_AMT2, BILL_AMT3, BILL_AMT4, BILL_AMT5, BILL_AMT6,
PAY_AMT1, PAY_AMT2, PAY_AMT3, PAY_AMT4, PAY_AMT5, PAY_AMT6
```

ID, target and DataFrame index are excluded. Grouping uses exact MultiIndex
factorization before preprocessing. The four engineered features are deterministic
functions of those inputs, so they do not distinguish identical original patterns.
Grouping by feature-plus-label would incorrectly separate conflicting labels.

| Finding (25,500-row development pool only) | Count |
| --- | ---: |
| Distinct feature patterns | 25,460 |
| Repeated patterns / rows belonging to them | 38 / 78 |
| Duplicate rows beyond first occurrence | 40 |
| Repeated patterns with matching / conflicting labels | 23 / 15 |
| Patterns shared by original train and validation | 9 |
| Original training / validation rows in shared patterns | 9 / 9 |
| Shared patterns with matching / conflicting labels | 5 / 4 |
| Shared patterns after grouped splitting | 0 |

These counts exclude the original test partition; earlier whole-dataset counts
have a different scope. A conflicting label is not necessarily a corrupt record:
two customers can have the same measured features but different outcomes. Their
unobserved circumstances can differ. We retained all labels and grouped the
patterns together instead of arbitrarily choosing one outcome. No claim follows
that these are repeated measurements of the same person.

## Ordinary versus grouped evaluation

The ordinary split exactly reconstructs the original seed-42 row partitions.
The grouped split uses GroupShuffleSplit(seed=42), holding out 3/17 of feature
groups from the same 25,500-row pool. This approximates the original holdout
size without searching seeds or using labels to construct groups. It is one
grouped holdout, not grouped cross-validation.

| Split | Train rows | Validation rows | Train default rate | Validation default rate | Shared groups |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ordinary | 21,000 | 4,500 | 22.119% | 22.111% | 9 |
| Grouped | 20,999 | 4,501 | 22.177% | 21.840% | 0 |

With all four engineered features:

| Model | Ordinary AP | Ordinary Brier | Grouped AP | Grouped Brier |
| --- | ---: | ---: | ---: | ---: |
| Constant prior | 0.221111 | 0.172221 | 0.218396 | 0.170711 |
| Logistic regression | 0.510437 | 0.141751 | 0.504172 | 0.140750 |
| Random forest | 0.546373 | 0.136859 | 0.555036 | 0.132955 |
| PyTorch MLP | 0.544942 | 0.136327 | 0.554305 | 0.133002 |

Ordinary engineered results exactly reproduce Phase 2. Grouped forest/MLP AP is
higher here, despite removal of shared patterns. That does not show that
duplicates were harmless, that grouping improves the model, or that grouped
validation is intrinsically easier. The rows, class balance, training order and
fitted models changed. Brier also depends on prevalence. These experiments do
not isolate a causal effect of duplicates. Grouping only enforces the stated
pattern boundary; it does not establish independence between customers or remove
all leakage. Reused development data and MLP checkpoint selection remain sources
of validation optimism. Forest and MLP remain too close to declare superiority
from one split/seed without an uncertainty assessment.

## Feature-engineering ablation

Each pair uses identical row partitions, preprocessing rules and model settings.
The original case has 23 inputs / 33 transformed columns; engineering adds four
numeric columns, yielding 27 inputs / 37 transformed columns. Median imputation,
scaling and one-hot encoding are fitted on that run's training rows only.
All MLPs retain 64/32 hidden layers, Adam and the 30-epoch/early-stopping protocol.
The input-layer size changes with the feature set, so this is one seeded training
protocol per condition, not an exhaustive capacity or optimization comparison.

| Split | Model | Original AP | Engineered AP | Original Brier | Engineered Brier |
| --- | --- | ---: | ---: | ---: | ---: |
| Ordinary | Logistic | 0.502530 | 0.510437 | 0.145849 | 0.141751 |
| Ordinary | Forest | 0.544230 | 0.546373 | 0.136773 | 0.136859 |
| Ordinary | MLP | 0.544521 | 0.544942 | 0.136165 | 0.136327 |
| Grouped | Logistic | 0.511993 | 0.504172 | 0.142514 | 0.140750 |
| Grouped | Forest | 0.550877 | 0.555036 | 0.134031 | 0.132955 |
| Grouped | MLP | 0.550432 | 0.554305 | 0.132916 | 0.133002 |

The prior baseline is unchanged within each split. Engineering improved forest
AP on both splits, but ordinary forest Brier worsened slightly. Grouped logistic
AP decreased even while Brier improved. MLP AP increased slightly on both splits,
while its Brier worsened slightly on both. The four features together show mixed,
model- and metric-dependent usefulness; this does not establish each feature's
individual value or universal benefit. All results were retained; no final
feature choice was made by cherry-picking these comparisons.

## Probability quality and separated calibration

Reliability diagrams use ten fixed equal-width bins, with per-bin row counts,
mean predicted probability and observed default fraction in results.json. Empty
bins are retained in numerical results and omitted from plotted lines.
The diagrams compare all four engineered models on both validation splits.

On grouped forest validation, scores in [0.2,0.3) average 0.2415 while the
observed rate is 0.1902 (631 rows). The [0.9,1.0] bin has only 11 rows, so its
0.9222 predicted versus 0.7273 observed difference is highly uncertain. MLP has
only one row in that highest bin. Do not overinterpret a smooth connected line
or tiny bins. No calibration confidence intervals were estimated.

The additional forest calibration experiment used three disjoint feature-group
partitions, with calibration split seed 43:

| Role | Rows | Default rate | What is fitted |
| --- | ---: | ---: | --- |
| Model fit | 16,798 | 22.169% | Preprocessing and fresh random forest |
| Calibration | 4,201 | 22.209% | Sigmoid calibrator only |
| Grouped outer validation | 4,501 | 21.840% | Nothing in this calibration experiment |

There are zero shared feature groups between every pair. The calibrator is
logistic regression on clipped log odds of forest probabilities, C=1,
epsilon=1e-6. It has slope 0.921880 and intercept -0.121881. Its fit receives
calibration scores/labels only; it never fits the validation observations.
The outer validation data remains reused exploratory data, not a new final set.

| Same smaller fitted forest | Validation AP | Validation Brier |
| --- | ---: | ---: |
| Uncalibrated | 0.557127 | 0.133043 |
| Sigmoid calibrated | 0.557127 | 0.133158 |

Calibration slightly worsened Brier by 0.000115; it did not improve this run.
The positive-slope sigmoid preserved ordering, so AP stayed exactly the same.
Do not compare this smaller-fit forest with the full-training forest as an
isolated calibration effect. Finite calibration-sample variability or a
restrictive mapping are possible explanations for the outcome, not verified
causes. No additional calibration methods were searched after seeing this result.
Brier measures overall probability error; it does not establish calibration
alone, and approximate reliability does not imply useful discrimination.

## Threshold scenarios and errors

Thresholds 0.20, 0.30 and 0.50 were fixed before results. The local thresholds.csv
contains forest and MLP results on both splits. Grouped engineered forest:

| Threshold | Precision | Recall | Flagged accounts | Flagged share | False positives | False negatives |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.20 | 39.74% | 68.97% | 1,706 | 37.90% | 1,028 | 305 |
| 0.30 | 51.91% | 56.77% | 1,075 | 23.88% | 517 | 425 |
| 0.50 | 66.73% | 37.74% | 556 | 12.35% | 185 | 612 |

In this run, raising the threshold reduced review volume and recall while
increasing precision. Precision is not mathematically guaranteed to improve
at every possible threshold. At 0.30, confusion counts are TN=3,001, FP=517,
FN=425, TP=558. The ordinary-split counterpart is TN=3,016, FP=489, FN=452,
TP=543. Standalone PR curves and confusion matrices accompany the report.

In an educational account-review scenario, a false positive is a flagged account
whose customer did not default, creating potentially unnecessary review. A false
negative is an unflagged account whose customer did default, missing the intended
review signal. No costs, interventions, customer impact or business utility were
measured. None of these thresholds is a lending policy or a deployment recommendation.

A useful descriptive blind spot at threshold 0.30:

| Latest repayment status | Validation rows | Defaults | Caught defaults | Recall |
| --- | ---: | ---: | ---: | ---: |
| PAY_0 >= 1 (recent delay) | 1,018 | 504 | 464 | 92.06% |
| PAY_0 < 1 | 3,483 | 479 | 94 | 19.62% |

385 of 425 false negatives had no recent delay according to this definition.
There were also 74 actual defaults with scores below 0.10, and seven non-defaults
with scores at least 0.80. These show limits of the observed features and model;
they do not establish the cause of any person's outcome or a fairness finding.

## Reproduction, checks and remaining work

```bash
python phase3.py --data 'data/default of credit card clients.xls' --output results/my-phase3-run --epochs 30
python plot_phase3.py --run results/my-phase3-run
python -m unittest discover -s tests -v
```

The four split/feature combinations and one calibration experiment completed in
36.757 seconds after imports, sequentially on CPU. Python 3.13.5; NumPy 2.5.5;
pandas 2.3.3; scikit-learn 1.9.1; torch 2.15.0; joblib 1.6.0; Matplotlib 3.11.2.
No packages changed. Local timings are not controlled performance benchmarks.
All 14 tests and pip check passed. All four MLP checkpoint round trips passed.

Code additions: phase3.py, plot_phase3.py and six targeted tests. train.py now
shares its original feature schema and classical model factory with experiments;
the neural architecture and settings were preserved. Full local artifacts live
under results/phase3; aggregate results and decisions are retained in logs.d.

Before résumé packaging: finish multi-seed or grouped-fold robustness/uncertainty
checks if claiming stable gains, choose and document the retained feature/model
configuration without hiding mixed results, organize the reproduction and
inference path, and prepare verified résumé/interview wording. A small demo can
follow the now-working pipeline. This project can be described honestly as an
educational benchmark; résumé use does not require deployment or superiority.

The data describes Taiwan customers and historical April–September 2005 inputs.
Random/grouped splitting does not establish future performance. There is no
temporal or external validation. SEX, EDUCATION, MARRIAGE and AGE are included;
their use in consequential decisions raises proxy and differential-impact
concerns that these experiments do not resolve. No production readiness, fairness
certification, lending suitability or causal claim is supported.

## Five interview questions with evidence-based answers

**1. Why not define duplicate groups using features and the target together?**
Four of nine shared patterns have conflicting labels. Including the target would
split indistinguishable inputs by outcome and could put them across partitions.
We group on the 23 inputs only, keeping those labels together without discarding
either outcome. The pattern is not proof of customer identity.

**2. Grouped forest AP increased from 0.5464 to 0.5550. Does that prove the
original duplicate overlap was harmless?**
No. Grouped validation uses different rows and a 21.84% default rate versus
22.11%. Training membership/order and fitted models also changed. This is a
split-sensitivity result, not an estimate of the causal effect of duplicates.

**3. Did your four engineered features improve the project?**
Their usefulness is mixed. Forest AP improved on both splits, but grouped
logistic AP fell from 0.5120 to 0.5042. MLP Brier worsened slightly on both.
We need more robust comparisons and possibly individual-feature ablations before
claiming general gains; we retained the complete table rather than one best score.

**4. Why did sigmoid calibration leave AP unchanged but worsen Brier?**
Its positive slope preserves ranking, while rescaling probability values changes
squared probability error. Our separated calibration changed Brier from
0.133043 to 0.133158, with AP unchanged at 0.557127. Separation avoids fitting
on evaluation labels; it does not guarantee an improvement or prove calibration.

**5. Why not choose the 0.50 threshold because its precision is highest?**
On grouped forest validation it flags only 556 accounts but misses 612 defaults.
At 0.20, it flags 1,706 and misses 305. The trade-off needs actual review capacity,
costs and customer-impact evidence, none of which this benchmark provides.
At 0.30, recall is only 19.62% among accounts without recent delay, another
important limitation. We therefore present scenarios, not a lending policy.

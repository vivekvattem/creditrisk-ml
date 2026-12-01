# Reproducible educational inference

The retained configuration is an uncalibrated random forest with the four existing
engineered features, trained on the original seed-42 21,000-row training split.
The 37-input PyTorch MLP remains an explicit alternative. Both share the fitted
training preprocessor and use threshold **0.30** for an illustrative binary flag.
This choice preserves the established workflow, not a global optimum or evidence
that the forest is statistically superior. Phase 3 found mixed engineering effects
and no Brier improvement from sigmoid calibration. No demo or lending system is built.

## Train and load a matching run

From the repository root, with the virtual environment activated:

```bash
python train.py --data 'data/default of credit card clients.xls' --output results/my-run --epochs 30 --device cpu
python predict.py --run results/my-run --input examples/synthetic_accounts.csv --output results/my-run-scores-rf.csv
python predict.py --run results/my-run --input examples/synthetic_accounts.csv --output results/my-run-scores-mlp.csv --model pytorch_mlp
```

Use a new output folder for training. A completed results.json prevents accidental
replacement of historical results. No test evaluation flag is used. With
--skip-torch, only forest inference is packaged; that does not produce an MLP.
Phase 3 experiment folders are sensitivity artifacts and do not contain this
manifest; use train.py for the retained ordinary-split inference configuration.

The new inference_manifest.json names the raw schema, engineering version,
transformed dimension, models, threshold, seed, versions and file checksums.
Inference verifies the selected model, preprocessor and results.json checksums
before deserialization, then transforms rather than fitting anything. It requires
the exact saved scikit-learn version; recreate the locked environment if it differs.
Checksums detect accidental artifact mixing, not a maliciously rewritten manifest.
Load only your own trusted joblib/checkpoint artifacts.

Minimum retained files: inference_manifest.json, results.json,
preprocessor.joblib, and random_forest.joblib for forest inference;
pytorch_model.pt replaces the forest file for the MLP path. Keeping the complete
training output directory is simplest. Models/results/data remain local and ignored.

## Input CSV contract

One UTF-8 CSV header (optional BOM), case-sensitive names, all 23 columns below:

```text
LIMIT_BAL, SEX, EDUCATION, MARRIAGE, AGE,
PAY_0, PAY_2, PAY_3, PAY_4, PAY_5, PAY_6,
BILL_AMT1, BILL_AMT2, BILL_AMT3, BILL_AMT4, BILL_AMT5, BILL_AMT6,
PAY_AMT1, PAY_AMT2, PAY_AMT3, PAY_AMT4, PAY_AMT5, PAY_AMT6
```

- Column order may vary. Optional ID is returned as text and is never a feature.
- No target, engineered features or other extra columns. Duplicate headers,
  malformed row widths and empty datasets are errors.
- Every feature must contain finite numeric values or a blank cell. Blank cells
  use training-fitted median/mode imputation. Strings such as NaN/null/unknown
  and infinities are rejected; write an empty cell for missing data.
- SEX: 1/2. EDUCATION: 0–6. MARRIAGE: 0–3. These include observed extra UCI codes;
  the project does not invent demographic meanings for undocumented codes.
- AGE: positive integer or blank. LIMIT_BAL: positive number or blank.
- PAY_0 and PAY_2–PAY_6: integer from -2 through 9, or blank. Do not assign
  invented meanings to the dataset's undocumented repayment codes.
- Amount columns can be numeric decimals. Negative bill values are accepted.
  Amounts use the historical dataset's nominal NT-dollar scale, not INR or USD.
- These checks validate software inputs; they do not establish that a profile
  is financially plausible, in distribution or appropriate for real credit use.

examples/synthetic_accounts.csv contains three invented records, including a
negative bill amount. It contains no UCI customer records. When adapting the
schema, copy the header and supply your own authorized educational inputs;
do not use the original UCI test partition as a new final evaluation.

## Output and decision rule

The output preserves input order and contains:

| Column | Meaning |
| --- | --- |
| row_number | 1-based CSV data-record order, excluding header |
| ID | Optional input text reference, preserved if supplied |
| default_score | Forest predict_proba for class 1, or sigmoid of MLP logit |
| prediction | 1 when default_score >= 0.30; otherwise 0 |
| model | random_forest or pytorch_mlp |
| threshold | Manifest threshold, currently 0.30 |

The binary prediction is an illustrative model flag, not a factual outcome or
lending action. Scores have not been established calibrated or suitable for
credit decisions. Threshold 0.30 was one of the fixed Phase 3 review-volume
scenarios; it is not claimed cost-optimal. The validation-F1 threshold retained
in results.json belongs to the historical training analysis and is **not used
by predict.py**. The manifest is the inference threshold source of truth.

Inference runs on CPU. --batch-size defaults to 1024 and controls transformation/
prediction batch size; CSV parsing still loads the input records into memory.
The MLP uses float32, eval mode and no_grad with two compute threads. Its final
partial batch can contain one row. Output must have a .csv extension and cannot
overwrite its own input. Existing other output CSVs are replaced when specified.
Invalid input exits with status 2 and a useful field/row message, without writing
a new output file. No model is fitted, no label is required and no metrics are
calculated during inference.

## Checkpoint and reproducibility limits

```bash
python verify_neural.py --data 'data/default of credit card clients.xls' --run results/my-run
python -m unittest discover -s tests -v
```

The verifier uses the saved preprocessor and only reconstructed validation rows;
it compares checkpoint scores/BCE/AP/Brier with the training run. It never scores
the original test partition. CPU inference batching can introduce very small
floating-point differences, so checkpoint/CSV checks use rtol=1e-6, atol=1e-7.

Checkpoints contain selected inference weights, input dimension, best epoch/loss
and settings. Exact training resumption additionally needs optimizer state and
Python/NumPy/PyTorch/data-loader RNG state, which are not saved. Fixed seeds do
not guarantee bitwise reproduction across platforms or library versions. Use
the recorded lock, data checksum, split and settings, and report discrepancies.

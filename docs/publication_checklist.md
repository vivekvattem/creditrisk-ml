# Before publishing CreditRisk ML

The training/inference workflows are locally verified. No repository publication,
workspace Git initialization, external messages or demo occurred in Phase 4.

## Completed and reviewable

- CPU training reproduces the existing exploratory validation metrics.
- Forest and PyTorch CSV inference use paired, checksum-bound preprocessing.
- Strict CSV checks, synthetic examples and automated inference tests are present.
- Original test records are excluded from verification inference; no new test metrics.
- Grouped/ablation/calibration/threshold/error findings and limitations are documented.
- Compact historical evidence and session decisions are in logs.d.
- Aggregate plots copied to docs/figures work without ignored results directories.
- Raw data, local models, predictions and environment files are excluded by .gitignore.
- Verified résumé bullets, short/long explanations and ten interview answers are ready.
- Publication cleanup replaced two personal absolute source paths with relative
  paths, preserving the original evidence under ignored .private/ storage and all
  non-path evidence values unchanged. Common credential/key files are now ignored.
- check_publication.py lists candidate files and checks local artifacts, personal
  home paths and selected token patterns, including tracked files that ignore
  rules alone would not protect. It never prints possible secret values.

## Remaining before public release

Publication continuation (2026-12-02): the owner created the public repository at
https://github.com/vivekvattem/creditrisk-ml. Upload uses the connected GitHub API;
local Git initialization is not required for that upload. The checklist below
also applies to subsequent releases. No source-code license has been selected.

1. Choose a code license as the owner. The dataset's CC BY 4.0 terms are separate
   and do not automatically license the project's source code. Add the chosen
   LICENSE file and retain dataset attribution.
2. If working through local Git, initialize the checkout and use the verified
   repository URL as the remote. Review the staged file list before each push.
3. Run `python check_publication.py --list-files` and manually review the listed
   files. Personal home paths were removed from the public evidence; software
   installation paths, versions and timestamps remain for reproducibility.
   Review any metadata you prefer not to publish. Limited pattern checks are not
   a comprehensive secret scan; never add real credentials to .env.example.
4. Run the documented install/tests on a fresh compatible machine or CI runner.
   Current checks establish local CPU reproduction and installed-lock consistency,
   not a clean-room installation or externally executed CI result.
5. Ensure no raw/customer-level data, model binary, virtual environment or local
   scoring outputs enter the commit. examples/ contains only fictional records;
   docs/figures and logs.d contain aggregate experimental evidence.

## Optional strengthening after packaging

- Multi-seed/grouped-fold uncertainty checks before claiming stable model gains.
- Individual engineered-feature ablations, without hiding mixed current findings.
- Suitable independent temporal/external evaluation if such data can be obtained.
- Demographic-impact and drift analysis before any consequential-use discussion.
- Exact optimizer/RNG resumption if needed for the training learning objective.
- A small educational demo only when requested. It must preserve score/threshold
  caveats and must not become a real lending-decision claim.

Publishing an honest educational benchmark does not require a deployment or a
claim of superior performance. Use docs/interview_preparation.md for supported wording.

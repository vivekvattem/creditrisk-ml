# Synthetic inference example

synthetic_accounts.csv contains three invented records, not UCI customers. It is
only a software example. Its scores do not validate model quality or represent
real account advice. ID is an optional text reference and is never a model input.
Amounts use the same nominal NT-dollar scale as the historical dataset.

All 23 original feature columns are required; their order can vary. The input
must have a single CSV header, with no target or engineered columns. Blank cells
use training-fitted imputation. Arbitrary text, infinities, duplicate headers,
extra/missing fields and malformed rows are rejected. See docs/inference.md for
the exact code rules and limitations. Negative bill amounts are accepted, as in
the original data; synthetic-003 deliberately exercises that case.

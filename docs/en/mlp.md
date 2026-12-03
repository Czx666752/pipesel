# MLP pipeline map

Every candidate dimension set is scored by the same MLP (`d → 256 → 128 → 64 → 32 → 1`).
The rule is simple: **if a number is reported, it exists on disk, and the file that holds it
says where it came from.**

A run is a directory created by `pipesel exp1` / `pipesel all` / `pipesel demo`:

```
runs/20261204-101500_paper/
```

## Stage by stage

| stage | written by | what it proves |
|---|---|---|
| `00_manifest.json` | every command | which code version, which protocol constants, which data file (SHA-256), which command line |
| `01_dataset/` | exp1 / all | how many samples, per diameter and class; per-dimension mean/std/min/max; NaN/Inf counts |
| `02_splits/` | exp1, exp2 | the exact row numbers used for training and testing, per repetition |
| `03_exp1/` | exp1 | every fitted model (`candidates.csv`) and every decision (`order.csv`, `curve.csv`) |
| `04_subsets/` | subsets | the surviving column set at each checkpoint, rebuilt from `order.csv` |
| `05_exp2/` | exp2 | learning curve, per repetition and summarised |
| `06_exp3/` | exp3 | grid results plus `selfcheck.json` |
| `07_verify/` | verify | re-trained rows compared with recorded rows |
| `REPORT.md` | report / all | the whole run as one readable document, with a file inventory |

Each stage directory contains `_about.md` (Chinese and English) listing every file and its
columns. `REPORT.md` ends with an inventory giving every file's size and SHA-256 prefix.

## Column dictionaries

### `03_exp1/candidates.csv`

One row per fitted model.

| column | meaning |
|---|---|
| `step` | elimination step, 0-based |
| `d_before` | number of columns at the start of the step |
| `removed_col` | the column that was left out for this candidate |
| `rep` | repetition index, `0 … reps-1` |
| `seed` | the model seed (7001 for every row, by protocol) |
| `ba`, `tpr`, `tnr`, `acc` | metrics on that repetition's test set |
| `n_train`, `n_test` | row counts |
| `cols_hash` | first 12 hex of SHA-1 over the comma-joined column list |

The full column list of a candidate is **not** stored, because it is a pure function of
`order.csv`: start from all 308 columns, apply the first `step` removals, then leave out
`removed_col`. `cols_hash` lets you confirm the reconstruction is the one that was used.

### `03_exp1/order.csv`

| column | meaning |
|---|---|
| `step`, `d_before` | as above |
| `removed_col`, `removed_name` | the winner of this step |
| `ba_mean`, `ba_sd` | its score, averaged over repetitions |
| `margin` | lead over the runner-up; `0` means the decision was a tie |
| `elapsed_min` | wall clock since the start of the run |
| `cols_hash` | hash of the surviving set *after* the removal |

### `04_subsets/checkpoints.csv`

`d, dims` — the surviving columns at dimension `d`, semicolon separated by name. This is the
only input experiments 2 and 3 use, which is what keeps the three experiments consistent.

### `05_exp2/summary.csv`

`k, n_train, ba_mean, ba_sd, ba_min, ba_max, n_rep`. `n_train = 12·k` because there are six
diameters and two classes.

### `06_exp3/selfcheck.json`

```json
{"threshold": 1e-4, "passed": true, "max_abs_dev": 0.0, "cells": 24}
```

`cells` counts how many (k, rep) pairs of the d=25 column were compared against experiment 2.
A run that did not execute exp2 reports `passed: null` and a `skipped` reason instead of
pretending to have checked.

## Three ways to audit without reading the code

1. **Rebuild a subset.** Take `order.csv`, remove the first `step` columns from the full list,
   then remove `removed_col`. Hash the result and compare with `cols_hash` in
   `candidates.csv`.
2. **Re-train one row.** `pipesel verify --run <id> --samples 20` picks recorded rows,
   re-trains them from the stored column sets and splits, and writes `07_verify/verify.csv`.
   A correct rebuild agrees to within the 6-decimal rounding of the CSVs, so `max |diff|`
   stays below 1e-6 (observed on the demo run: 3.3e-7).
3. **Check the data really was the input.** Hash your `features.npz` and compare with
   `data_sha256` in `00_manifest.json`.

## What is deliberately *not* dumped

* Model weights. They are 400 kB each and reproducible in seconds; shipping them would only
  invite "is this the same model?" questions.
* The prediction vector for every test row. It is one bit per row; the metrics in
  `candidates.csv` are computed from it and `pipesel verify` re-derives them.
* Intermediate tensors. If they matter, the protocol is wrong.

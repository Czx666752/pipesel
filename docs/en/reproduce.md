# Reproducing the three experiments

## 0. Prerequisites

```bash
python -m pip install -r requirements.txt
python -m pip install -e .
python -c "import torch; print(torch.__version__)"
```

CPU-only PyTorch is fine: the model is a four-layer MLP with 600 training rows per fit.
No GPU is used, and none is needed.

## 1. Build the feature table (only if you start from raw waveforms)

```bash
pipesel extract --manifest manifest.csv --out-features data/features.npz --workers 8
```

`manifest.csv`:

```csv
path,y,dia,batch
D:/data/DN20/normal/0001.txt,0,DN20,A
D:/data/DN20/foreign/0001.txt,1,DN20,A
```

Each file is a single-column text file with one waveform. 1200 files take about a minute on
8 workers; the extractor prints the final shape.

If you already have `features.npz`, skip this step and check its schema against
[protocol.md](protocol.md) §2.

## 2. Experiment 1 — backward elimination

```bash
pipesel exp1 --data data/features.npz --reps 3 --nproc 20 --tag paper
```

* Models: `3 × 308 × 309 / 2 = 142,758`.
* Measured: **9–12 h** on a 20-thread laptop with `--nproc 20`. With `--reps 1` it is
  roughly a third, i.e. 3–4 h.
* Cost per step falls as columns disappear, so the second half of the run is much faster
  than the first.
* Crash safety: CSV rows are flushed every step; rerun the same command with `--resume`
  to continue from the last completed step.

## 3. Checkpoint subsets

```bash
pipesel subsets --run runs/<id>
```

Rebuilds `04_subsets/checkpoints.csv` and `04_subsets/peak25.csv` from `order.csv` alone.
Seconds.

The checkpoint ladder is fixed by the protocol:

```
305, 280, 250, 220, 200, 180, 150, 120, 100, 80, 60, 50, 45, 40, 30, 25, 20, 15, 10, 8, 6, 5, 4, 3, 2, 1
```

It is defined for the 308-dimension pool. A run with a different column count (e.g. the
demo, or `--allow-any-dim`) produces no checkpoints; the command logs how many it skipped
rather than pretending they exist.

## 4. Experiment 2 — learning curve

```bash
pipesel exp2 --run runs/<id> --nproc 20
```

* Models: `50 k-levels × reps` (`150` for 3 reps).
* Measured: about a minute.

Experiment 2 needs `04_subsets/peak25.csv`, i.e. experiment 1 must have reached `d = 25`.
If you want a different subset, write your own `peak25.csv` with columns `order,idx0,name`
and point the command at that run directory.

## 5. Experiment 3 — grid

```bash
pipesel exp3 --run runs/<id> --nproc 20
```

* Models: `6 × 8 × reps` (`144` for 3 reps).
* Measured: about a minute.
* The command exits with code 2 if the d=25 column does not reproduce experiment 2 within
  `1e-4`. A non-zero exit is a real failure, not a warning.

## 6. Verification

```bash
pipesel verify --run runs/<id> --samples 20
```

Samples recorded rows from experiments 1 and 3, re-trains them, and writes
`07_verify/verify.csv` with a `diff` column. The only expected difference is the 6-decimal
rounding of the CSVs; `max |diff|` must stay below 1e-6.

## 7. Report

```bash
pipesel report --run runs/<id>
```

Writes `REPORT.md`: data in, elimination summary, checkpoints, learning curve, grid,
self-check, and a complete file inventory with SHA-256 prefixes.

## Quick smoke test (numbers are *not* comparable)

```bash
pipesel exp1 --data data/features.npz --reps 1 --nproc 4 --stop-after 3 \
             --epochs 50 --tag smoke
```

This exists to prove the plumbing, not to produce results. `--epochs 50` alone changes every
BA value; `--stop-after 3` cannot reach the d=25 checkpoint, so `pipesel subsets` will report
that the deeper checkpoints were skipped.

## Hardware notes

| resource | need |
|---|---|
| CPU | 1 core works; `--nproc` = number of physical cores is the sweet spot |
| RAM | < 1 GB for the whole pipeline (the matrix is 1200 × 308 ≈ 1.4 MB) |
| disk | ~15 MB for a 3-rep experiment 1 (mostly `candidates.csv`) |
| GPU | not used |

Do not set `--nproc` far above the physical core count: the fits are small and
hyper-threading mostly adds cache pressure.

## Troubleshooting

| symptom | cause | fix |
|---|---|---|
| `after dropping (...) the matrix has N columns, the protocol expects 308` | your table has a different candidate pool | `--allow-any-dim` if intentional, otherwise rebuild the features |
| `not enough samples per diameter` | fewer than 100 normal or 100 foreign for some diameter | add data, or lower `n_test_per_dia_class` in `config.py` **and say so in the paper** |
| `checkpoint d=25 missing` | experiment 1 was stopped early | rerun exp1 to completion, or supply your own `peak25.csv` |
| `self-check FAILED` | experiment 2 and 3 used different columns or splits | check `05_exp2/columns.csv` and `06_exp3/columns.csv` |
| `verify` shows non-zero diff | code changed after the run, or torch version changed numerically | rerun the experiment; do not mix runs from different versions |
| very slow with high `--nproc` | memory-bandwidth saturation and all-core clock drop | halve `--nproc` and compare models/s in the log |

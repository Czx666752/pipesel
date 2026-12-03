# pipesel

**MLP-based feature-dimension selection for acoustic foreign-object detection in pipes.**
中文说明见 [README.zh-CN.md](README.zh-CN.md).

`pipesel` packages one complete study into a runnable tool: a candidate feature pool of
308 dimensions, a sequential backward-selection procedure, and two follow-up experiments
that decide *how many dimensions* and *how many training samples* are actually needed.
Every stage writes its own auditable artifacts — no result exists only inside the code.

> **No research data is included in this repository.** The measurement data are not
> redistributable. `pipesel demo` synthesises a small fake dataset with the same schema so
> that the whole pipeline can be exercised without any data at all.

---

## 1. What the software does

```
raw waveform ──► feature pool (310 candidates) ──► 308 dimensions after protocol drop
                                                        │
                        ┌───────────────────────────────┼───────────────────────────────┐
                        ▼                               ▼                               ▼
              Experiment 1 (exp1)              Experiment 2 (exp2)             Experiment 3 (exp3)
              308 → 1 backward                  learning curve on the           6 dimensions × 8
              elimination, one model            d=25 peak subset,               training sizes,
              per candidate per rep             k = 50 … 1                      self-checked against exp2
                        │                               ▲                               ▲
                        └──► checkpoint subsets ────────┴───────────────────────────────┘
```

| Experiment | Question it answers | Models (3 reps) |
|---|---|---|
| **exp1** | Which dimensions survive when each is judged by what the model loses without it? | 142,758 |
| **exp2** | With the d=25 subset fixed, how does balanced accuracy decay as training data shrink? | 150 |
| **exp3** | Is it better to spend on dimensions or on samples? (6 × 8 grid) | 144 |

The three experiments share one protocol. exp3 re-runs the d=25 column of exp2 and the
software **fails loudly** if the two disagree by more than `1e-4`.

## 2. Install

```bash
python -m pip install -r requirements.txt
python -m pip install -e .
```

Python ≥ 3.9, NumPy, SciPy, PyTorch (CPU is enough; the models are tiny).

## 3. Quickstart — no data needed

```bash
pipesel demo --out runs --nproc 4
```

This creates a synthetic 1200 × 48 dataset, runs all three experiments at demo scale
(about a hundred models), verifies a sample of them, and writes `runs/<timestamp>_demo/REPORT.md`.

Read the artifacts in this order:

```
runs/<id>/00_manifest.json          what was run, with which versions, on which data (SHA-256)
runs/<id>/01_dataset/                sample counts, per-dimension statistics  ← "data in"
runs/<id>/02_splits/                 exact train/test row indices per repetition
runs/<id>/03_exp1/candidates.csv     one row per fitted model, with its BA/TPR/TNR
runs/<id>/03_exp1/order.csv          the elimination decisions
runs/<id>/04_subsets/                checkpoint column sets reconstructed from order.csv
runs/<id>/05_exp2/                   learning curve
runs/<id>/06_exp3/                   grid + selfcheck.json
runs/<id>/07_verify/verify.csv       re-trained rows vs recorded rows
```

Every stage directory also contains `_about.md`, bilingual, describing each file and its
columns.

## 4. Quickstart — your own data

```bash
# 1) features.npz with keys X, y, dia, names   (schema below)
pipesel exp1    --data data/features.npz --reps 3 --nproc 20 --tag paper
pipesel subsets --run runs/<id>
pipesel exp2    --run runs/<id> --nproc 20
pipesel exp3    --run runs/<id> --nproc 20
pipesel verify  --run runs/<id> --samples 10
pipesel report  --run runs/<id>
```

or all of it in one go:

```bash
pipesel all --data data/features.npz --reps 3 --nproc 20 --verify-samples 10
```

### Data schema

`features.npz`

| key | shape | meaning |
|---|---|---|
| `X` | `(N, 308)` float | one row per measurement, columns in the order of `dims/dims_1500hz_308.csv` |
| `y` | `(N,)` int | 0 = normal, 1 = foreign object |
| `dia` | `(N,)` str | one of `DN20 DN25 DN32 DN40 DN50 DN63` |
| `names` | `(308,)` str | dimension names, must match the dims table |

Minimum per diameter: 100 normal + 100 foreign (the protocol reserves 50 + 50 for the
test set and needs 50 + 50 left for the k=50 training cell).

### Building `features.npz` from raw files

```bash
pipesel extract --manifest manifest.csv --out-features data/features.npz --workers 8
```

`manifest.csv` has four columns: `path,y,dia,batch`. Each `path` points to a
single-column text file containing one waveform. The extractor implements the documented
band grid (84 spectral bands up to Nyquist, 60 envelope bands) and stores the protocol
numbers inside the npz `meta` key.

## 5. Every step leaves a file

Reviewers should be able to check any number without reading the code. Therefore:

1. **Data in is fingerprinted.** `00_manifest.json` carries the SHA-256 of the input file;
   `01_dataset/dataset_report.json` carries sample counts per diameter and class.
2. **Splits are explicit.** Train/test membership is written as row indices, not as a seed
   the reader has to trust.
3. **Every fitted model is a row.** `03_exp1/candidates.csv` contains 3 × 47,586 rows for a
   full 3-rep run: step, removed column, repetition, seed, BA, TPR, TNR, accuracy.
4. **Derived artifacts are reconstructible.** Checkpoint subsets are rebuilt from
   `order.csv` alone, and `cols_hash` lets a reader confirm they rebuilt the same set.
5. **Results are re-runnable.** `pipesel verify` samples recorded rows, re-trains them from
   the stored columns and splits, and reports `max |diff|`. A correct build agrees to within
   the 1e-6 rounding of the CSVs (observed: ≤ 5e-7).
6. **Experiments cross-check each other.** exp3's d=25 column must equal exp2's curve;
   `06_exp3/selfcheck.json` records the maximum deviation.

## 6. Dimension table

`dims/` holds the answer to "which dimensions?" — and nothing else:

| file | content |
|---|---|
| `dims_1500hz_308.csv` | the 308 dimensions: 0-based index, 1-based index, name, group, band edges |
| `bands_spec_84.csv` | 84 spectral bands, 5 Hz → 1500 Hz, with widths |
| `bands_env_60.csv` | 60 envelope bands, 0.5 Hz → 60 Hz |
| `index_map_306_to_308.csv` | positional mapping from the earlier 306-dim table |

Regenerate them at any time with `pipesel dims --out dims` — they are a pure function of
the protocol constants, so they cannot drift from the code.

## 7. Repository layout

```
src/pipesel/        config, mlp_pipeline, dataset, features, splits, model, runner,
                    exp1_greedy, exp2_learncurve, exp3_grid, subsets, verify, report, cli
dims/               308-dimension table and band tables  (no data)
docs/en, docs/zh/   protocol, MLP pipeline map, reproduction guide
tests/              smoke tests (no data required)
```

## 8. What is *not* here

* No measurement data, no waveforms, no `features.npz` — see `.gitignore`, which blocks
  `data/`, `*.npz`, `*.wav`, `runs/`.
* No trained weights: every model is trained from scratch in a few seconds, so weights
  would be noise.
* No figures from the paper: they are regenerated from the CSVs in `runs/`.

## 9. License

MIT. See [LICENSE](LICENSE).

# -*- coding: utf-8 -*-
"""Experiment 2 — learning curve on a fixed column subset.

Fixed: column subset (default the d=25 peak subset), test set (600 rows).
Varied: k, the number of normal (and, separately, foreign) training samples per
diameter, from 50 down to 1.

Training rows are drawn from the pool that the test set did not use, with
``RandomState(10000 + 1000*rep + k)`` so every (rep, k) cell is reproducible
without storing the indices.
"""
from __future__ import annotations

import csv
import os

from .config import PROTOCOL, Protocol
from .runner import run_jobs
from .splits import sample_train, split_exp23
from .mlp_pipeline import stage_dir, write_csv


def read_peak_cols(run_dir, names):
    p = os.path.join(run_dir, "04_subsets", "peak25.csv")
    if not os.path.isfile(p):
        raise FileNotFoundError(f"missing {p}; run `pipesel subsets` first")
    idx = {n: i for i, n in enumerate(names)}
    cols = []
    with open(p, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            cols.append(idx[r["name"]])
    return sorted(cols)


def _dump_split(d2, dia, y, te, rep: int):
    path = d2 / f"split_exp23_rep{rep}.csv"
    if path.exists():
        return
    rows = [[int(i), "test", int(y[i]), str(dia[i])] for i in te]
    write_csv(path, ["row", "role", "label", "dia"], rows)


def run(run_dir, X, y, dia, di, names, proto: Protocol = PROTOCOL, *,
        reps: int = 3, nproc: int = 1, ks=None, cols=None, log=print):
    d5 = stage_dir(run_dir, "05_exp2")
    d2 = stage_dir(run_dir, "02_splits")

    if cols is None:
        cols = read_peak_cols(run_dir, names)
    cols = sorted(cols)
    ks = list(ks) if ks is not None else list(proto.exp2_ks)

    write_csv(d5 / "columns.csv", ["order", "idx0", "name"],
              [[i, j, names[j]] for i, j in enumerate(cols, 1)])

    jobs = []
    for rep in range(reps):
        te, pool = split_exp23(dia, y, rep, proto)
        _dump_split(d2, dia, y, te, rep)
        for k in ks:
            tr = sample_train(pool, k, rep, proto)
            jobs.append((cols, tr, te, (k, rep)))

    out = run_jobs(jobs, X, y, dia, di, proto, nproc, log,
                   label=f"exp2 ({len(cols)} dims, {len(ks)} k-levels): ")

    per = {}
    rows = []
    for (tag, res) in out:
        k, rep = tag
        per.setdefault(k, []).append(res["ba"])
        rows.append([k, 12 * k, rep, round(res["ba"], 6), round(res["tpr"], 6),
                     round(res["tnr"], 6), round(res["acc"], 6),
                     proto.split_seed_exp23 + rep, proto.sample_seed_exp23 + rep * 1000 + k])
    rows.sort(key=lambda r: (r[0], r[2]))
    write_csv(d5 / "per_rep.csv",
              ["k", "n_train", "rep", "ba", "tpr", "tnr", "acc", "seed_split", "seed_sample"],
              rows)

    import numpy as np
    summary = []
    for k in ks:
        v = np.asarray(per[k], dtype=float)
        sd = float(v.std(ddof=1)) if len(v) > 1 else 0.0
        summary.append([k, 12 * k, round(float(v.mean()), 6), round(sd, 6),
                        round(float(v.min()), 6), round(float(v.max()), 6), len(v)])
    write_csv(d5 / "summary.csv",
              ["k", "n_train", "ba_mean", "ba_sd", "ba_min", "ba_max", "n_rep"], summary)

    for r in summary:
        log(f"  k={r[0]:3d}  n_train={r[1]:4d}  BA {r[2] * 100:6.2f}% ± {r[3] * 100:.2f}")
    return {"summary": summary, "cols": cols}

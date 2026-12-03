# -*- coding: utf-8 -*-
"""Independent re-verification.

Picks rows that are already recorded on disk, re-trains those exact models from
the recorded column set and split, and reports the difference. Because the seed
is fixed per model, a correct build reproduces the recorded BA up to the
6-decimal rounding of the CSVs; anything above 1e-6 means the code no longer
matches the artifacts.

This is the cheapest answer to "how do I know the CSV was not typed in by hand".
"""
from __future__ import annotations

import csv
import json
import os

import numpy as np

from .config import PROTOCOL, Protocol
from .runner import di_of, run_jobs
from .splits import sample_train, split_exp1, split_exp23
from .mlp_pipeline import stage_dir, write_csv


def _read(p):
    with open(p, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def _n_dim(run_dir) -> int:
    p = os.path.join(run_dir, "01_dataset", "dataset_report.json")
    if not os.path.isfile(p):
        raise FileNotFoundError(p)
    return int(json.load(open(p, encoding="utf-8"))["n_dims"])


def _n_reps(run_dir) -> int:
    """How many repetitions did the recorded run use?

    The split files are the authority: one file per repetition is written before
    the first model is fitted. The manifest is only a fallback, because a run
    created by a caller that forgot to record `reps` must not be silently
    re-verified with a different repetition count.
    """
    d2 = os.path.join(run_dir, "02_splits")
    if os.path.isdir(d2):
        n = len([f for f in os.listdir(d2)
                 if f.startswith("split_exp1_rep") and f.endswith(".csv")])
        if n:
            return n
    p = os.path.join(run_dir, "00_manifest.json")
    if os.path.isfile(p):
        v = json.load(open(p, encoding="utf-8")).get("reps")
        if v:
            return int(v)
    return 1


def _cols_for_d(run_dir, d):
    cols = [int(r["idx0"]) for r in _read(os.path.join(run_dir, "06_exp3", "columns.csv"))
            if int(r["d"]) == d]
    return sorted(cols)


def run(run_dir, X, y, dia, di=None, proto: Protocol = PROTOCOL, *,
        nproc: int = 1, samples: int = 10, seed: int = 0, log=print):
    if di is None:
        di = di_of(dia, proto)
    d7 = stage_dir(run_dir, "07_verify")
    rng = np.random.RandomState(seed)

    jobs, gid, groups = [], [], []

    # ---------- experiment 1: sample steps, re-run every repetition ----------
    order_path = os.path.join(run_dir, "03_exp1", "order.csv")
    if os.path.isfile(order_path):
        order = _read(order_path)
        n_dim = _n_dim(run_dir)
        reps = _n_reps(run_dir)
        splits = [split_exp1(dia, y, r, proto) for r in range(reps)]
        picks = set(rng.choice(len(order), size=min(samples, len(order)),
                               replace=False).tolist())
        S = list(range(n_dim))
        for step, row in enumerate(order):
            if step in picks:
                removed = int(row["removed_col"])
                cols = [c for c in S if c != removed]
                k = len(groups)
                groups.append(("exp1", f"step={step}", float(row["ba_mean"])))
                for r, (tr, te) in enumerate(splits):
                    jobs.append((cols, tr, te, None))
                    gid.append(k)
            S.remove(int(row["removed_col"]))

    # ---------- experiment 3: sample recorded cells ----------
    p3 = os.path.join(run_dir, "06_exp3", "per_rep.csv")
    if os.path.isfile(p3):
        rows = _read(p3)
        picks = rng.choice(len(rows), size=min(samples, len(rows)), replace=False)
        cache = {}
        for i in picks:
            row = rows[int(i)]
            d, kk, rep = int(row["d"]), int(row["k"]), int(row["rep"])
            cols = _cols_for_d(run_dir, d)
            if rep not in cache:
                cache[rep] = split_exp23(dia, y, rep, proto)
            te, pool = cache[rep]
            tr = sample_train(pool, kk, rep, proto)
            groups.append(("exp3", f"d={d},k={kk},rep={rep}", float(row["ba"])))
            jobs.append((cols, tr, te, None))
            gid.append(len(groups) - 1)

    if not jobs:
        log("  nothing to verify (run exp1 or exp3 first)")
        return []

    res = run_jobs(jobs, X, y, dia, di, proto, nproc, log, label="verify: ")
    buckets = {}
    for (_, metrics), g in zip(res, gid):
        buckets.setdefault(g, []).append(metrics["ba"])

    out = []
    for g, (source, key, recorded) in enumerate(groups):
        val = float(np.mean(buckets[g]))
        out.append([source, key, round(recorded, 6), round(val, 6), round(val - recorded, 9)])
    write_csv(d7 / "verify.csv", ["source", "key", "recorded", "rerun", "diff"], out)

    worst = max((abs(r[4]) for r in out), default=0.0)
    log(f"  verified {len(out)} groups ({len(jobs)} models), "
        f"max |diff| = {worst:.2e} -> {'OK' if worst < 1e-6 else 'MISMATCH'}")
    return out

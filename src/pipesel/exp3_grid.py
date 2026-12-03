# -*- coding: utf-8 -*-
"""Experiment 3 — the 6 x 8 grid (dimensions x training size).

Dimensions {5, 8, 10, 15, 20, 25} come from the exp-1 checkpoints; sample sizes
{50, 40, 30, 25, 20, 15, 10, 5} per diameter per class.

The d=25 column must reproduce experiment 2 cell by cell. That self-check is
the cheapest way for a reviewer to confirm the two experiments share one
protocol: if the code drifted, this fails before anything is published.
"""
from __future__ import annotations

import csv
import os

import numpy as np

from .config import PROTOCOL, Protocol
from .runner import run_jobs
from .splits import sample_train, split_exp23
from .mlp_pipeline import stage_dir, write_csv, write_json

TOL = 1e-4


def read_checkpoint_dims(run_dir, names, dims):
    p = os.path.join(run_dir, "04_subsets", "checkpoints.csv")
    if not os.path.isfile(p):
        raise FileNotFoundError(f"missing {p}; run `pipesel subsets` first")
    idx = {n: i for i, n in enumerate(names)}
    table = {}
    with open(p, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            table[int(r["d"])] = [idx[n] for n in r["dims"].split(";")]
    out = {}
    for d in dims:
        if d not in table:
            raise KeyError(f"checkpoint d={d} missing from {p}")
        if len(table[d]) != d:
            raise ValueError(f"checkpoint d={d} lists {len(table[d])} columns")
        out[d] = sorted(table[d])
    return out


def run(run_dir, X, y, dia, di, names, proto: Protocol = PROTOCOL, *,
        reps: int = 3, nproc: int = 1, dims_map=None, ks=None, log=print):
    d6 = stage_dir(run_dir, "06_exp3")
    d2 = stage_dir(run_dir, "02_splits")

    if dims_map is None:
        dims_map = read_checkpoint_dims(run_dir, names, proto.exp3_dims)
    ks = list(ks) if ks is not None else list(proto.exp3_ks)

    rows_cols = []
    for d in sorted(dims_map):
        for i, j in enumerate(sorted(dims_map[d]), 1):
            rows_cols.append([d, i, j, names[j]])
    write_csv(d6 / "columns.csv", ["d", "order", "idx0", "name"], rows_cols)

    jobs = []
    for rep in range(reps):
        te, pool = split_exp23(dia, y, rep, proto)
        for k in ks:
            tr = sample_train(pool, k, rep, proto)
            for d in sorted(dims_map):
                jobs.append((dims_map[d], tr, te, (d, k, rep)))

    out = run_jobs(jobs, X, y, dia, di, proto, nproc, log,
                   label=f"exp3 ({len(dims_map)} dims x {len(ks)} k): ")

    per = {}
    rows = []
    for (tag, res) in out:
        d, k, rep = tag
        per.setdefault((d, k), []).append(res["ba"])
        rows.append([d, k, 12 * k, rep, round(res["ba"], 6), round(res["tpr"], 6),
                     round(res["tnr"], 6), round(res["acc"], 6)])
    rows.sort(key=lambda r: (r[0], -r[1], r[3]))
    write_csv(d6 / "per_rep.csv",
              ["d", "k", "n_train", "rep", "ba", "tpr", "tnr", "acc"], rows)

    summary = []
    for d in sorted(dims_map):
        for k in ks:
            v = np.asarray(per[(d, k)], dtype=float)
            sd = float(v.std(ddof=1)) if len(v) > 1 else 0.0
            summary.append([d, k, 12 * k, round(float(v.mean()), 6), round(sd, 6),
                            round(float(v.min()), 6), round(float(v.max()), 6)])
    write_csv(d6 / "summary.csv",
              ["d", "k", "n_train", "ba_mean", "ba_sd", "ba_min", "ba_max"], summary)

    log("\n  BA(%) matrix  rows = dims, cols = k")
    log("    d\\k " + "".join(f"{k:8d}" for k in ks))
    for d in sorted(dims_map):
        log(f"  {d:4d}  " + "".join(
            f"{np.mean(per[(d, k)]) * 100:8.2f}" for k in ks))

    # ---------------- self-check against experiment 2 ----------------
    check = {"threshold": TOL, "passed": None, "max_abs_dev": None, "cells": 0}
    exp2_csv = os.path.join(run_dir, "05_exp2", "per_rep.csv")
    if os.path.isfile(exp2_csv):
        ref = {}
        with open(exp2_csv, encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                ref[(int(r["k"]), int(r["rep"]))] = float(r["ba"])
        worst, cells = 0.0, 0
        if 25 in dims_map:
            for r in rows:
                d, k, rep, ba = r[0], r[1], r[3], r[4]
                if d == 25 and (k, rep) in ref:
                    worst = max(worst, abs(ba - ref[(k, rep)]))
                    cells += 1
        check["max_abs_dev"] = worst
        check["cells"] = cells
        check["passed"] = bool(cells > 0 and worst < TOL)
        log(f"\n  self-check vs exp2 (d=25, {cells} cells): max |dev| = {worst:.2e} "
            f"-> {'OK' if check['passed'] else 'MISMATCH'}")
    else:
        check["skipped"] = "exp2/per_rep.csv not found"
        log("\n  self-check skipped: experiment 2 has not been run in this folder")

    write_json(d6 / "selfcheck.json", check)
    return {"summary": summary, "selfcheck": check}

# -*- coding: utf-8 -*-
"""Experiment 1 — sequential backward selection (SBS) from D dimensions to 1.

Each step fits one model per surviving column with that column removed, averages
the balanced accuracy over the requested repetitions, and permanently removes
the winner. Ties are broken by column order (the lowest index wins), which is
recorded as ``margin = 0`` in order.csv so a reviewer can see how often the
decision was arbitrary.

Every fitted MLP lands in ``03_exp1/candidates.csv``: one row per candidate, per
repetition, with the columns used and the resulting BA/TPR/TNR/ACC.
"""
from __future__ import annotations

import csv
import hashlib
import os
import time

import numpy as np

from .config import PROTOCOL, Protocol
from .runner import run_jobs
from .splits import split_exp1
from .mlp_pipeline import CsvAppender, stage_dir, write_csv


def cols_hash(cols) -> str:
    s = ",".join(str(c) for c in cols)
    return hashlib.sha1(s.encode()).hexdigest()[:12]


def rebuild(n_dim: int, removed):
    S = list(range(n_dim))
    for j in removed:
        if j in S:
            S.remove(j)
    return S


def read_order(path):
    rows = []
    if os.path.isfile(path):
        with open(path, encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                rows.append(r)
    return rows


def run(run_dir, X, y, dia, di, names, proto: Protocol = PROTOCOL, *,
        reps: int = 3, nproc: int = 1, dmin: int = 1, stop_after: int = 0,
        resume: bool = False, dump_candidates: bool = True, log=print):
    d3 = stage_dir(run_dir, "03_exp1")

    order_csv = d3 / "order.csv"
    cand_csv = d3 / "candidates.csv"
    curve_csv = d3 / "curve.csv"

    n_dim = len(names)
    prev = read_order(order_csv) if resume else []
    S = rebuild(n_dim, [int(r["removed_col"]) for r in prev])
    step = len(prev)

    splits = {r: split_exp1(dia, y, r, proto) for r in range(reps)}

    # dump the exact splits once, so the training rows are auditable
    d2 = stage_dir(run_dir, "02_splits")
    if not resume:
        for r in range(reps):
            tr, te = splits[r]
            rows = [[int(i), "train", int(y[i]), str(dia[i])] for i in tr]
            rows += [[int(i), "test", int(y[i]), str(dia[i])] for i in te]
            write_csv(d2 / f"split_exp1_rep{r}.csv", ["row", "role", "label", "dia"], rows)
        write_csv(d3 / "order.csv",
                  ["step", "d_before", "removed_col", "removed_name", "ba_mean",
                   "ba_sd", "margin", "elapsed_min", "cols_hash"], [])
        write_csv(curve_csv, ["step", "d_after", "removed_name", "ba", "sd"], [])
        if dump_candidates:
            write_csv(cand_csv,
                      ["step", "d_before", "removed_col", "rep", "seed", "ba", "tpr",
                       "tnr", "acc", "n_train", "n_test", "cols_hash"], [])
    else:
        log(f"resume: {step} steps already done, {len(S)} columns left")

    fo = CsvAppender(order_csv, ["step", "d_before", "removed_col", "removed_name",
                                 "ba_mean", "ba_sd", "margin", "elapsed_min", "cols_hash"])
    fc = CsvAppender(curve_csv, ["step", "d_after", "removed_name", "ba", "sd"])
    fk = CsvAppender(cand_csv, ["step", "d_before", "removed_col", "rep", "seed", "ba",
                                "tpr", "tnr", "acc", "n_train", "n_test", "cols_hash"]) \
        if dump_candidates else None

    t0 = time.time()
    try:
        while len(S) > dmin:
            if stop_after and step >= stop_after:
                log(f"stop_after={stop_after} reached, stopping")
                break
            d_before = len(S)
            t_step = time.time()

            jobs, meta = [], []
            for j in S:
                cols = [c for c in S if c != j]
                h = cols_hash(cols)
                for r in range(reps):
                    tr, te = splits[r]
                    jobs.append((cols, tr, te, (j, r)))
                    meta.append((j, r, len(tr), len(te), h))

            out = run_jobs(jobs, X, y, dia, di, proto, nproc, log,
                           label=f"step {step} (d={d_before}): ")

            per = {}
            for (tag, res) in out:
                j, r = tag
                per.setdefault(j, []).append(res["ba"])
                if fk:
                    fk.write([step, d_before, j, r, proto.seed_model,
                              round(res["ba"], 6), round(res["tpr"], 6),
                              round(res["tnr"], 6), round(res["acc"], 6),
                              res["n_train"], res["n_test"],
                              cols_hash([c for c in S if c != j])])

            stats = {j: (float(np.mean(per[j])),
                         float(np.std(per[j], ddof=1)) if len(per[j]) > 1 else 0.0)
                     for j in S}
            best_j, best_ba = None, -1.0
            for j in S:                      # strict '>' keeps the lowest index on ties
                if stats[j][0] > best_ba:
                    best_j, best_ba = j, stats[j][0]
            second = max([stats[j][0] for j in S if j != best_j], default=float("nan"))
            margin = best_ba - second if not np.isnan(second) else float("nan")

            fo.write([step, d_before, best_j, names[best_j], round(best_ba, 6),
                      round(stats[best_j][1], 6),
                      "" if np.isnan(margin) else round(margin, 6),
                      round((time.time() - t0) / 60, 2), cols_hash(S)])
            fc.write([step, d_before - 1, names[best_j], round(best_ba, 6),
                      round(stats[best_j][1], 6)])

            el = time.time() - t0
            done_steps = step + 1
            log(f"[{step:3d}] {d_before:3d}->{d_before - 1:3d}  removed {names[best_j]:<14s} "
                f"BA {best_ba * 100:6.2f}%  margin {0 if np.isnan(margin) else margin:.3f}  "
                f"{time.time() - t_step:.0f}s  total {el / 60:.1f} min")

            S.remove(best_j)
            step = done_steps
    finally:
        fo.close()
        fc.close()
        if fk:
            fk.close()

    log(f"exp1 done: {step} steps, {len(S)} columns left, {(time.time() - t0) / 60:.1f} min")
    return {"steps": step, "left": len(S), "survivors": S,
            "minutes": (time.time() - t0) / 60.0}

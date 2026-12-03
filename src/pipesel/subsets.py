# -*- coding: utf-8 -*-
"""Reconstruct the surviving column set at every checkpoint from order.csv.

Experiments 2 and 3 never re-run selection: they read their columns here, which
is what makes the three experiments mutually consistent.

Outputs
  04_subsets/checkpoints.csv   d, dims (semicolon separated names), cols_hash
  04_subsets/peak25.csv        the d=25 subset, one row per column
"""
from __future__ import annotations

import csv
import os

import numpy as np

from .config import PROTOCOL, Protocol
from .mlp_pipeline import stage_dir, write_csv


def read_order(path):
    if not os.path.isfile(path):
        raise FileNotFoundError(f"missing {path}; run exp1 first")
    with open(path, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def make_subsets(run_dir, names, proto: Protocol = PROTOCOL, log=print):
    d3 = stage_dir(run_dir, "03_exp1")
    d4 = stage_dir(run_dir, "04_subsets")
    rows = read_order(d3 / "order.csv")

    n_dim = len(names)
    S = list(range(n_dim))
    survivors = {n_dim: list(S)}
    for r in rows:
        S.remove(int(r["removed_col"]))
        survivors[len(S)] = list(S)

    out, skipped = [], []
    for d in proto.exp1_checkpoints:
        if d in survivors:
            out.append([d, ";".join(names[j] for j in survivors[d])])
        else:
            skipped.append(d)
    write_csv(d4 / "checkpoints.csv", ["d", "dims"], out)

    peak = []
    if 25 in survivors:
        for i, j in enumerate(sorted(survivors[25]), 1):
            peak.append([i, j, names[j]])
    else:
        log("  warning: d=25 not reached, peak subset is empty")
    write_csv(d4 / "peak25.csv", ["order", "idx0", "name"], peak)

    curve_csv = d3 / "curve.csv"
    if os.path.isfile(curve_csv):
        with open(curve_csv, encoding="utf-8-sig") as f:
            cur = list(csv.DictReader(f))
        if cur:
            ba = [float(c["ba"]) for c in cur]
            k = int(np.argmax(ba))
            log(f"  curve peak: {ba[k] * 100:.2f}% at d_after={cur[k]['d_after']}")
    log(f"  wrote {len(out)} checkpoints, {len(peak)} peak columns"
        + (f" (skipped {len(skipped)} not reached: d={skipped[0]}..{skipped[-1]})"
           if skipped else ""))
    return {"checkpoints": len(out), "peak25": len(peak), "skipped": skipped}

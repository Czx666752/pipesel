# -*- coding: utf-8 -*-
"""End-to-end demo on synthetic data — no research data required.

The real dataset cannot be published, so this module synthesises a small,
clearly-labelled fake dataset with the same schema and runs the whole pipeline
on it. The point is not the accuracy (it is fake data) but that every stage
produces its per-step artifacts and that the exp-2 / exp-3 self-check passes.

Run:  pipesel demo
"""
from __future__ import annotations

import os
from dataclasses import replace

import numpy as np

from . import exp1_greedy, exp2_learncurve, exp3_grid, subsets, verify
from .config import PROTOCOL
from .dataset import check_balance, dataset_report, dim_stats_rows
from .runner import di_of
from .mlp_pipeline import new_run, stage_dir, write_csv, write_json, write_manifest

N_PER_CLASS = 100
N_DIM = 48
INFORMATIVE = [2, 4, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25,
               26, 28, 30, 32, 34, 36, 38, 40, 41, 43, 44, 46]


def make_demo_data(path: str, seed: int = 12345, n_per_class: int = N_PER_CLASS,
                   n_dim: int = N_DIM, log=print):
    rng = np.random.RandomState(seed)
    dias = list(PROTOCOL.diameters)
    # per-diameter baseline: what the delta variant is supposed to remove
    base = rng.normal(0, 1.0, size=(len(dias), n_dim))
    rows, y, dia = [], [], []
    for i, d in enumerate(dias):
        amp = 0.9 + 0.22 * i                       # deeper pipe -> weaker signal
        for cls in (0, 1):
            for _ in range(n_per_class):
                x = base[i] + rng.normal(0, 1.0, size=n_dim)
                if cls == 1:
                    for j in INFORMATIVE:
                        x[j] += amp * (1.0 + 0.15 * ((j // 7) % 3))
                rows.append(x)
                y.append(cls)
                dia.append(d)
    X = np.asarray(rows, dtype=np.float64)
    y = np.asarray(y, dtype=int)
    dia = np.asarray(dia)
    names = [f"demo_{i:03d}" for i in range(n_dim)]

    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    np.savez_compressed(path, X=X, y=y, dia=dia, names=np.array(names),
                        batch=np.array([""] * len(y)))
    log(f"demo data: {X.shape[0]} x {X.shape[1]} -> {path}")
    return X, y, dia, names


def run_demo(out_root: str = "runs", nproc: int = 1, log=print):
    proto = replace(PROTOCOL, n_dims=0)
    data_path = os.path.join(out_root, "_demo", "features.npz")
    X, y, dia, names = make_demo_data(data_path, log=log)

    run = new_run(out_root, "demo")
    write_manifest(run, tag="demo", argv=["pipesel", "demo"], protocol=proto.to_dict(),
                   data_path=data_path,
                   extra={"synthetic": True, "nproc": nproc, "reps": 1})

    d1 = stage_dir(run, "01_dataset")
    write_json(d1 / "dataset_report.json", dataset_report(X, y, dia, names, proto))
    write_csv(d1 / "dim_stats.csv",
              ["idx", "name", "mean", "std", "min", "max", "n_nan"],
              dim_stats_rows(X, names))
    check_balance(y, dia, proto)

    di = di_of(dia, proto)
    cols = INFORMATIVE[:25] if len(INFORMATIVE) >= 25 else INFORMATIVE

    log("\n[1/4] experiment 1 (2 steps only, demo scale)")
    exp1_greedy.run(run, X, y, dia, di, names, proto, reps=1, nproc=nproc,
                    dmin=len(names) - 2, stop_after=2, log=log)

    log("\n[2/4] subsets")
    subsets.make_subsets(run, names, proto, log=log)

    log("\n[3/4] experiment 2 (2 k-levels)")
    exp2_learncurve.run(run, X, y, dia, di, names, proto, reps=1, nproc=nproc,
                        ks=[20, 5], cols=cols, log=log)

    log("\n[4/4] experiment 3 (3 dims x 2 k-levels)")
    dims_map = {8: sorted(cols)[:8], 20: sorted(cols)[:20], 25: sorted(cols)[:25]}
    exp3_grid.run(run, X, y, dia, di, names, proto, reps=1, nproc=nproc,
                  dims_map=dims_map, ks=[20, 5], log=log)
    verify.run(run, X, y, dia, di, nproc=nproc, samples=3, log=log)

    from . import report
    report.build(run)
    log(f"\ndemo finished: {run}")
    return run

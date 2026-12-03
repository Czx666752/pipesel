# -*- coding: utf-8 -*-
"""Dataset loading, validation and the white-box health report.

Accepted input: an ``.npz`` file with the four keys

    X      (N, D) float      one row per measurement
    y      (N,)   int        0 = normal, 1 = foreign object
    dia    (N,)   str        one of DN20 / DN25 / DN32 / DN40 / DN50 / DN63
    names  (D,)   str        dimension names, see dims/dims_1500hz_308.csv

No data ships with this repository. Reviewers point ``--data`` at their own
file; ``pipesel demo`` can synthesise a small compatible file instead.
"""
from __future__ import annotations

import os
from typing import Sequence

import numpy as np

from .config import PROTOCOL, Protocol


class DatasetError(ValueError):
    pass


def load_dataset(path: str | os.PathLike, drop: Sequence[str] = (),
                 proto: Protocol = PROTOCOL):
    if not os.path.isfile(path):
        raise DatasetError(f"data file not found: {path}")
    z = np.load(path, allow_pickle=True)
    for k in ("X", "y", "dia", "names"):
        if k not in z:
            raise DatasetError(f"missing key '{k}' in {path} (need X, y, dia, names)")

    X = np.asarray(z["X"], dtype=np.float64)
    y = np.asarray(z["y"]).astype(int)
    dia = np.array([str(v) for v in z["dia"]])
    names = [str(n) for n in z["names"]]

    if X.ndim != 2:
        raise DatasetError(f"X must be 2-D, got shape {X.shape}")
    if X.shape[1] != len(names):
        raise DatasetError(f"X has {X.shape[1]} columns but {len(names)} names")
    if not (len(y) == len(dia) == X.shape[0]):
        raise DatasetError("X / y / dia length mismatch")
    if len(set(names)) != len(names):
        raise DatasetError("duplicate dimension names")
    if not set(np.unique(y)).issubset({0, 1}):
        raise DatasetError(f"labels must be 0/1, got {sorted(set(np.unique(y)))}")
    unknown = sorted(set(dia) - set(proto.diameters))
    if unknown:
        raise DatasetError(f"unknown diameters {unknown}; expected {list(proto.diameters)}")
    if not np.isfinite(X).all():
        bad = int((~np.isfinite(X)).sum())
        raise DatasetError(f"X contains {bad} non-finite values")

    keep = [j for j, n in enumerate(names) if n not in set(drop)]
    X = np.ascontiguousarray(X[:, keep])
    names = [names[j] for j in keep]

    if proto.n_dims and X.shape[1] != proto.n_dims:
        raise DatasetError(
            f"after dropping {list(drop)} the matrix has {X.shape[1]} columns, "
            f"the protocol expects {proto.n_dims}; pass --allow-any-dim to override"
        )
    return X, y, dia, names


def check_balance(y: np.ndarray, dia: np.ndarray, proto: Protocol = PROTOCOL) -> dict:
    """Every diameter needs at least 2 * n_test_per_dia_class samples per class."""
    need = 2 * proto.n_test_per_dia_class
    table, problems = {}, []
    for d in proto.diameters:
        m = dia == d
        n0, n1 = int(((y == 0) & m).sum()), int(((y == 1) & m).sum())
        table[d] = {"normal": n0, "foreign": n1}
        if n0 < need or n1 < need:
            problems.append(f"{d}: normal={n0}, foreign={n1}, need >= {need} each")
    if problems:
        raise DatasetError("not enough samples per diameter: " + "; ".join(problems))
    return table


def dataset_report(X: np.ndarray, y: np.ndarray, dia: np.ndarray,
                   names: Sequence[str], proto: Protocol = PROTOCOL) -> dict:
    per_dia = {}
    for d in proto.diameters:
        m = dia == d
        per_dia[d] = {
            "total": int(m.sum()),
            "normal": int((m & (y == 0)).sum()),
            "foreign": int((m & (y == 1)).sum()),
        }
    return {
        "n_samples": int(X.shape[0]),
        "n_dims": int(X.shape[1]),
        "n_normal": int((y == 0).sum()),
        "n_foreign": int((y == 1).sum()),
        "per_diameter": per_dia,
        "dims_head": list(names[:8]),
        "dims_tail": list(names[-8:]),
        "any_nan": bool(np.isnan(X).any()),
        "any_inf": bool(np.isinf(X).any()),
        "global_min": float(X.min()),
        "global_max": float(X.max()),
    }


def dim_stats_rows(X: np.ndarray, names: Sequence[str]):
    mu = X.mean(0)
    sd = X.std(0)
    lo = X.min(0)
    hi = X.max(0)
    n_nan = np.isnan(X).sum(0)
    for j, n in enumerate(names):
        yield [j, n, f"{mu[j]:.6g}", f"{sd[j]:.6g}", f"{lo[j]:.6g}", f"{hi[j]:.6g}", int(n_nan[j])]

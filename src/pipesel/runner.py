# -*- coding: utf-8 -*-
"""Deterministic parallel execution of independent model fits.

One job = one (column set, train rows, test rows) bundle. Jobs are independent,
so the pool size is a pure speed knob and never changes a result.

Workers are pinned to one BLAS thread each: these models are tiny, and letting
20 workers each spawn 20 threads only thrashes.
"""
from __future__ import annotations

import multiprocessing as mp
import os
import time

import numpy as np

from .config import PROTOCOL, Protocol
from .model import fit_eval

_G: dict = {}


def _init(X, y, dia, di, proto):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    import torch
    torch.set_num_threads(1)
    _G.update(X=X, y=y, dia=dia, di=di, proto=proto)


def _job(payload):
    cols, tr, te, tag = payload
    res = fit_eval(_G["X"], _G["y"], _G["dia"], _G["di"], cols, tr, te, _G["proto"])
    return tag, res


def run_jobs(jobs, X, y, dia, di, proto: Protocol = PROTOCOL,
             nproc: int = 1, log=print, label: str = ""):
    """jobs: list of (cols, tr, te, tag). Returns list of (tag, metrics)."""
    if not jobs:
        return []
    t0 = time.time()
    if nproc <= 1:
        _init(X, y, dia, di, proto)
        out = [_job(j) for j in jobs]
    else:
        ctx = mp.get_context("spawn")
        with ctx.Pool(nproc, initializer=_init, initargs=(X, y, dia, di, proto)) as pool:
            out = pool.map(_job, jobs, chunksize=1)
    if log:
        dt = time.time() - t0
        rate = len(jobs) / dt if dt > 0 else float("inf")
        log(f"  {label}{len(jobs)} models in {dt:.1f}s  ({rate:.2f} models/s)")
    return out


def di_of(dia: np.ndarray, proto: Protocol = PROTOCOL) -> np.ndarray:
    idx = {d: i for i, d in enumerate(proto.diameters)}
    return np.array([idx[d] for d in dia])

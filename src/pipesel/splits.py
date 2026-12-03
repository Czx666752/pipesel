# -*- coding: utf-8 -*-
"""Splits — reproduced exactly, because a different RNG order changes the numbers.

There are only two split families in the whole paper:

exp-1  ``RandomState(7300 + rep)``, per diameter draw the normal pool then the
       abnormal pool; first 50 of each go to the test set, the next 50 to train.

exp-2/3 ``RandomState(9100 + rep)``; first 50 normal and 50 abnormal of every
       diameter form the fixed 600-row test set. Training sets are drawn later
       from the remainder with ``RandomState(10000 + 1000*rep + k)``.

The per-diameter loop order (DN20, DN25, ... DN63) and the normal-before-abnormal
order are part of the protocol: do not reorder them.
"""
from __future__ import annotations

import numpy as np

from .config import PROTOCOL, Protocol


def split_exp1(dia: np.ndarray, y: np.ndarray, rep: int,
               proto: Protocol = PROTOCOL):
    rng = np.random.RandomState(proto.split_seed_exp1 + rep)
    tr, te = [], []
    for d in proto.diameters:
        m = dia == d
        pn = rng.permutation(np.where(m & (y == 0))[0])
        pa = rng.permutation(np.where(m & (y == 1))[0])
        n = proto.n_test_per_dia_class
        tr += list(pn[:n]) + list(pa[:n])
        te += list(pn[n:]) + list(pa[n:])
    return np.array(sorted(tr)), np.array(sorted(te))


def split_exp23(dia: np.ndarray, y: np.ndarray, rep: int,
                proto: Protocol = PROTOCOL):
    rng = np.random.RandomState(proto.split_seed_exp23 + rep)
    te, pool = [], {}
    for d in proto.diameters:
        for cls in (0, 1):
            idx = np.where((dia == d) & (y == cls))[0]
            p = rng.permutation(idx)
            n = proto.n_test_per_dia_class
            te += list(p[:n])
            pool[(d, cls)] = p[n:]
    return np.array(sorted(te)), pool


def sample_train(pool: dict, k: int, rep: int, proto: Protocol = PROTOCOL) -> np.ndarray:
    rng = np.random.RandomState(proto.sample_seed_exp23 + rep * 1000 + k)
    tr = []
    for d in proto.diameters:
        for cls in (0, 1):
            tr += list(rng.choice(pool[(d, cls)], size=k, replace=False))
    return np.array(sorted(tr))

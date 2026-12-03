# -*- coding: utf-8 -*-
"""The one and only model: MLP4 with the delta variant and a fixed seed.

    d -> 256 -> 128 -> 64 -> 32 -> 1
    Linear + BatchNorm1d(momentum 0.1) + ReLU + Dropout(0.1) per block
    Adam(1e-3), 200 full-batch epochs, BCEWithLogits, decision rule logit > 0

Feature transform ("delta variant"):
    for each dimension, subtract the *normal baseline of its own diameter*
    (computed from training rows only), then z-score with training statistics.

This is deliberately simple. It is also the exact model behind every number in
the paper, so it must not be swapped for "something better" without rerunning
all three experiments.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from .config import PROTOCOL, Protocol


class MLP(nn.Module):
    def __init__(self, d: int, hidden, dropout: float = PROTOCOL.dropout,
                 bn_momentum: float = PROTOCOL.bn_momentum):
        super().__init__()
        layers, prev = [], d
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.BatchNorm1d(h, momentum=bn_momentum),
                       nn.ReLU(), nn.Dropout(dropout)]
            prev = h
        layers += [nn.Linear(prev, 1)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(-1)


def ba_of(pred: np.ndarray, yt: np.ndarray):
    tpr = float(pred[yt == 1].mean())
    tnr = float(1.0 - pred[yt == 0].mean())
    acc = float((pred == yt).mean())
    return 0.5 * (tpr + tnr), tpr, tnr, acc


def transform(X: np.ndarray, y: np.ndarray, dia: np.ndarray, di: np.ndarray,
              cols, tr: np.ndarray, te: np.ndarray, proto: Protocol = PROTOCOL):
    """delta baseline (per diameter, training normals only) + global z-score."""
    Xt = np.ascontiguousarray(X[:, cols])
    B = np.zeros((len(proto.diameters), len(cols)), dtype=np.float64)
    for i, d in enumerate(proto.diameters):
        m = (dia[tr] == d) & (y[tr] == 0)
        if not m.any():
            raise ValueError(f"no normal training samples for {d}; cannot build baseline")
        B[i] = Xt[tr[m]].mean(0)
    Xc_tr = Xt[tr] - B[di[tr]]
    Xc_te = Xt[te] - B[di[te]]
    mu = Xc_tr.mean(0)
    sd = Xc_tr.std(0)
    sd[sd < 1e-12] = 1.0
    return ((Xc_tr - mu) / sd).astype(np.float32), ((Xc_te - mu) / sd).astype(np.float32)


def fit_eval(X, y, dia, di, cols, tr, te, proto: Protocol = PROTOCOL) -> dict:
    Ztr, Zte = transform(X, y, dia, di, cols, tr, te, proto)

    torch.manual_seed(proto.seed_model)
    np.random.seed(proto.seed_model)
    model = MLP(len(cols), proto.hidden, proto.dropout, proto.bn_momentum)
    opt = torch.optim.Adam(model.parameters(), lr=proto.lr)
    lossf = nn.BCEWithLogitsLoss()

    xt = torch.tensor(np.ascontiguousarray(Ztr), dtype=torch.float32)
    yt = torch.tensor(y[tr], dtype=torch.float32)
    model.train()
    for _ in range(proto.epochs):
        opt.zero_grad()
        lossf(model(xt), yt).backward()
        opt.step()

    model.eval()
    with torch.no_grad():
        logits = model(torch.tensor(np.ascontiguousarray(Zte), dtype=torch.float32)).numpy()
    pred = (logits > proto.logit_threshold).astype(int)
    ba, tpr, tnr, acc = ba_of(pred, y[te])
    return {"ba": ba, "tpr": tpr, "tnr": tnr, "acc": acc,
            "n_train": int(len(tr)), "n_test": int(len(te))}

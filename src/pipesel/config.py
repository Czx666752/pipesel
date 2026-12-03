# -*- coding: utf-8 -*-
"""Protocol constants — the single source of truth.

Every number here is the value actually used by the reported experiments.
Do not "improve" them silently: a reviewer must be able to reproduce the
published numbers from this file alone.

协议常量：全部实验参数的唯一来源。审稿人只凭本文件即可复现报告中的数值。
"""
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class Protocol:
    # ---------- signal / features ----------
    fs: float = 3000.0                 # sampling rate (Hz)
    spec_top_hz: float = 1500.0        # spectral band upper limit = Nyquist
    nper_spec: int = 4096              # Welch segment for the spectrum
    nper_env: int = 8192               # Welch segment for the envelope
    hp_hz: float = 5.0                 # 4th-order Butterworth high-pass
    crop_sec: float = 1.0              # seconds cropped at both ends
    dropped_features: tuple = ("eP59", "eL59")   # removed by protocol, see docs
    n_dims: int = 308                  # 310 candidate columns - 2 dropped

    # ---------- dataset ----------
    diameters: tuple = ("DN20", "DN25", "DN32", "DN40", "DN50", "DN63")
    n_test_per_dia_class: int = 50     # 50 normal + 50 abnormal per diameter

    # ---------- model ----------
    hidden: tuple = (256, 128, 64, 32)
    dropout: float = 0.1
    bn_momentum: float = 0.1
    epochs: int = 200                  # full-batch epochs
    lr: float = 1e-3
    seed_model: int = 7001             # reset before every single model
    logit_threshold: float = 0.0       # decision rule: logit > 0

    # ---------- splits ----------
    split_seed_exp1: int = 7300        # RandomState(7300 + rep)
    split_seed_exp23: int = 9100       # RandomState(9100 + rep)
    sample_seed_exp23: int = 10000     # RandomState(10000 + 1000*rep + k)

    # ---------- experiment grids ----------
    exp1_checkpoints: tuple = (305, 280, 250, 220, 200, 180, 150, 120, 100, 80,
                               60, 50, 45, 40, 30, 25, 20, 15, 10, 8, 6, 5,
                               4, 3, 2, 1)
    exp2_ks: tuple = tuple(range(50, 0, -1))
    exp3_dims: tuple = (5, 8, 10, 15, 20, 25)
    exp3_ks: tuple = (50, 40, 30, 25, 20, 15, 10, 5)

    def to_dict(self) -> dict:
        return asdict(self)


PROTOCOL = Protocol()


def version_tuple() -> tuple:
    return (1, 0, 0)

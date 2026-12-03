# -*- coding: utf-8 -*-
"""Fast tests that need no data and no test framework.

Run either way:

    python tests/test_smoke.py
    pytest -q tests            # if pytest happens to be installed

They pin the three things that silently break reproducibility: the dimension
table, the split arithmetic, and the determinism of a single model fit.
"""
import csv
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))

from pipesel.config import PROTOCOL  # noqa: E402
from pipesel.features import env_bands, names_of, spec_bands  # noqa: E402
from pipesel.model import fit_eval  # noqa: E402
from pipesel.splits import sample_train, split_exp1, split_exp23  # noqa: E402

DIMS = os.path.join(ROOT, "dims", "dims_1500hz_308.csv")


def _close(a, b, tol=1e-6):
    return abs(float(a) - float(b)) <= tol


def _toy(n_per_class=100, n_dim=12, seed=0):
    rng = np.random.RandomState(seed)
    dias = list(PROTOCOL.diameters)
    X, y, dia = [], [], []
    for i, d in enumerate(dias):
        for cls in (0, 1):
            for _ in range(n_per_class):
                X.append(rng.normal(i, 1.0, n_dim) + (0.8 if cls else 0.0))
                y.append(cls)
                dia.append(d)
    return np.asarray(X, float), np.asarray(y, int), np.asarray(dia)


def test_dimension_table_matches_protocol():
    assert os.path.isfile(DIMS), f"missing {DIMS}; run `pipesel dims --out dims`"
    rows = list(csv.DictReader(open(DIMS, encoding="utf-8-sig")))
    assert len(rows) == PROTOCOL.n_dims == 308
    names = [r["name"] for r in rows]
    sb, eb = spec_bands(PROTOCOL.spec_top_hz), env_bands()
    expect = [n for n in names_of(len(sb), len(eb)) if n not in PROTOCOL.dropped_features]
    assert names == expect
    assert "P83" in names and "L83" in names
    assert "eP59" not in names and "eL59" not in names


def test_spectral_grid_uses_nyquist():
    sb = spec_bands(1500.0)
    assert len(sb) == 84
    assert _close(sb[0][0], 5.0)
    assert _close(sb[-1][1], 1500.0)
    assert _close(sb[-1][0], 1425.4379, 1e-3)
    df = 3000.0 / 4096
    assert all(hi - lo >= 1.4 * df for lo, hi in sb)


def test_exp1_split_is_600_600_and_balanced():
    X, y, dia = _toy()
    tr, te = split_exp1(dia, y, 0)
    assert len(tr) == 600 and len(te) == 600
    for d in PROTOCOL.diameters:
        assert int(((dia[tr] == d) & (y[tr] == 0)).sum()) == 50
        assert int(((dia[te] == d) & (y[te] == 1)).sum()) == 50


def test_exp23_split_and_sampling():
    X, y, dia = _toy()
    te, pool = split_exp23(dia, y, 0)
    assert len(te) == 600
    for d in PROTOCOL.diameters:
        for cls in (0, 1):
            assert len(pool[(d, cls)]) == 50
    tr = sample_train(pool, 10, 0)
    assert len(tr) == 120
    assert len(set(tr.tolist())) == 120


def test_one_model_is_deterministic():
    X, y, dia = _toy(n_dim=6)
    di = np.array([list(PROTOCOL.diameters).index(d) for d in dia])
    tr, te = split_exp1(dia, y, 0)
    cols = [0, 1, 2, 3, 4]
    a = fit_eval(X, y, dia, di, cols, tr, te)
    b = fit_eval(X, y, dia, di, cols, tr, te)
    assert a["ba"] == b["ba"]
    assert a["n_train"] == 600 and a["n_test"] == 600


def main():
    tests = [(n, f) for n, f in sorted(globals().items())
             if n.startswith("test_") and callable(f)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"PASS  {name}")
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"FAIL  {name}: {type(exc).__name__}: {exc}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())

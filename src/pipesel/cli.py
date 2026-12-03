# -*- coding: utf-8 -*-
"""Command line interface.

Design rule: one command = one stage = one directory of artifacts. Nothing is
hidden behind an opaque "run everything" call, but `pipesel all` is there for
people who just want the three experiments in order.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import replace

import numpy as np

from . import __version__
from .config import PROTOCOL
from .dataset import check_balance, dataset_report, dim_stats_rows, load_dataset
from .runner import di_of
from .mlp_pipeline import new_run, stage_dir, write_csv, write_json, write_manifest


def _proto(args):
    p = PROTOCOL
    if getattr(args, "allow_any_dim", False):
        p = replace(p, n_dims=0)
    if getattr(args, "epochs", None):
        p = replace(p, epochs=int(args.epochs))
    return p


def _log(msg):
    print(msg, flush=True)


def _bootstrap(args, proto, tag):
    data = args.data
    run = new_run(args.out, tag)
    write_manifest(run, tag=tag, argv=sys.argv, protocol=proto.to_dict(),
                   data_path=data,
                   extra={"reps": getattr(args, "reps", None), "cmd": args.cmd})
    X, y, dia, names = load_dataset(data, drop=proto.dropped_features, proto=proto)
    check_balance(y, dia, proto)
    d1 = stage_dir(run, "01_dataset")
    write_json(d1 / "dataset_report.json", dataset_report(X, y, dia, names, proto))
    write_csv(d1 / "dim_stats.csv",
              ["idx", "name", "mean", "std", "min", "max", "n_nan"],
              dim_stats_rows(X, names))
    _log(f"data ok: {X.shape[0]} samples x {X.shape[1]} dims -> {run}")
    return run, X, y, dia, names


def _load_existing(run_dir, proto):
    man = json.load(open(os.path.join(run_dir, "00_manifest.json"), encoding="utf-8"))
    data = man.get("data_path")
    if not data or not os.path.isfile(data):
        raise SystemExit(f"manifest points to a missing data file: {data}")
    p = replace(proto, n_dims=0)          # already validated when the run was created
    X, y, dia, names = load_dataset(data, drop=p.dropped_features, proto=p)
    _log(f"resumed run {run_dir}: {X.shape[0]} x {X.shape[1]}")
    return man, X, y, dia, names, p


# ---------------------------------------------------------------- commands
def cmd_dims(args):
    from .features import band_rows, env_bands, names_of, spec_bands
    proto = PROTOCOL
    sb = spec_bands(proto.spec_top_hz, proto.fs, proto.nper_spec)
    eb = env_bands()
    nm = names_of(len(sb), len(eb))
    keep = [n for n in nm if n not in proto.dropped_features]

    edge = {}
    for i, (lo, hi) in enumerate(sb):
        edge[f"P{i}"] = (lo, hi)
        edge[f"L{i}"] = (lo, hi)
    for i, (lo, hi) in enumerate(eb):
        edge[f"eP{i}"] = (lo, hi)
        edge[f"eL{i}"] = (lo, hi)

    def group_of(n):
        if n.startswith("eP") or n.startswith("eL") or n.startswith("env_"):
            return "envelope"
        if n[0] in "PL" and n[1:].isdigit():
            return "spectral"
        return "global"

    rows = []
    for i, n in enumerate(keep):
        g = group_of(n)
        lo, hi = edge.get(n, ("", ""))
        rows.append([i, i + 1, n, g, lo, hi])
    os.makedirs(args.out, exist_ok=True)
    write_csv(os.path.join(args.out, "dims_1500hz_308.csv"),
              ["idx0", "idx1", "name", "group", "band_lo_hz", "band_hi_hz"], rows)

    write_csv(os.path.join(args.out, "bands_spec_84.csv"),
              ["band", "name_share_P", "name_level_L", "lo_hz", "hi_hz", "width_hz"],
              [[i, f"P{i}", f"L{i}", f"{lo:.4f}", f"{hi:.4f}", f"{hi - lo:.4f}"]
               for i, (lo, hi) in enumerate(sb)])
    write_csv(os.path.join(args.out, "bands_env_60.csv"),
              ["band", "name_share_eP", "name_level_eL", "lo_hz", "hi_hz", "width_hz"],
              [[i, f"eP{i}", f"eL{i}", f"{lo:.4f}", f"{hi:.4f}", f"{hi - lo:.4f}"]
               for i, (lo, hi) in enumerate(eb)])

    old = [n for n in keep if n not in ("P83", "L83")]
    map_rows = []
    for i, n in enumerate(old):
        note = ""
        if n in ("P82", "L82"):
            note = "band edges differ: 1400 Hz table had a truncated last band"
        map_rows.append([i, i + 1, keep.index(n), n, note])
    write_csv(os.path.join(args.out, "index_map_306_to_308.csv"),
              ["idx0_old", "idx1_old", "idx0_new", "name", "note"], map_rows)

    _log(f"wrote 308-dim table ({len(rows)} rows), {len(sb)} spectral bands, "
         f"{len(eb)} envelope bands -> {args.out}")
    return 0


def cmd_extract(args):
    from .features import extract_manifest
    proto = _proto(args)
    info = extract_manifest(args.manifest, args.out_features, workers=args.workers, proto=proto)
    _log(json.dumps(info, ensure_ascii=False, indent=2))
    return 0


def cmd_exp1(args):
    from . import exp1_greedy
    proto = _proto(args)
    if args.run:
        man, X, y, dia, names, proto = _load_existing(args.run, proto)
        run = args.run
        reps = int(man.get("reps", args.reps))
    else:
        run, X, y, dia, names = _bootstrap(args, proto, args.tag)
        reps = args.reps
    exp1_greedy.run(run, X, y, dia, di_of(dia, proto), names, proto,
                    reps=reps, nproc=args.nproc, dmin=args.dmin,
                    stop_after=args.stop_after, resume=args.resume,
                    dump_candidates=not args.no_candidates, log=_log)
    _log(f"run dir: {run}")
    return 0


def cmd_subsets(args):
    from . import subsets
    proto = _proto(args)
    man, X, y, dia, names, proto = _load_existing(args.run, proto)
    subsets.make_subsets(args.run, names, proto, log=_log)
    return 0


def cmd_exp2(args):
    from . import exp2_learncurve
    proto = _proto(args)
    man, X, y, dia, names, proto = _load_existing(args.run, proto)
    reps = args.reps or int(man.get("reps", 3))
    ks = [int(x) for x in args.ks.split(",")] if args.ks else None
    exp2_learncurve.run(args.run, X, y, dia, di_of(dia, proto), names, proto,
                        reps=reps, nproc=args.nproc, ks=ks, log=_log)
    return 0


def cmd_exp3(args):
    from . import exp3_grid
    proto = _proto(args)
    man, X, y, dia, names, proto = _load_existing(args.run, proto)
    reps = args.reps or int(man.get("reps", 3))
    ks = [int(x) for x in args.ks.split(",")] if args.ks else None
    out = exp3_grid.run(args.run, X, y, dia, di_of(dia, proto), names, proto,
                        reps=reps, nproc=args.nproc, ks=ks, log=_log)
    if out["selfcheck"].get("passed") is False:
        _log("self-check FAILED: experiment 3 does not reproduce experiment 2")
        return 2
    return 0


def cmd_verify(args):
    from . import verify
    proto = _proto(args)
    man, X, y, dia, names, proto = _load_existing(args.run, proto)
    verify.run(args.run, X, y, dia, di_of(dia, proto), proto,
               nproc=args.nproc, samples=args.samples, log=_log)
    return 0


def cmd_all(args):
    from . import exp1_greedy, exp2_learncurve, exp3_grid, subsets, verify
    proto = _proto(args)
    run, X, y, dia, names = _bootstrap(args, proto, args.tag)
    di = di_of(dia, proto)

    _log("\n[1/4] experiment 1 — backward elimination")
    exp1_greedy.run(run, X, y, dia, di, names, proto, reps=args.reps,
                    nproc=args.nproc, dmin=args.dmin, stop_after=args.stop_after,
                    resume=args.resume, dump_candidates=not args.no_candidates,
                    log=_log)
    _log("\n[2/4] subsets")
    subsets.make_subsets(run, names, proto, log=_log)
    _log("\n[3/4] experiment 2 — learning curve")
    exp2_learncurve.run(run, X, y, dia, di, names, proto, reps=args.reps,
                        nproc=args.nproc, log=_log)
    _log("\n[4/4] experiment 3 — grid")
    res3 = exp3_grid.run(run, X, y, dia, di, names, proto, reps=args.reps,
                         nproc=args.nproc, log=_log)
    if getattr(args, "verify_samples", 0):
        _log(f"\n[extra] verification ({args.verify_samples} samples)")
        verify.run(run, X, y, dia, di, proto, nproc=args.nproc,
                   samples=args.verify_samples, log=_log)

    from . import report
    report.build(run)
    _log(f"\nall done -> {run}")
    if res3["selfcheck"].get("passed") is False:
        _log("self-check FAILED: experiment 3 does not reproduce experiment 2")
        return 2
    return 0


def cmd_report(args):
    from . import report
    text = report.build(args.run)
    _log(text)
    _log(f"\nwritten: {os.path.join(args.run, 'REPORT.md')}")
    return 0


def cmd_demo(args):
    from .demo import run_demo
    run = run_demo(args.out, nproc=args.nproc, log=_log)
    _log(f"demo run: {run}")
    return 0


# ---------------------------------------------------------------- parser
def build_parser():
    p = argparse.ArgumentParser(
        prog="pipesel",
        description="MLP-based feature-dimension selection / MLP 特征定维流水线 "
                    f"v{__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp, data_required=False):
        sp.add_argument("--out", default="runs", help="run root directory (default: runs)")
        sp.add_argument("--nproc", type=int, default=1, help="parallel worker processes")
        sp.add_argument("--epochs", type=int, default=0,
                        help="override training epochs (default: protocol value 200)")

    s = sub.add_parser("dims", help="write the 308-dimension table and band tables")
    s.add_argument("--out", default="dims", help="output directory")
    s.set_defaults(func=cmd_dims)

    s = sub.add_parser("extract", help="build features.npz from a manifest of raw files")
    s.add_argument("--manifest", required=True, help="CSV with path,y,dia,batch")
    s.add_argument("--out-features", default="data/features.npz")
    s.add_argument("--workers", type=int, default=8)
    s.add_argument("--allow-any-dim", action="store_true")
    s.set_defaults(func=cmd_extract)

    s = sub.add_parser("exp1", help="experiment 1: sequential backward selection")
    s.add_argument("--data", help="features.npz (required for a new run)")
    s.add_argument("--run", help="existing run directory (resume)")
    s.add_argument("--tag", default="exp1")
    s.add_argument("--reps", type=int, default=3)
    s.add_argument("--dmin", type=int, default=1)
    s.add_argument("--stop-after", type=int, default=0, help="stop after N steps (debug)")
    s.add_argument("--resume", action="store_true")
    s.add_argument("--no-candidates", action="store_true",
                   help="do not dump per-candidate rows (smaller, but a step is no longer auditable)")
    s.add_argument("--allow-any-dim", action="store_true")
    common(s)
    s.set_defaults(func=cmd_exp1)

    s = sub.add_parser("subsets", help="reconstruct checkpoint subsets from order.csv")
    s.add_argument("--run", required=True)
    s.add_argument("--allow-any-dim", action="store_true")
    common(s)
    s.set_defaults(func=cmd_subsets)

    s = sub.add_parser("exp2", help="experiment 2: learning curve")
    s.add_argument("--run", required=True)
    s.add_argument("--reps", type=int, default=0)
    s.add_argument("--ks", default="", help="comma separated k values (default: 50..1)")
    s.add_argument("--allow-any-dim", action="store_true")
    common(s)
    s.set_defaults(func=cmd_exp2)

    s = sub.add_parser("exp3", help="experiment 3: dimensions x sample size grid")
    s.add_argument("--run", required=True)
    s.add_argument("--reps", type=int, default=0)
    s.add_argument("--ks", default="", help="comma separated k values (default 50,40,30,25,20,15,10,5)")
    s.add_argument("--allow-any-dim", action="store_true")
    common(s)
    s.set_defaults(func=cmd_exp3)

    s = sub.add_parser("verify", help="re-train recorded models and compare")
    s.add_argument("--run", required=True)
    s.add_argument("--samples", type=int, default=10)
    s.add_argument("--allow-any-dim", action="store_true")
    common(s)
    s.set_defaults(func=cmd_verify)

    s = sub.add_parser("all", help="exp1 -> subsets -> exp2 -> exp3 -> report")
    s.add_argument("--data", required=True)
    s.add_argument("--tag", default="paper")
    s.add_argument("--reps", type=int, default=3)
    s.add_argument("--dmin", type=int, default=1)
    s.add_argument("--stop-after", type=int, default=0)
    s.add_argument("--resume", action="store_true")
    s.add_argument("--no-candidates", action="store_true")
    s.add_argument("--verify-samples", type=int, default=0)
    s.add_argument("--allow-any-dim", action="store_true")
    common(s)
    s.set_defaults(func=cmd_all)

    s = sub.add_parser("report", help="rebuild REPORT.md for a run")
    s.add_argument("--run", required=True)
    s.set_defaults(func=cmd_report)

    s = sub.add_parser("demo", help="synthetic data + all three experiments at demo scale")
    s.add_argument("--out", default="runs")
    s.add_argument("--nproc", type=int, default=1)
    s.set_defaults(func=cmd_demo)

    return p


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)

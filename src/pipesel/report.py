# -*- coding: utf-8 -*-
"""Build a self-contained human-readable report for one run directory.

The report is deliberately generated *from the artifact files on disk*, never
from in-memory state: if a number appears in REPORT.md, its source CSV is listed
in the inventory at the bottom with its size and SHA-256 prefix.
"""
from __future__ import annotations

import csv
import json
import os
from pathlib import Path

import numpy as np

from .whitebox import sha256_file


def _read_csv(p):
    if not os.path.isfile(p):
        return []
    with open(p, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def _inventory(run: Path):
    rows = []
    for p in sorted(run.rglob("*")):
        if p.is_file() and p.name != "REPORT.md":
            rel = p.relative_to(run).as_posix()
            rows.append([rel, p.stat().st_size, sha256_file(p)[:12]])
    return rows


def build(run_dir, lang: str = "zh") -> str:
    run = Path(run_dir)
    man = json.load(open(run / "00_manifest.json", encoding="utf-8")) \
        if (run / "00_manifest.json").exists() else {}
    ds = json.load(open(run / "01_dataset" / "dataset_report.json", encoding="utf-8")) \
        if (run / "01_dataset" / "dataset_report.json").exists() else {}

    L = []
    L.append("# pipesel run report")
    L.append("")
    L.append(f"- run: `{run.name}`")
    L.append(f"- created: {man.get('created', '?')}")
    L.append(f"- data: `{man.get('data_path')}`  sha256 `{(man.get('data_sha256') or '')[:16]}`")
    p_dims = man.get("protocol", {}).get("n_dims", "?")
    dims_txt = f"{ds.get('n_dims')} (unrestricted)" if p_dims == 0 else p_dims
    L.append(f"- protocol: {dims_txt} dims, "
             f"{man.get('protocol', {}).get('epochs', '?')} epochs, "
             f"seed {man.get('protocol', {}).get('seed_model', '?')}")
    L.append("")

    sec = [0]

    def head(title):
        sec[0] += 1
        L.append(f"## {sec[0]}. {title}")

    if ds:
        head("数据投入 / Data in")
        L.append("")
        L.append("| 项目 / item | 值 / value |")
        L.append("|---|---|")
        L.append(f"| samples | {ds.get('n_samples')} |")
        L.append(f"| dimensions | {ds.get('n_dims')} |")
        L.append(f"| normal / foreign | {ds.get('n_normal')} / {ds.get('n_foreign')} |")
        for d, v in (ds.get("per_diameter") or {}).items():
            L.append(f"| {d} | {v['normal']} normal + {v['foreign']} foreign |")
        L.append("")

    order = _read_csv(run / "03_exp1" / "order.csv")
    curve = _read_csv(run / "03_exp1" / "curve.csv")
    if order:
        head("实验一：逐维剔除 / Experiment 1: backward elimination")
        L.append("")
        L.append(f"- steps: **{len(order)}**")
        L.append(f"- 起点 / start: {order[0]['d_before']} dims, BA {float(order[0]['ba_mean']) * 100:.2f}%")
        L.append(f"- 终点 / end: {int(order[-1]['d_before']) - 1} dims, BA {float(order[-1]['ba_mean']) * 100:.2f}%")
        ties = sum(1 for r in order if r["margin"] not in ("", None) and abs(float(r["margin"])) < 1e-12)
        L.append(f"- 并列步数 / steps decided by a tie: {ties} ({ties / len(order) * 100:.1f}%)")
        if curve:
            ba = [float(c["ba"]) for c in curve]
            k = int(np.argmax(ba))
            L.append(f"- 曲线峰值 / peak: **{ba[k] * 100:.2f}%** at {curve[k]['d_after']} dims")
        L.append("")
        L.append("| step | d_before | removed | BA % | margin |")
        L.append("|---|---|---|---|---|")
        for r in order[:5]:
            L.append(f"| {r['step']} | {r['d_before']} | {r['removed_name']} | "
                     f"{float(r['ba_mean']) * 100:.2f} | {r['margin']} |")
        if len(order) > 10:
            L.append("| ... | | | | |")
            for r in order[-5:]:
                L.append(f"| {r['step']} | {r['d_before']} | {r['removed_name']} | "
                         f"{float(r['ba_mean']) * 100:.2f} | {r['margin']} |")
        L.append("")

    cp = _read_csv(run / "04_subsets" / "checkpoints.csv")
    if cp:
        head("关键子集 / Checkpoint subsets")
        L.append("")
        L.append("| d | 维数 / columns | 前三个 / first three |")
        L.append("|---|---|---|")
        for r in cp:
            dims = r["dims"].split(";")
            L.append(f"| {r['d']} | {len(dims)} | {', '.join(dims[:3])} |")
        L.append("")

    s2 = _read_csv(run / "05_exp2" / "summary.csv")
    if s2:
        head("实验二：学习曲线 / Experiment 2: learning curve")
        L.append("")
        L.append("| k per dia | n_train | BA % | sd |")
        L.append("|---|---|---|---|")
        for r in s2:
            L.append(f"| {r['k']} | {r['n_train']} | "
                     f"{float(r['ba_mean']) * 100:.2f} | {float(r['ba_sd']) * 100:.2f} |")
        L.append("")

    s3 = _read_csv(run / "06_exp3" / "summary.csv")
    if s3:
        head("实验三：维数 × 样本量网格 / Experiment 3: grid")
        L.append("")
        ks = sorted({int(r["k"]) for r in s3}, reverse=True)
        ds_ = sorted({int(r["d"]) for r in s3})
        L.append("BA(%) — rows = dims, cols = k per diameter")
        L.append("")
        L.append("| d \\ k | " + " | ".join(str(k) for k in ks) + " |")
        L.append("|---" * (len(ks) + 1) + "|")
        for d in ds_:
            cells = []
            for k in ks:
                v = [float(r["ba_mean"]) for r in s3
                     if int(r["d"]) == d and int(r["k"]) == k]
                cells.append(f"{v[0] * 100:.2f}" if v else "-")
            L.append(f"| {d} | " + " | ".join(cells) + " |")
        L.append("")
        sc = run / "06_exp3" / "selfcheck.json"
        if sc.exists():
            j = json.load(open(sc, encoding="utf-8"))
            L.append(f"- 自校验 / self-check: max |dev| = {j.get('max_abs_dev')} "
                     f"over {j.get('cells')} cells -> **{'PASS' if j.get('passed') else 'CHECK' }**")
            L.append("")

    ver = _read_csv(run / "07_verify" / "verify.csv")
    if ver:
        head("独立复验 / Independent re-verification")
        L.append("")
        L.append("| source | key | recorded | rerun | diff |")
        L.append("|---|---|---|---|---|")
        for r in ver[:20]:
            L.append(f"| {r['source']} | {r['key']} | {r['recorded']} | "
                     f"{r['rerun']} | {r['diff']} |")
        L.append("")

    inv = _inventory(run)
    head("白盒文件清单 / White-box inventory")
    L.append("")
    L.append(f"共 {len(inv)} 个文件 / {len(inv)} files.")
    L.append("")
    L.append("| file | bytes | sha256[:12] |")
    L.append("|---|---|---|")
    for r in inv:
        L.append(f"| `{r[0]}` | {r[1]} | `{r[2]}` |")
    L.append("")
    text = "\n".join(L)
    (run / "REPORT.md").write_text(text, encoding="utf-8")
    return text

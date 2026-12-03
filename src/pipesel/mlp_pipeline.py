# -*- coding: utf-8 -*-
"""MLP pipeline bookkeeping.

Every step of every experiment — data in, split, one fitted MLP, decision,
checkpoint subset, learning curve, grid cell, re-verification — writes its own
directory with

  * a machine-readable artifact (CSV / JSON),
  * an ``_about.md`` explaining, in Chinese and English, what the file is,
    which columns exist, and how to check it by hand.

Nothing is kept only in memory: if a number is reported, it exists on disk.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import platform
import sys
from datetime import datetime
from pathlib import Path

STAGE_ABOUT = {
    "01_dataset": {
        "zh": "数据集体检报告。记录样本数、每个管径/类别的条数、每一维的最小值/最大值/均值/标准差、"
              "NaN 与 Inf 计数，以及输入文件的 SHA-256。这是「数据投入」的第一层留痕。",
        "en": "Dataset health report: sample counts per diameter and class, per-dimension min/max/mean/std, "
              "NaN/Inf counts, and the SHA-256 of the input file. This is the first layer of the trace.",
        "files": {
            "dataset_report.json": ("全部统计量 / all statistics", "JSON"),
            "dim_stats.csv": ("逐维统计 / per-dimension statistics", "idx,name,mean,std,min,max,n_nan"),
        },
    },
    "02_splits": {
        "zh": "每一次重复（rep）的训练/测试索引。索引是原始数据中的行号，逐条可核对；"
              "测试集固定为每管径 50 正常 + 50 异常，共 600 条。",
        "en": "Train/test row indices for every repetition. Indices are row numbers in the original dataset and "
              "can be checked one by one. The test set is 50 normal + 50 abnormal per diameter (600 rows).",
        "files": {
            "split_exp1_rep{r}.csv": ("实验一第 r 次重复的划分 / exp-1 split for rep r", "row,role,label,dia"),
            "split_exp23_rep{r}.csv": ("实验二/三第 r 次重复的固定测试集 / fixed test set for exp-2/3", "row,role,label,dia"),
        },
    },
    "03_exp1": {
        "zh": "实验一（逐维剔除，SBS）的全部中间数据。candidates.csv 每个候选模型一行，"
              "包含所用列、训练/测试行数、随机种子、以及 BA/TPR/TNR/ACC；order.csv 是每一步的裁决结果。",
        "en": "Experiment 1 (sequential backward selection). candidates.csv has one row per candidate model "
              "(columns used, train/test sizes, seed, BA/TPR/TNR/ACC); order.csv records the decision of each step.",
        "files": {
            "candidates.csv": ("逐候选模型明细 / per-candidate model results",
                               "step,d_before,removed_col,rep,seed,ba,tpr,tnr,acc,n_train,n_test,cols_hash"),
            "order.csv": ("剔除顺序 / elimination order",
                          "step,d_before,removed_col,removed_name,ba_mean,ba_sd,margin,elapsed_min"),
            "curve.csv": ("BA 随维数变化 / BA vs dimension", "step,d_after,removed_name,ba,sd"),
        },
    },
    "04_subsets": {
        "zh": "由剔除顺序还原的各个 d 的存活维集合，以及 d=25 的峰值子集。实验二、三全部从这里取列，"
              "不再重新跑选择。",
        "en": "Surviving column sets reconstructed from the elimination order, plus the d=25 peak subset. "
              "Experiments 2 and 3 read their columns from here.",
        "files": {
            "checkpoints.csv": ("关键子集 / checkpoint subsets", "d,dims(semicolon-separated names)"),
            "peak25.csv": ("25 维峰值子集 / 25-dim peak subset", "order,idx0,name"),
        },
    },
    "05_exp2": {
        "zh": "实验二（学习曲线）：固定 25 维、测试集固定 600 条，训练集每管径每类 k 条，k 从 50 递减到 1。",
        "en": "Experiment 2 (learning curve): fixed 25 dimensions, fixed 600-row test set, k normal + k abnormal "
              "per diameter in training, k from 50 down to 1.",
        "files": {
            "per_rep.csv": ("逐次重复 / per-repetition", "k,n_train,rep,ba,tpr,tnr,acc,seed_split,seed_sample"),
            "summary.csv": ("汇总 / summary", "k,n_train,ba_mean,ba_sd,ba_min,ba_max,n_rep"),
            "columns.csv": ("使用的列 / columns used", "order,idx0,name"),
        },
    },
    "06_exp3": {
        "zh": "实验三（6 维 × 8 档网格）：维数 {5,8,10,15,20,25} × 每径训练条数 {50,...,5}。"
              "d=25 一列必须与实验二逐点相同，这是软件的自校验。",
        "en": "Experiment 3 (6 dimensions x 8 sample sizes). The d=25 column must reproduce experiment 2 point by "
              "point; the software checks this and fails loudly if it does not.",
        "files": {
            "per_rep.csv": ("逐次重复 / per-repetition", "d,k,n_train,rep,ba,tpr,tnr,acc"),
            "summary.csv": ("汇总 / summary", "d,k,n_train,ba_mean,ba_sd,ba_min,ba_max"),
            "columns.csv": ("各维数使用的列 / columns per dimension", "d,order,idx0,name"),
            "selfcheck.json": ("与实验二的一致性 / agreement with exp-2", "max_abs_dev, threshold, passed"),
        },
    },
    "07_verify": {
        "zh": "独立复验：用保存下来的列集合与划分重新训练，与记录值比对。用于证明结果不是写死的。",
        "en": "Independent re-verification: retrain from the saved column sets and splits, then compare with the "
              "recorded values. Proves that the numbers are produced, not hard-coded.",
        "files": {
            "verify.csv": ("复验明细 / verification detail", "source,key,recorded,rerun,diff"),
        },
    },
}


def sha256_file(path: str | os.PathLike, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def new_run(root: str | os.PathLike, tag: str) -> Path:
    root = Path(root)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    safe = "".join(c if (c.isalnum() or c in "-_") else "-" for c in tag) or "run"
    run = root / f"{stamp}_{safe}"
    run.mkdir(parents=True, exist_ok=False)
    return run


def write_json(path: str | os.PathLike, obj) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
        f.write("\n")


def write_csv(path: str | os.PathLike, header, rows) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(list(header))
        for r in rows:
            w.writerow(list(r))


class CsvAppender:
    """Append-and-flush CSV: a crash never loses finished rows."""

    def __init__(self, path, header):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        new = (not self.path.exists()) or self.path.stat().st_size == 0
        self.f = open(self.path, "a", encoding="utf-8-sig", newline="")
        self.w = csv.writer(self.f)
        if new:
            self.w.writerow(list(header))
            self.f.flush()

    def write(self, row) -> None:
        self.w.writerow(list(row))
        self.f.flush()

    def close(self) -> None:
        try:
            self.f.close()
        except Exception:
            pass


def stage_dir(run: str | os.PathLike, name: str) -> Path:
    d = Path(run) / name
    d.mkdir(parents=True, exist_ok=True)
    about = STAGE_ABOUT.get(name)
    if about:
        lines = [f"# {name}", "", "## 中文", "", about["zh"], "", "| 文件 | 含义 | 列 |",
                 "|---|---|---|"]
        for fn, (desc, cols) in about["files"].items():
            lines.append(f"| `{fn}` | {desc} | `{cols}` |")
        lines += ["", "## English", "", about["en"], "", "| file | meaning | columns |",
                  "|---|---|---|"]
        for fn, (desc, cols) in about["files"].items():
            lines.append(f"| `{fn}` | {desc} | `{cols}` |")
        lines.append("")
        (d / "_about.md").write_text("\n".join(lines), encoding="utf-8")
    return d


def write_manifest(run: str | os.PathLike, *, tag: str, argv, protocol: dict,
                   data_path: str | None, extra: dict | None = None) -> dict:
    import numpy
    import scipy
    import torch

    man = {
        "tag": tag,
        "created": datetime.now().isoformat(timespec="seconds"),
        "argv": list(argv),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy": numpy.__version__,
        "scipy": scipy.__version__,
        "torch": torch.__version__,
        "protocol": protocol,
        "data_path": str(data_path) if data_path else None,
        "data_sha256": sha256_file(data_path) if data_path and os.path.isfile(data_path) else None,
    }
    if extra:
        man.update(extra)
    write_json(run / "00_manifest.json", man)
    return man

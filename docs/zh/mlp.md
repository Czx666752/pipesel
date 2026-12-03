# MLP 定维流程

每一个候选维集合都由同一个 MLP 打分（`d → 256 → 128 → 64 → 32 → 1`）。
规则很简单：**凡是报告出来的数字，磁盘上一定有文件；文件里一定写清它是怎么来的。**

一次运行就是一个目录，由 `pipesel exp1` / `pipesel all` / `pipesel demo` 创建：

```
runs/20261204-101500_paper/
```

## 逐阶段说明

| 阶段 | 由谁写出 | 它能证明什么 |
|---|---|---|
| `00_manifest.json` | 每条命令 | 代码版本、协议常量、数据文件（SHA-256）、命令行 |
| `01_dataset/` | exp1 / all | 样本总数、逐管径逐类别条数、逐维均值/标准差/极值、NaN/Inf 计数 |
| `02_splits/` | exp1、exp2 | 每次重复的确切训练/测试行号 |
| `03_exp1/` | exp1 | 每个被训练的模型（`candidates.csv`）与每次裁决（`order.csv`、`curve.csv`） |
| `04_subsets/` | subsets | 各检查点的存活列集合，由 `order.csv` 还原 |
| `05_exp2/` | exp2 | 学习曲线，逐次重复与汇总 |
| `06_exp3/` | exp3 | 网格结果与 `selfcheck.json` |
| `07_verify/` | verify | 重训值与记录值的对照 |
| `REPORT.md` | report / all | 整次运行的可读文档，末尾附文件清单 |

每个阶段目录里都有中英双语的 `_about.md`，逐文件说明含义与列定义。`REPORT.md` 末尾的清单给出
每个文件的大小与 SHA-256 前缀。

## 列定义

### `03_exp1/candidates.csv`

每个被训练的模型一行。

| 列 | 含义 |
|---|---|
| `step` | 第几步剔除，0 基 |
| `d_before` | 该步开始时的列数 |
| `removed_col` | 这个候选被去掉的那一列 |
| `rep` | 第几次重复，`0 … reps-1` |
| `seed` | 模型种子（按协议恒为 7001） |
| `ba`、`tpr`、`tnr`、`acc` | 该次重复测试集上的指标 |
| `n_train`、`n_test` | 行数 |
| `cols_hash` | 列索引逗号拼接后 SHA-1 的前 12 位十六进制 |

候选的完整列集合**不**逐行存储，因为它完全由 `order.csv` 决定：从 308 列出发，套用前 `step` 次
剔除，再去掉 `removed_col`。`cols_hash` 用来确认你重建的正是当时用的那一组。

### `03_exp1/order.csv`

| 列 | 含义 |
|---|---|
| `step`、`d_before` | 同上 |
| `removed_col`、`removed_name` | 该步的胜者 |
| `ba_mean`、`ba_sd` | 它在各次重复上的均值与标准差 |
| `margin` | 领先第二名的幅度；`0` 表示这一步是并列裁决 |
| `elapsed_min` | 从该次运行起算的墙钟分钟 |
| `cols_hash` | 剔除**之后**存活集合的哈希 |

### `04_subsets/checkpoints.csv`

`d, dims` —— 维数为 `d` 时存活的列，用分号分隔维名。这是实验二、三唯一读取的输入，
也正是三个实验口径一致的保证。

### `05_exp2/summary.csv`

`k, n_train, ba_mean, ba_sd, ba_min, ba_max, n_rep`。`n_train = 12·k`，因为六个管径 × 两个类别。

### `06_exp3/selfcheck.json`

```json
{"threshold": 1e-4, "passed": true, "max_abs_dev": 0.0, "cells": 24}
```

`cells` 是 d=25 那一列里与实验二比对过的 (k, rep) 格子数。没跑实验二时，会给出
`passed: null` 和 `skipped` 理由，而不是假装检查过。

## 三种"不读代码也能审"的办法

1. **重建子集。** 取 `order.csv`，从完整列表中依次删掉前 `step` 列的 `removed_col`，再删掉
   当前这一步的 `removed_col`；对结果做哈希，与 `candidates.csv` 里的 `cols_hash` 比对。
2. **重训一行。** `pipesel verify --run <id> --samples 20` 会抽已记录的行，用存下来的列集合与
   划分重新训练，写出 `07_verify/verify.csv`。唯一允许的差值是 CSV 的 6 位小数舍入，所以
   `max |diff|` 必须小于 1e-6。
3. **确认输入确实是那份数据。** 自己算 `features.npz` 的 SHA-256，与 `00_manifest.json` 里的
   `data_sha256` 比对。

## 故意不落盘的东西

* 模型权重。每个 400 kB 左右，几秒就能重训出来，存下来只会引出"这是不是同一个模型"的纠缠。
* 每条测试样本的预测向量。它是每行一个比特；`candidates.csv` 里的指标就是由它算出来的，
  而 `pipesel verify` 会重新导出这些指标。
* 中间张量。如果它重要，那是协议设计有问题。

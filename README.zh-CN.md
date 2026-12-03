# pipesel

**管道异物声学检测的 MLP 特征定维流水线。**
English version: [README.md](README.md).

`pipesel` 把一项完整的选维研究做成可运行的工具：308 维候选特征池、逐维剔除（SBS）流程，
以及两个后续实验——回答"到底要几维"和"到底要多少训练样本"。每个阶段都把自己的中间产物
写到磁盘上，**没有任何结果只存在于代码里**。

> **本仓库不含任何研究数据。** 实测数据不可再分发。`pipesel demo` 会现场合成一份同结构的
> 假数据，让审稿人在完全没有数据的情况下也能把整条链路跑通。

---

## 1. 软件做什么

```
原始波形 ──► 候选特征池（310 个）──► 按协议剔除 2 维后 308 维
                                        │
                    ┌───────────────────┼───────────────────┐
                    ▼                   ▼                   ▼
              实验一 exp1          实验二 exp2          实验三 exp3
              308 → 1 逐维剔除      固定 d=25 子集        6 维 × 8 档样本量
              每个候选一个模型      看 BA 随样本量衰减     与实验二自校验
                    │                   ▲                   ▲
                    └──► 关键子集 ──────┴───────────────────┘
```

| 实验 | 回答的问题 | 模型数（3 次重复） |
|---|---|---|
| **exp1** | 逐维去掉、看模型损失多少，哪些维能活到最后？ | 142,758 |
| **exp2** | 固定 25 维，训练样本减少时平衡准确率怎么掉？ | 150 |
| **exp3** | 该把预算花在维数上还是样本上？（6 × 8 网格） | 144 |

三个实验共用同一套协议。exp3 会重跑 exp2 的 d=25 那一列，**偏差超过 `1e-4` 就直接报错**，
不允许两套口径悄悄并存。

## 2. 安装

```bash
python -m pip install -r requirements.txt
python -m pip install -e .
```

Python ≥ 3.9，依赖 NumPy、SciPy、PyTorch（CPU 足够，模型很小）。

## 3. 快速开始——不需要任何数据

```bash
pipesel demo --out runs --nproc 4
```

它会合成 1200 × 48 的假数据，按演示规模跑完三个实验（几百个模型），抽样复验，最后写出
`runs/<时间戳>_demo/REPORT.md`。

建议按这个顺序读产物：

```
runs/<id>/00_manifest.json          这次跑了什么、什么版本、哪份数据（含 SHA-256）
runs/<id>/01_dataset/               样本计数、逐维统计              ←「数据投入」
runs/<id>/02_splits/                每次重复的训练/测试行号
runs/<id>/03_exp1/candidates.csv    每个被训练的模型一行，含 BA/TPR/TNR
runs/<id>/03_exp1/order.csv         每一步的剔除裁决
runs/<id>/04_subsets/               由 order.csv 还原的各 d 列集合
runs/<id>/05_exp2/                  学习曲线
runs/<id>/06_exp3/                  网格 + selfcheck.json
runs/<id>/07_verify/verify.csv      复验：重训值与记录值对照
```

每个阶段目录里还有一个中英双语的 `_about.md`，逐文件说明含义和列定义。

## 4. 快速开始——用自己的数据

```bash
# 1) 准备 features.npz，键为 X, y, dia, names（结构见下）
pipesel exp1    --data data/features.npz --reps 3 --nproc 20 --tag paper
pipesel subsets --run runs/<id>
pipesel exp2    --run runs/<id> --nproc 20
pipesel exp3    --run runs/<id> --nproc 20
pipesel verify  --run runs/<id> --samples 10
pipesel report  --run runs/<id>
```

也可以一条命令跑完：

```bash
pipesel all --data data/features.npz --reps 3 --nproc 20 --verify-samples 10
```

### 数据格式

`features.npz`

| 键 | 形状 | 含义 |
|---|---|---|
| `X` | `(N, 308)` float | 每行一条测量，列顺序与 `dims/dims_1500hz_308.csv` 一致 |
| `y` | `(N,)` int | 0 = 正常，1 = 异物 |
| `dia` | `(N,)` str | `DN20 DN25 DN32 DN40 DN50 DN63` 之一 |
| `names` | `(308,)` str | 维名，必须与维度表一致 |

每个管径最少 100 条正常 + 100 条异物（协议要留 50 + 50 给测试集，还要剩 50 + 50 给 k=50 那档）。

### 从原始文件生成 features.npz

```bash
pipesel extract --manifest manifest.csv --out-features data/features.npz --workers 8
```

`manifest.csv` 四列：`path,y,dia,batch`。`path` 指向单列文本文件（一条波形一个文件）。
提取器实现文档里写死的频带网格（84 条谱带到奈奎斯特、60 条包络带），并把协议参数写进 npz 的
`meta` 键。

## 5. 每一步都落成一个文件

审稿人应当能**不读代码**就核对任何一个数字。为此：

1. **输入可追溯。** `00_manifest.json` 记录输入文件的 SHA-256；`01_dataset/dataset_report.json`
   记录每个管径、每个类别的条数。
2. **划分是显式的。** 训练/测试成员以行号写出，而不是给一个"请相信这个种子"。
3. **每个模型都是一行。** 完整 3 次重复的实验一，`03_exp1/candidates.csv` 有 3 × 47,586 行：
   第几步、去掉哪一维、第几次重复、种子、BA、TPR、TNR、准确率。
4. **派生产物可重建。** 关键子集只由 `order.csv` 还原；每行还带 `cols_hash`，便于核对重建一致。
5. **结果可重跑。** `pipesel verify` 抽样读回已记录的模型，用存下来的列集合与划分重新训练，
   报告 `max |diff|`。构建正确时为 0。
6. **实验互相校验。** exp3 的 d=25 列必须等于 exp2 曲线；`06_exp3/selfcheck.json` 记录最大偏差。

## 6. 维度表

`dims/` 目录只回答"到底是哪几维"，不含任何数据：

| 文件 | 内容 |
|---|---|
| `dims_1500hz_308.csv` | 308 维：0 基索引、1 基索引、维名、分组、频带上下限 |
| `bands_spec_84.csv` | 84 条谱带，5 Hz → 1500 Hz，含带宽 |
| `bands_env_60.csv` | 60 条包络带，0.5 Hz → 60 Hz |
| `index_map_306_to_308.csv` | 与早期 306 维表的按位置对照 |

随时可用 `pipesel dims --out dims` 重新生成——它是协议常量的纯函数，不可能与代码脱节。

## 7. 仓库结构

```
src/pipesel/        config、mlp_pipeline、dataset、features、splits、model、runner、
                    exp1_greedy、exp2_learncurve、exp3_grid、subsets、verify、report、cli
dims/               308 维维度表与频带表（无数据）
docs/en, docs/zh/   协议、MLP 流程说明、复现指南
tests/              冒烟测试（不需要数据）
```

## 8. 这里没有什么

* 没有实测数据、波形、`features.npz`——`.gitignore` 直接屏蔽 `data/`、`*.npz`、`*.wav`、`runs/`。
* 没有训练好的权重：每个模型几秒就能从零训完，存权重没有意义。
* 没有论文插图：图由 `runs/` 里的 CSV 重新生成。

## 9. 许可

MIT，见 [LICENSE](LICENSE)。

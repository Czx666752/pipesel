# 复现三个实验

## 0. 准备

```bash
python -m pip install -r requirements.txt
python -m pip install -e .
python -c "import torch; print(torch.__version__)"
```

CPU 版 PyTorch 足够：模型是四层 MLP，每次拟合只有 600 行训练数据。不使用 GPU，也不需要 GPU。

## 1. 生成特征表（仅当从原始波形开始）

```bash
pipesel extract --manifest manifest.csv --out-features data/features.npz --workers 8
```

`manifest.csv`：

```csv
path,y,dia,batch
D:/data/DN20/normal/0001.txt,0,DN20,A
D:/data/DN20/foreign/0001.txt,1,DN20,A
```

每个文件是单列文本，一条波形。1200 个文件在 8 进程下约一分钟。提取器最后会打印形状。

如果已经有 `features.npz`，跳过本步，按 [protocol.md](protocol.md) §2 核对结构。

## 2. 实验一 —— 逐维剔除

```bash
pipesel exp1 --data data/features.npz --reps 3 --nproc 20 --tag paper
```

* 模型数：`3 × 308 × 309 / 2 = 142,758`。
* 实测：20 线程笔记本、`--nproc 20` 下 **9–12 小时**。`--reps 1` 约为三分之一，即 3–4 小时。
* 每步开销随列数减少而下降，所以后半程明显快于前半程。
* 抗崩溃：每一步都会刷新 CSV；用同一条命令加 `--resume` 即可从最后一个完成的步继续。

## 3. 关键子集

```bash
pipesel subsets --run runs/<id>
```

只由 `order.csv` 还原出 `04_subsets/checkpoints.csv` 与 `04_subsets/peak25.csv`。几秒钟。

检查点阶梯由协议固定：

```
305, 280, 250, 220, 200, 180, 150, 120, 100, 80, 60, 50, 45, 40, 30, 25, 20, 15, 10, 8, 6, 5, 4, 3, 2, 1
```

它是按 308 维候选池定义的。列数不同的运行（例如 demo，或用了 `--allow-any-dim`）不会产生
检查点；命令会明确写出跳过了多少个，而不是假装它们存在。

## 4. 实验二 —— 学习曲线

```bash
pipesel exp2 --run runs/<id> --nproc 20
```

* 模型数：`50 档 k × reps`（3 次重复为 `150`）。
* 实测：约一分钟。

实验二需要 `04_subsets/peak25.csv`，也就是实验一必须跑到 `d = 25`。若想换一组列，自己写一个
`peak25.csv`（列：`order,idx0,name`）放进该 run 目录即可。

## 5. 实验三 —— 网格

```bash
pipesel exp3 --run runs/<id> --nproc 20
```

* 模型数：`6 × 8 × reps`（3 次重复为 `144`）。
* 实测：约一分钟。
* 若 d=25 列不能在 `1e-4` 内复现实验二，命令以退出码 2 结束。非零退出是真正的失败，不是警告。

## 6. 复验

```bash
pipesel verify --run runs/<id> --samples 20
```

从实验一、三抽样已记录的行重训，写出 `07_verify/verify.csv`，含 `diff` 列。唯一允许的差值是
CSV 的 6 位小数舍入；`max |diff|` 必须小于 1e-6。

## 7. 报告

```bash
pipesel report --run runs/<id>
```

写出 `REPORT.md`：数据投入、剔除摘要、检查点、学习曲线、网格、自校验，以及带 SHA-256 前缀的
完整文件清单。

## 快速冒烟（数值**不可比**）

```bash
pipesel exp1 --data data/features.npz --reps 1 --nproc 4 --stop-after 3 \
             --epochs 50 --tag smoke
```

它只用来验证管道通不通，不产生结果。`--epochs 50` 会让每个 BA 都变；`--stop-after 3` 到不了
d=25 检查点，`pipesel subsets` 会明确报告深层检查点被跳过。

## 硬件说明

| 资源 | 需求 |
|---|---|
| CPU | 1 核也能跑；`--nproc` 取物理核数最划算 |
| 内存 | 整条流水线 < 1 GB（矩阵 1200 × 308 ≈ 1.4 MB） |
| 磁盘 | 3 次重复的实验一约 15 MB（主要是 `candidates.csv`） |
| GPU | 不使用 |

不要把 `--nproc` 设得远高于物理核数：单个拟合很小，超线程主要是在增加缓存压力。

## 常见问题

| 现象 | 原因 | 处理 |
|---|---|---|
| `after dropping (...) the matrix has N columns, the protocol expects 308` | 候选池不同 | 确认无误就加 `--allow-any-dim`，否则重建特征 |
| `not enough samples per diameter` | 某管径正常或异物不足 100 条 | 补数据，或在 `config.py` 改小 `n_test_per_dia_class`（**并在论文里说明**） |
| `checkpoint d=25 missing` | 实验一被提前停止 | 跑完实验一，或自备 `peak25.csv` |
| `self-check FAILED` | 实验二与三用了不同的列或划分 | 对比 `05_exp2/columns.csv` 与 `06_exp3/columns.csv` |
| `verify` 差值非零 | 运行后代码被改动，或 torch 版本数值行为变化 | 重跑该实验；不要混用不同版本的结果 |
| `--nproc` 很高却更慢 | 内存带宽饱和 + 全核降频 | 把 `--nproc` 减半，比较日志里的 models/s |

# data/ — put your own data here, it will never be committed

This directory is ignored by git on purpose: the research data are not
redistributable, and the repository ships without them.

Expected file: `data/features.npz`

| key | shape | meaning |
|---|---|---|
| `X` | `(N, 308)` float | one row per measurement, columns in `dims/dims_1500hz_308.csv` order |
| `y` | `(N,)` int | 0 = normal, 1 = foreign object |
| `dia` | `(N,)` str | `DN20 DN25 DN32 DN40 DN50 DN63` |
| `names` | `(308,)` str | dimension names, same order as the table |

Minimum 100 normal + 100 foreign per diameter.

```bash
pipesel exp1 --data data/features.npz --reps 3 --nproc 20 --tag paper
```

## 中文

本目录不入版本库：研究数据不可再分发，仓库本身不带数据。

需要的文件是 `data/features.npz`，键为 `X / y / dia / names`，列顺序与
`dims/dims_1500hz_308.csv` 一致，每个管径至少 100 条正常 + 100 条异物。

没有数据时先用 `pipesel demo`（合成假数据，验证管道）。从原始波形开始时用
`pipesel extract --manifest manifest.csv --out-features data/features.npz`。

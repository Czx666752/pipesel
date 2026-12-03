# dims — the 308 dimensions, and nothing else

This directory answers one question: **which dimensions does the protocol use?**
It contains no measurements, no statistics computed from data, and no weights.

| file | content |
|---|---|
| `dims_1500hz_308.csv` | `idx0, idx1, name, group, band_lo_hz, band_hi_hz` — the 308 columns in model order |
| `bands_spec_84.csv` | the 84 spectral bands: `band, name_share_P, name_level_L, lo_hz, hi_hz, width_hz` |
| `bands_env_60.csv` | the 60 envelope bands, same columns with `eP`/`eL` names |
| `index_map_306_to_308.csv` | `idx0_old, idx1_old, idx0_new, name, note` — positional mapping from the earlier 306-dimension table |

## Regenerating

```bash
pipesel dims --out dims
```

The tables are a pure function of `src/pipesel/config.py`, so they cannot drift away from
the code. If you change `spec_top_hz` or the band rules, regenerate and commit the diff —
that diff is the honest record of a protocol change.

## Naming

* `P<i>` — share of energy in spectral band `i` (`i` from 0, ascending in frequency)
* `L<i>` — relative level of spectral band `i` (`log10 E` minus its mean)
* `eP<i>`, `eL<i>` — the same two quantities for envelope band `i`
* `spec_*`, `env_*`, `td_*` — nine global spectral, four global envelope and nine
  dimensionless time-domain features

## Two warnings

1. **`P82`/`L82` are not the same quantity as in the 306-dimension table.** The old table
   stopped at 1400 Hz, so band 82 was truncated to 1345.4–1400 Hz (54.6 Hz wide). Here band
   82 is a full 1/12-octave band, 1345.4–1425.4 Hz (80.0 Hz wide), and band 83
   (1425.4–1500 Hz) is new. See `docs/*/protocol.md` §1.1.
2. **`eP59`/`eL59` are in the band tables but not in the model.** They are dropped by
   protocol (59.5–60.0 Hz sits on the envelope filter corner), which is why 310 candidate
   columns become 308 model columns. See §1.2.

## 中文

本目录只回答"到底是哪几维"，不含任何测量数据、不含由数据算出的统计量、不含权重。

* `dims_1500hz_308.csv`：308 维的 0 基/1 基索引、维名、分组、频带上下限。
* `bands_spec_84.csv`：84 条谱带（5 Hz → 1500 Hz），含带宽。
* `bands_env_60.csv`：60 条包络带（0.5 Hz → 60 Hz）。
* `index_map_306_to_308.csv`：与早期 306 维表的按位置对照。

用 `pipesel dims --out dims` 随时重新生成：它是协议常量的纯函数，不可能与代码脱节。

**两个提醒**：① `P82`/`L82` 与 306 维表里同名的两列**不是同一个量**——旧表止于 1400 Hz，
第 82 带被截成 1345.4–1400 Hz（宽 54.6），这里是完整的 1/12 倍频程 1345.4–1425.4（宽 80.0），
另新增第 83 带 1425.4–1500 Hz。② `eP59`/`eL59` 在频带表里存在，但不在模型里——它们按协议被剔除，
所以 310 个候选列变成 308 个模型列。

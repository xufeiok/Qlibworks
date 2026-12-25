# scripts/_archive/oneoff 归档说明

本目录存放**一次性任务脚本**：命名带 `tmp_/fix_/check_/probe_/debug_` 等特征、且在
`py / md / yaml / json / toml / txt / ps1 / bat / sh` 全仓文本中**零引用**。

归档方式为 `git mv`，历史保留；脚本内容未改动。恢复时直接 `git mv` 回原目录即可。

## 归档清单（2026-12-25）

| 归档文件 | 原路径 | 用途（据文件名与内容判断） | 归档依据 |
|---|---|---|---|
| `fix_2024_ohlcv_anomalies.py` | `scripts/data/` | 修 2024 年 OHLCV 异常值的一次性补数脚本 | 零引用 |
| `fix_anomaly.py` | `scripts/data/` | 通用异常修补一次性脚本 | 零引用 |
| `check_t_stat.py` | `scripts/mining/` | 单次 t 统计量检查 | 零引用 |
| `probe_cs_ops.py` | `scripts/mining/` | 截面算子探查（已被 tests/test_mining 的算子测试覆盖） | 零引用 |
| `check_report_detail.py` | `scripts/evaluation/` | 报告明细的一次性巡检 | 零引用 |

## 未归档（有引用，保留在原目录）

| 文件 | 引用方 | 说明 |
|---|---|---|
| `scripts/evaluation/fix_tushare_tail.py` | `runtime/_refresh_unlock_cache_20261212.py` | 被运行时脚本显式调用，移动会断链 |

## 归档判定口径

1. 命名命中 `^(tmp_|fix_|debug_|probe_|check_|quick_|oneoff_|_run|test_)`。
2. 文件 stem 在全仓关键文本中检索，除自身外 **0 命中**。
3. 位于 `scripts/{data,mining,evaluation}` 主流程目录，且未被 `README` / `docs` / `run_*.ps1` / `tests` 引用。

不满足任一条即保留。新增一次性脚本用完请直接放本目录，不要再堆在主流程目录。

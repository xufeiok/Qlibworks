# scripts 目录收敛清单（三档判定）

> 判定时间：2026-12-25。口径：命中一次性命名特征 **且** 全仓关键文本零引用才归入「归档档」。
> 已执行的归档见 `scripts/_archive/oneoff/README.md`。

## 规模基线

| 目录 | py 文件数 | 角色 |
|---|---|---|
| `scripts/data` | 59 | 数据同步 / 补数 / 修数 |
| `scripts/mining` | 35 | 因子挖掘（引擎入口 mine_factors.py、run_fair_ab.py 等） |
| `scripts/evaluation` | 33 | 评测 / 准入 / 仓库统计 |
| `scripts/backtest` | 10 | 回测（tree.py 为唯一主入口） |
| `scripts/training` | 11 | 训练（唯一入口见 `docs/训练入口说明.md`） |
| `scripts/live` | 1 | 实盘目标生成 |

## 一档：保留（主流程唯一入口 / 被引用的支撑脚本）

- `scripts/data/sync.py`（Qlib 数据同步主入口）
- `scripts/mining/mine_factors.py`、`run_fair_ab.py`、`calibrate_multiplicity_gate.py`、`promote_pending.py`、`audit_admitted_factors.py`
- `scripts/evaluation/batch_compute.py`、`batch_eval_4.py`
- `scripts/training/factor_screen.py`、`train_tree-doubao.py`、`train_from_selected.py`、`train_linear.py`、`train_icir.py`
- `scripts/backtest/tree.py`（+ `bt_tree*.py` / `ensemble.py` 等消费 score 的回测变体）
- `scripts/live/generate_tree_targets.py`
- `scripts/evaluation/fix_tushare_tail.py`（被 `runtime/_refresh_unlock_cache_20261212.py` 引用）

## 二档：已归档（5 个，`git mv` 到 `scripts/_archive/oneoff/`）

`fix_2024_ohlcv_anomalies.py`、`fix_anomaly.py`、`check_t_stat.py`、`probe_cs_ops.py`、`check_report_detail.py`
—— 一次性命名 + 全仓零引用，见 `scripts/_archive/oneoff/README.md`。

## 三档：待定（需业务确认后再动，本轮不动）

| 类别 | 现状 | 处理建议 |
|---|---|---|
| 无一次性命名但疑似一次性任务的补数/修数脚本（`scripts/data` 内其余 `sync_*` 变体、`refresh_*`） | 脚本名被 docs 或 run_*.ps1 间接引用，或本身就是运维手册步骤 | 先补 `scripts/data/README.md` 索引，标注"主入口/运维专用/一次性"，再逐条确认删除或归档 |
| `scripts/evaluation` 的历史评测变体（`batch_eval_*.py` 多版本） | 多版本并存，需按 `docs/因子开发管线组织方案.md` 的评测唯一入口收敛 | 先合并到 `batch_eval_4.py`，登记产物差异后再归档旧版 |
| `scripts/mining` 的一次性校准与实验脚本（`*_calib*`、`*_ablation*`） | 部分为研究过程产物，输出在 `outputs/` | 保留到下一次挖掘端里程碑，再按需归档 |

## 四档：根级脚手架清零（2026-12-25 晚执行）

`scripts/` 根目录原有 7 个 `.py`，逐个全仓检索（py/md/yaml/json/toml/ps1/txt，417 个文件）后处置：

| 文件 | 处置 | 依据 |
|---|---|---|
| `build.py`、`builder.py`、`builder_cont.py`、`gen_files.py`、`gen_module.py`、`gen_store.py` | `git mv` → `scripts/_archive/root_scaffolds/` | 仅被两份 docs 盘点记录提名，代码/配置零引用；`gen_store.py` 还是旧 `FactorStore` 类定义的文本副本，易被误当源码 |
| `download_empty_tables.py` | `git mv` → `scripts/data/` | 数据侧工具（ClickHouse 空表抓取），有实际用途，按领域归位 |

结果：`scripts/` 根目录 `.py` 文件数 **7 → 0**，`scripts/data` py 19 → 20。
登记见 `scripts/_archive/root_scaffolds/README.md`。

## 维护规则

- 新增脚本前先判断是否属于主流程入口；一次性任务脚本直接放 `scripts/_archive/oneoff/`。
- 归档统一用 `git mv`，禁止 `rm`；归档目录需在 README 登记原路径与用途。
- 任何脚本被移动前，须先确认 `README` / `docs` / `run_*.ps1` / `tests` / `runtime` 中无路径引用。

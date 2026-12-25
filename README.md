# Qlibworks

A 股多因子量化研究工作区：以 Qlib 为数据/回测内核，DuckDB + Parquet 承载因子仓库，
覆盖 **因子挖掘 → 家族化筛选评测 → 模型训练 → 回测 → 实盘目标生成** 的完整流水线。

## 技术栈

- 语言 / 环境：Python 3.10+（本项目在 `Qlib_env` 虚拟环境运行）
- 数据内核：pyqlib（bin 格式）、ClickHouse（源库）、DuckDB + Parquet（因子仓库/缓存）
- 模型：LightGBM / XGBoost / CatBoost（集成树模型）、线性（ICIR 加权）
- 回测：Qlib Backtest + 自研 Backtrader 适配层

## 目录结构

```
Qlibworks/
├── src/qlworks/          # 库代码（src-layout，可复用逻辑）
│   ├── evaluation/       #   因子评测核心（factor_stats/deep_eval/runner/selector/...）
│   ├── features/         #   特征构建与因子缓存（builder/dataset/factor_cache）
│   ├── factors/          #   因子库管理、合成、注册表视图（registry）
│   ├── models/           #   训练/选择/调参/归因
│   ├── backtest/         #   回测引擎与策略（bt_runner/bt_strategy/industry）
│   ├── data/             #   数据同步（ClickHouse/TDX → Qlib，api）
│   ├── live/             #   实盘目标生成与策略配置
│   ├── processors/       #   因子处理（中性化/正交化/分位标准化）
│   └── core/             #   因子注册表查询（FactorRegistry）
├── scripts/              # 命令行入口（薄层）
│   ├── training/         #   筛选与训练：factor_screen.py（唯一评测入口）、train_* 系列
│   ├── evaluation/       #   批量编排 / 回填 / 生命周期审计
│   ├── backtest/         #   回测脚本（tree/linear/icir/ensemble）
│   ├── data/             #   数据同步与修复
│   ├── live/             #   实盘目标生成
│   ├── registry/         #   元数据升级
│   └── _archive/         #   已废弃脚本归档（保留历史，不参与运行）
├── tests/                # 单元测试（镜像 src 分层）
├── tools/                # 一次性运维工具（数据恢复 / 因子管理）
├── docs/                 # 设计文档、方法论、核查报告
├── outputs/              # 成果输出（outputs/<backtest_results|selection_results>/<脚本名>/<生成时间>/，已 gitignore，可重新生成）
├── factor_data/          # 因子数据（factor_library / factor_sets / raw；仓库/缓存已 gitignore）
└── demos/                # 组件用法示例
```

## 环境准备

```powershell
# 安装为可编辑包（库代码位于 src/）
pip install -e .
# 或使用项目指定的解释器
E:\Conda_env\Qlib_env\python.exe -m pip install -e .
```

需要配置的环境变量（切勿写入仓库）：`TUSHARE_TOKEN`、`CH_HOST` / `CH_PORT` / `CH_USER` / `CH_PASSWORD` / `CH_DATABASE` 等，统一在 `.env` 中维护（已被 `.gitignore` 忽略）。

## 核心运行入口

| 环节 | 入口 | 说明 |
|---|---|---|
| 数据同步 | `python -m scripts.data.sync auto` | ClickHouse → Qlib 内核数据 |
| 因子筛选 / 深评 / 准入 | `python scripts/training/factor_screen.py [--deep-eval] [--admit]` | 唯一评测入口，家族配置驱动 |
| 树模型训练（tree 档案） | `python scripts/training/train_tree-doubao.py` | LGB + XGB + CatBoost 集成，产出 `score_tree.csv`，实盘 tree 档案唯一入口 |
| 精选模型训练（selected 档案） | `python scripts/training/train_from_selected.py` | 产出 `score_tree_selected.csv`，实盘 selected 档案唯一入口 |
| 配置驱动实验（非实盘） | `python scripts/training/train_tree.py` | legacy 实验入口，只吃 `configs/tree_2025.yaml`，产物不进实盘，详见 `docs/训练入口说明.md` |
| 线性训练 | `python scripts/training/train_linear.py` / `train_icir.py` | ICIR 加权线性 |
| 批量评测 | `python scripts/evaluation/batch_eval_4.py` | 多因子批量驱动 |
| 回测 | `python scripts/backtest/tree.py`（另有 `linear.py` / `icir` / `ensemble`） | Qlib Backtest |
| 实盘目标 | `python scripts/live/generate_tree_targets.py` | 生成每日目标持仓 |

> 挖掘端准入门的默认口径、实测判据与开关规范见 `docs/多重检验门口径说明.md`（默认 `--multiplicity-gate none`，不切 `bhy`）。

## 入池因子清单的三种投影（职责分离）

| 文件 | 内容 | 用途 |
|---|---|---|
| `factor_data/registry/candidate_pool.json` | 唯一入池口径：`factors`(admitted) / `watchlist` / `rejected` / `retired` / `stats` | 事实源投影，训练与统计以此为准 |
| `factor_data/factor_sets/mining_admitted_h<horizon>.json` | 按周期分文件的**干净清单**：仅 `admitted` 且通过 2023 前自动审计 | 训练脚本 `--factor-set` 唯一输入 |
| `factor_data/factor_library/mining_admitted.yaml` | **归档兼容投影**：含 `admitted` 与 `retired`（`status` 标记）全部定义 | 仅用于定义/血缘追溯，不是训练清单 |
| `factor_data/factor_library/mining_admitted_active.yaml` | 归档兼容投影的 active 版：仅 `admitted` | 需要"只看当前在池"时使用，由 `export_admitted_factor_set.py --active-archive` 生成 |

- `mining_admitted.yaml` 会保留 `status: retired` 条目（例如 `M_D9D1045C`、`M_52ECEE13`），按 `status == admitted` 过滤才是当前入池数；不要把它的条目数当作入池数。
- 干净清单与 active 版由统一资产目录 `factor_data/mining/trials.db` 的 `factor_assets` 生成，入池/退役后自动刷新。
- **候选池方向溯源**：`candidate_pool.json` 的 `factors`（admitted）条目必须同时具备合法 `direction`、`expected_direction` 与 `direction_source`，且方向一致；缺字段或冲突在写入/导出前 fail-closed。合法来源为 `pre_evaluation_metadata`、`pre_evaluation_hypothesis` 与历史回填专用 `unknown_backfill`。当前 13 条历史记录的数据库中未保存原始来源标记，统一保守标为 `unknown_backfill`，未伪装为评估前假设。
- **资产目录读取失败显式化**：`pool_reconcile.py` 默认在目录读取失败时显式报错，仅 `--allow-catalog-fallback` 才回退 YAML 并打印 WARNING；`audit_admitted_factors.py` 的目录读取/因子集刷新失败同样默认报错，仅显式开关允许 WARNING 续跑；`sync_asset_catalog.py` 不静默降级。

## 统计与审计口径

- **Alpha 入池数**：`run_daily.py` 汇总里的 `alpha_admit` 已排除 `risk` 家族与 `risk_staged` 资产
  （ledger `admit` 会包含已转入 `mining_risk_candidates.json` 的 risk 因子，例如 `M_D9D1045C`）。
  当前值：`admit_raw=11`、`excluded_risk=[M_D9D1045C]`、`alpha_admit=10`，与 `candidate_pool.factors` 一致。
- **候选池拒绝口径**：`rejected` 按**确定性主失败原因互斥分区**——多关同败时按
  `corr > marginal > direction` 取首个失败项，`skipped=True`/无检查记录归入 `rejected_other`，
  保证 `rejected_corr + rejected_marginal + rejected_direction + rejected_other == rejected_total`
  （实现：`candidate_pool.rejected_stats_breakdown`，候选池与目录投影共用同一实现）。
  当前值：`rejected_corr=6`、`rejected_other=2`、`rejected_total=8`。
- **registry.json 口径同源**：`meta` / `factors` / `family_map` 三处由 `factor_assets`
  统一重建（`factor_registry.reconcile_registry_entries`）：因子全集以资产目录为准，
  既有同 name 条目的评测字段保留、家族字段由资产目录覆盖，不在资产目录中的历史评测条目被清理；
  随 `scripts/mining/sync_asset_catalog.py --sync-projections` 刷新。当前值：62 个因子，
  `family_count={momentum_price:34, other:5, quality:5, risk:11, value:7}`，`count_source=factor_assets`。
- **OOS 处置**：2023+ 样本外转「需处理」= 进人工复核清单
  `factor_data/reports/admitted_audit/oos_review_watchlist.json`，**保留在候选池**（可降权），
  不自动退役（避免用测试期数据剔除造成选择偏差）；周期刷新入口
  `python scripts/mining/audit_admitted_factors.py --review-only`（不重算、不依赖新挖掘）。
  人工复核完成后用 `--close-review <因子名> [...] --close-note '<结论>'` 显式关闭条目：
  幂等、移入清单 `closed` 区保留追溯、不修改候选池也不自动退役；已关闭条目不会被后续审计
  重新登记。建议调度（未内置定时任务）：每日盘后或每周一开盘前跑一次 `--review-only`（秒级只读），
  `--close-review` 按人工复核结论单独执行。
- **审计增量缓存**：`audit_admitted_factors.py --incremental` 的暴露/OOS 缓存签名升至 `exp_v2`/`oos_v2`，
  键内含实际股票池（`--instruments`）与 `qlib_source_signature`，换池或 Qlib 数据重物化后旧审计结果
  自动失效（旧 `exp_v1`/`oos_v1` 记录一次性重算）。
- **报告归档**：同一因子只保留最新报告，旧时间戳报告移入 `factor_data/reports/_archive/<tier>/`
  （不删除）；审计快照保留最新 3 组。移动走 `os.link` 原子占位后删源，并发/重复归档不会覆盖历史文件
  （硬链接不可用时退化为带唯一后缀的目标名）；重跑时若发现源与归档位同 inode（上次 link 后、删源前崩溃），
  会清理残留源文件完成归档，而非跳过留下双链接。实现见 `src/qlworks/evaluation/report_archive.py`。
- **准入前审计（默认开启，可显式关闭）**：`factor_screen.py` 的 `--admit/--admit-only` 默认先跑
  价格暴露/同质门（表达式级缓存，实测 7 个候选冷启动 2.0s、缓存命中 0.0s），未过门因子在入池前拦下；
  显式 `--no-pre-admit-audit` 可关闭这道门，准入退回原三关口径（DSHPro 2026-12-21 裁决默认开启）。
  实现见 `src/qlworks/evaluation/pre_admit_audit.py`。
  口径要点：暴露缓存键含实际 `instruments` 股票池（`--pool` 指定值优先，否则取配置默认）与
  `qlib_source_signature`（日历/股票池/字段 bin/标签管线源码），换池或数据源重物化后旧缓存自动失效；
  同质门 **fail-closed**——相关矩阵缺失、为空或计算异常时阻断并给出原因（组内仅 1 个候选时无配对，
  显式标记 `not_applicable` 放行）；暴露面板结束日由 `ADMISSION_CUTOFF_DATE` 派生（截止日前一天），不硬编码。
- **组合净边际默认值校准**：`scripts/research/calibrate_portfolio_net_marginal.py` 在
  `ADMISSION_CUTOFF_DATE` 前按 horizon purge 标签并对真实候选池执行时间分块审计，复用生产
  `evaluate_portfolio_net_marginal` 与资格/成本实现。最新摘要见
  `docs/reports/portfolio_net_marginal_calibration.json` / `.md`；报告 `source_paths` 与
  `source_inventory.path` 统一使用相对仓库根目录的 POSIX 路径（跨盘外部路径保留 POSIX 绝对路径）。
  当前仅 8 个 5 日、5 个 20 日准入因子，低于每 horizon 20 个的可信门槛，结论为
  `insufficient_sample` 并保持现有保守默认值。

## 测试

```powershell
python -m pytest tests -q
```

`tests/test_mining` 覆盖挖掘端（生成器/语法/账本/公平 A/B/准入/算子语义），用例随迭代增长，以 `python -m pytest tests/test_mining -q` 的实际输出为准（不在文档里硬编码用例数，避免数字过期）。
相关配套套件：`tests/test_evaluation/test_admit_logic.py`、`tests/test_evaluation/test_warehouse_meta_schema.py`、
`tests/test_training/test_factor_monitor_selection.py`、`tests/test_training/test_pit_filter.py`。

（测试依赖 `pytest`；若目标环境未安装，可先 `pip install pytest`。）

## 数据与运行时产物

- 版本库只保存**代码、配置与因子定义（yaml/json）**；
- 因子仓库（`factor_data/warehouse|cache|registry|reports|qualified_factors`）、
  Qlib 数据（`qlib_data/`）、运行产物（`runtime/`、`mlruns/`、`bt_output/`）均已在
  `.gitignore` 中排除，可本地重建，不入版本库。

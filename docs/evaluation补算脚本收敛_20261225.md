# evaluation 补算脚本收敛结论（2026-12-25）

## 一、结论先行

**"把 9 个补算脚本合并成 `batch_compute.py` 单入口"不成立**，本轮改为
**分类归档 + 职责边界写清**：归档 6 个迁移期救援脚本，保留 3 个各司其职的入口。
理由不是"懒得合并"，而是这 6 个脚本用的不是同一套计算后端（详见第三节）。

## 二、9 个脚本的真实关系（不是参数变体）

| 脚本 | 行数 | 计算后端 | 目标 | 与 batch_compute 的关系 |
|---|---|---|---|---|
| `batch_compute.py` | 489 | ClickHouse `daily_prices`/`daily_indicators`/`financial_indicators` | 单/多/全/分类/批量/增量/插值/覆盖/元数据注入/状态 | **现役唯一批量入口** |
| `fill_factor.py` | 176 | 复用 store 计算 | 单因子补日期段、补股票列表、整因子重建 | 能力不重叠，保留 |
| `re_evaluate.py` | 257 | 仓库数据评测流水线 | 重评 + 生命周期审核（`--factor/--all/--layer/--pool/--force-compute`） | 不负责计算，保留 |
| `batch_compute_missing.py` | 70 | 绕开 `FactorLibraryManager` 直读 YAML | 补 GTJA191 缺失 14 个 | **迁移期救援，已归档** |
| `batch_recompute_bad.py` | 82 | ClickHouse + YAML 表达式 | 重算 `BAD_FACTORS` 14 条异常 | 同上 |
| `compute_all_missing.py` | 297 | **DuckDB CTE 分解嵌套窗口** | 复杂 Alpha 补算 | 同上（第三套后端） |
| `compute_missing_qlib.py` | 157 | **Qlib `D.features`** | 复杂 Alpha 补算 | 同上（第四套后端） |
| `compute_missing_qlib_direct.py` | 240 | Qlib `D.features` + 表达式改写（`Rank→Rank(X,1)`、`Ts_Max→Max` 等） | 同上 | 同上 |
| `compute_alphas_qlib.py` | 147 | Qlib `D.features`（更早版本，输出 `meta.json`） | 同上 | 同上 |

四个不同后端塞进一个脚本，只会把 489 行变成 1500 行并让故障面扩大，收益为零。

## 三、归档依据（逐条可核）

1. **共用已归档的字典时代资产**：6 个脚本全部以
   `factor_data/factor_library/archive/gtja191_factor_dictionary.yaml` 为唯一清单来源。
2. **全仓交叉引用为零**：py/md/toml/yaml/txt/ps1/bat 扫描里只被自身与两份结构文档提到。
3. **目标因子现状（只读核对 `warehouse_status.json`）**：字典 191 个因子中
   `metadata_only 178`、`ok 11`、不在 warehouse 2（`Alpha30`、`Alpha69`）。
   即 178 条空因子是"数据现实"而非脚本能解决；178 条 `metadata_only` 与项目已有
   观察项「502/560 metadata_only 属数据现实非缺陷」一致。
4. **现役入口健康**：`batch_compute.py --status` 实跑通过（股票池 main_board 3489 只，
   `Alpha105` 起止 2010-01-04~2026-12-11 共 1051 万行、`Alpha132` 等 2020 起 525 万行），
   ClickHouse 通路正常。

## 四、本轮做了什么

| 动作 | 路径 | 内容 |
|---|---|---|
| 归档 | `scripts/_archive/evaluation_rescue/`（6 个 py + README） | `git mv` 保留历史；README 记录每个脚本的原始目标、后端与恢复方式 |
| 保留 | `scripts/evaluation/batch_compute.py`、`fill_factor.py`、`re_evaluate.py` | 三个入口职责在 README 与本文档写清，不再互相替代 |
| 目录变化 | `scripts/evaluation` py 32 → 26 | 主流程目录不再混入迁移期救援 |

## 五、若真要动那 178 个 `metadata_only`（后续建议，未执行）

1. 先分层：哪些表达式在 Qlib 字段体系下**可表达**（走 `factor_store` 的 NativeBackend 计算），
   哪些必须依赖 ClickHouse 侧已有物化（走 `batch_compute --factor/--all`）。
2. 用一个清单驱动的补算脚本（读 `warehouse_status.json` 的 `metadata_only` 名单 + 每条的
   `expr`），而不是六份写死列表的脚本。
3. 补齐后跑一次 `re_evaluate.py --all` 更新等级与生命周期，再进 `audit_admitted_factors`。

## 六、验证命令

```powershell
cd E:\Quant\Qlibworks; $env:PYTHONPATH="E:\Quant\Qlibworks\src"
& "E:\Conda_env\Qlib_env\python.exe" scripts\evaluation\batch_compute.py --status
& "E:\Conda_env\Qlib_env\python.exe" -m pytest tests\test_evaluation -q
```

# scripts/_archive/evaluation_rescue 说明

本目录存放**GTJA191 / 计算结果迁移期的一次性救援脚本**（2026-12-25 归档），
它们不是 `batch_compute.py` 的参数变体，而是三套并行计算后端的临时实现：

| 脚本 | 原始目标 | 计算后端 | 唯一数据源 |
|---|---|---|---|
| `batch_compute_missing.py`（70 行） | 补算 GTJA191 中缺失的 14 个因子 | 绕开 `FactorLibraryManager` 直接读 YAML | `factor_library/archive/gtja191_factor_dictionary.yaml` |
| `batch_recompute_bad.py`（82 行） | 重算 warehouse 中 14 条数据异常因子（`BAD_FACTORS` 硬编码） | ClickHouse + YAML 表达式 | 同上 |
| `compute_all_missing.py`（297 行） | 用 DuckDB CTE 分解嵌套窗口函数补算复杂 Alpha | DuckDB + `FactorStore` | 同上（另含 `momentum_price_factors.yaml`） |
| `compute_missing_qlib.py`（157 行） | 用 Qlib 原生路径补算剩余复杂 Alpha | Qlib `D.features` | 同上 |
| `compute_missing_qlib_direct.py`（240 行） | 同上，另带 `Rank→Rank(X,1)`、`Ts_Max→Max` 等表达式改写 | Qlib `D.features` | 同上 |
| `compute_alphas_qlib.py`（147 行） | 同上（更早的版本，输出 `meta.json`） | Qlib `D.features` | 同上 |

## 归档依据（不是"零引用"就删，而是口径判断）

1. **不属于同一工具的参数变体**：六个脚本分别对接 ClickHouse / DuckDB-CTE / Qlib 原生三套后端，
   把它们"合并进 batch_compute"等于在一个 489 行的脚本里塞三套后端，收益为零、风险极高，
   与 AGENTS.md「最小精确改动」冲突，故**不做合并**。
2. **共用已归档的字典时代资产**：六个脚本全部以
   `factor_data/factor_library/archive/gtja191_factor_dictionary.yaml` 为唯一清单来源，
   该字典本身已在 `archive/` 命名下，属历史资产。
3. **目标因子仍为空，但补算路径已被现役链路覆盖**：只读核对 `warehouse_status.json`，
   字典 191 个因子现状为 `metadata_only 178 / ok 11 / 不在 warehouse 2（Alpha30、Alpha69）`；
   现役 `batch_compute.py`（ClickHouse，支持 `--factor/--all/--category/--batch/--append/--insert/--overwrite/--inject-meta/--status`）
   已能承接可算部分。
4. **全仓交叉引用为零**：py/md/toml/yaml/txt/ps1/bat 扫描中，六个脚本只被自身与两份文档提到。

## 保留未归档（各司其职，不合并）

| 脚本 | 职责 | 为何保留 |
|---|---|---|
| `batch_compute.py` | **唯一批量计算入口**（ClickHouse，单/多/全/分类/批量/增量/插值/覆盖/元数据注入/状态） | 现役主入口 |
| `fill_factor.py` | 单因子补日期区间、补股票列表、整因子重建 | `batch_compute` 无"按股票补"与"按日期段补洞"能力 |
| `re_evaluate.py` | 仓库数据重评 + 生命周期审核（`--factor/--all/--layer/--pool/--force-compute`） | 评测链路入口，与计算无关 |

## 恢复方式

`git mv scripts/_archive/evaluation_rescue/<file> scripts/evaluation/<file>` 即可；
若确实要补 GTJA191 的 178 个 `metadata_only` 因子，先判断走 `batch_compute.py`
（ClickHouse 路径）还是重写 Qlib 后端，不要直接复活这六个脚本。

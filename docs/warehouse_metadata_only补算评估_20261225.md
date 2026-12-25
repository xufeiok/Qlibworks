# warehouse `metadata_only` 补算评估（2026-12-25）

## 一、结论先行
- **不建议全量补算**。当前 502 条 `metadata_only` 不是"算不出来"，而是归档逻辑**主动删除**了数据文件：`meta.json` 里 `storage_state="metadata_only"`、`data_retained=false`、`data_removed_reason="未被准入/训练集合/风控池选为正式资产"`，原体积记在 `archived_data_bytes`。补算等于把这些被主动淘汰的数据反向拉回来，**重新占用 6.85GB 磁盘**，并消耗 ClickHouse/Qlib 算力，收益仅"理论上可复查"。
- 清单已落成机器可读形式：`scripts/evaluation/plan_metadata_backfill.py` → `outputs/metadata_backfill_plan.csv`（502 行，含补算路径与体积）。
- 若确有复查需求，**按需单条补**（`--path native` + 指定因子名），而不是整批补。

## 二、实测分布（2026-12-25）
| 指标 | 数值 |
|---|---|
| warehouse 因子总数 | 560 |
| `ok`（数据在库） | 58 |
| `metadata_only`（仅元数据） | 502 |
| 其中可走 native（有 qlib 表达式） | 414 |
| 其中无法补算（无任何表达式，需人工重写） | 88 |
| 被删数据体积合计 | 6853.6 MB |
| 归档时间 | 2026-12-19 20:21:00（同批） |

GTJA191 字典（`factor_data/factor_library/archive/gtja191_factor_dictionary.yaml`，191 条）对账结果：`metadata_only 178 / ok 11 / 不在 warehouse 2（Alpha30、Alpha69）`——即字典里绝大多数条目也处于"元数据在、数据已删"状态。

## 三、为什么是"主动删除"而不是"缺数据"
`src/qlworks/evaluation/factor_store.py` L1370-1410 的归档分支：因子经深评后未进入准入池 / 训练集合 / 风控池的，会把 `data_path.unlink()` 并同步 `warehouse_status.json`，只在 meta 里留尺寸与原因。这是有意的存储治理（避免 500+ 条未采用因子长期占盘），不是故障。

因此：
- **补算 = 逆着治理决策走**，除非该因子确实要进入下游（入池、训练、归因）。
- 补算后的数据若再次落选，会被同一段逻辑**第二次删掉**——除非同时改归档策略，否则做了也留不住。

## 四、如果要做，怎么做（三条通路）
1. **native（414 条）**：走现役 Qlib/NativeBackend 链路，最可审计。入口 `scripts/evaluation/fill_factor.py`（单因子补日期段 / 补股票 / 整因子重建），表达式取 YAML 的 `expression.qlib`。
2. **ch（只给 duckdb 表达式）**：走 `scripts/evaluation/batch_compute.py`（ClickHouse `192.168.10.102:18123`），需确认该因子的 SQL 在 DuckDB 侧完整实现（GTJA191 字典里部分 SQL 标注未实现）。
3. **unknown（88 条）**：没有表达式，只能人工重写后重新走挖掘链——不属于"补算"，属于"重做因子"。

## 五、可复现命令
```powershell
cd E:\Quant\Qlibworks
$env:PYTHONPATH = "E:\Quant\Qlibworks\src"
# 全量清单（只读，不写库）
& "E:\Conda_env\Qlib_env\python.exe" scripts\evaluation\plan_metadata_backfill.py --out outputs\metadata_backfill_plan.csv
# 只看可走 native 且体积最大的 20 条
& "E:\Conda_env\Qlib_env\python.exe" scripts\evaluation\plan_metadata_backfill.py --path native --min-mb 20 --limit 20
```

## 六、建议处置（待用户拍板）
- 默认不做批量补算，保留 planner 作为随时可查的清单工具；
- 需要复查某因子时：`fill_factor.py` 单条重建，补完立刻让它进入准入/训练/风控之一，否则会被再次归档删除；
- 若确认要"长期留存元数据 + 数据"，应改的是**归档策略**（例如按家族保留 top-N、或对 GTJA191 字典整批 pin 住），而不是补算一次。

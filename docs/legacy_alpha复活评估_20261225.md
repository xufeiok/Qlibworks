# legacy alpha 复活评估：A 类机械翻译的实测结论（2026-12-25）

**结论：109 条不可解析条目里，机械翻译能"翻译 + 解析 + 通过 `grammar.validate`"的是 0 条。**
瓶颈不在书写法，而在引擎的搜索空间约束（窗口白名单、复杂度上限、字段注册表）与历史条目的语义残缺。

## 一、判定分布（全库实测，静态判定：解析 + validate）

| 文件 | NOVALID（翻译成功但校验不过） | FAIL（无法机械翻译） |
|---|---:|---:|
| `gtja191_factor_dictionary.yaml` | 25 | 16 |
| `momentum_price_factors.yaml` | 25 | 13 |
| `sentiment_factors.yaml` | 0 | 22 |
| `risk_factors.yaml` | 0 | 4 |
| `quality_factors.yaml` | 0 | 2 |
| `quality_factors_before_merge_20261215.yaml` | 0 | 2 |
| **合计** | **50** | **59** |

| 原因归类 | 条数 |
|---|---:|
| 语法畸形或 CH 口径（`CH:` 前缀、括号不配对、写法残缺） | 28 |
| 内联变量（DTM / DBM / LD / HD / TR / HGIH，需人工展开定义） | 21 |
| 窗口不在白名单（`Sum 6`、`Mean 40`、`DecayLinear 9` …） | 18 |
| 窗口白名单 + 复杂度上限（深度 >5 或节点 >12） | 10 |
| 原式残缺（含中文说明，如"公式有部分缺失 有调整"） | 10 |
| 窗口白名单 + 字段未登记（`$vwap`） | 6 |
| 复杂度上限 | 6 |
| 复杂度上限 + 输出档位不足（`Lt` 只出 0/1） | 4 |
| 窗口白名单 + 字段未登记 + 复杂度上限 | 4 |
| 字段未登记（`$vwap`）+ 量纲混杂（price×price） | 2 |

## 二、两类硬约束（为什么"翻译成功"也进不了生产链路）

1. **窗口白名单**：算子只允许 `5 / 10 / 20 / 60 / 120 / 250` 六个窗口（`operator_spec` 的 `allowed_windows`），而 GTJA191 大量用 `2 / 6 / 8 / 9 / 12 / 13 / 14 / 15 / 19 / 30 / 32 / 40 / 50 / 100 / 126`。
2. **复杂度与字段**：`validate` 限制深度 ≤5、节点 ≤12；`$vwap` 是 qlib 原生有、但**本项目字段注册表里没有登记**的字段（注册表 30 个字段中无 `$vwap`），凡用 vwap 的条目一律"未登记字段"。

这两条不是 bug，是挖掘搜索空间的设计门槛；要复活就必须改政策（放宽窗口集合 / 登记 `$vwap`），会改动搜索空间版本与账本可比性。

## 三、A 类明细（`gtja191` 41 条，按主因归组）

`momentum_price_factors.yaml` 里那 38 条与 `gtja191` **同名同式重复**（同一条 Alpha 在动量库又导了一份），结论一致，不重复列。

| 判定 | 主因 | 条数 | 因子 |
|---|---|---:|---|
| NOVALID | 窗口不在白名单（6/8/12/13/16/19/25/32/40/100 等） | 19 | Alpha17、25、3、4、55、56、59、91、98、108、111、115、117、121、127、131、137、163、173 |
| NOVALID | 复杂度超上限（深度>5 / 节点>12 / 输出档位不足） | 5 | Alpha10、19、60、171、185 |
| NOVALID | `$vwap` 未登记字段（部分实测覆盖 0%） | 1 | Alpha13 |
| FAIL | 内联变量需人工展开（DTM / DBM / LD / HD / TR / HGIH） | 3 | Alpha69、172、186 |
| FAIL | 外部指数 / 递归 / 非本引擎算子 / 原式残缺 | 13 | Alpha2、30、75、116、143、146、149、159、166、170、181、182、190 |

其中 `Alpha13`（`Sqrt($high*$low) - $vwap`）、`Alpha17`、`Alpha121`、`Alpha131`、`Alpha163` 在真实面板上覆盖率为 0%，就是因为 `$vwap` 未登记、取数时被当未知字段丢弃。

完整逐条（含机械翻译结果与实测覆盖）见脚本输出：
`& "E:\Conda_env\Qlib_env\python.exe" scripts\library\translate_legacy_alphas.py`

## 四、这次交付了什么

| 交付物 | 作用 |
|---|---|
| `src/qlworks/mining/legacy_alpha.py` | 机械翻译器：`^`→`Power/Sqrt`、`==`→`Eq`、`&`/`\|`→`And/Or`、`.*`/`./`、`Ts_*` 时序别名、`Rank`→`CSRank`、隐式乘法；内联变量/外部数据/残缺式显式拒绝 |
| `scripts/library/translate_legacy_alphas.py` | 只读判定报告脚本，逐条打印 PASS / NOVALID / FAIL 与原因 |
| `tests/test_mining/test_alpha_translate.py` | 12 条映射单测 + 5 条拒绝用例，保证映射规则不漂移、翻译产物必可解析 |

翻译成功且有实测覆盖的 25 条（gtja）在真实面板上覆盖 69%~100%，说明**数值能算**，只是被政策门槛挡住。
这意味着若未来放开窗口集合，这批条目可以立刻接上，不用重做翻译。

## 五、三条可选路径（都需要你拍板）

| 路径 | 动作 | 代价/风险 |
|---|---|---|
| A1 放开窗口集合 | 给 `allowed_windows` 增加 2/6/8/9/12/13/… 常用窗 | 搜索空间与 `search_space_version` 变化，账本可比性、因子指纹需重算；挖掘成本上升 |
| A2 登记 `$vwap` | **已于 2026-12-25 落地**，见第八节 | 搜索空间快照与指纹变化（31 字段池） |
| A3 人工重写 21 条内联变量 | 把 DTM/DBM/LD/HD/TR 的定义展开进表达式 | 需逐条核对语义，属人工工作量；本轮不做 |

## 六、附带发现

`momentum_price_factors.yaml` 有 38 条与 `gtja191_factor_dictionary.yaml` 同名同式的重复导入条目，`sentiment_factors.yaml` 22 条全部是 ClickHouse 口径（`money_flow.*` / `daily_indicators.*`，qlib 无此字段）。前者建议去重，后者需先决定是否把这批字段纳入原生注册表。

## 八、A2 落地记录（2026-12-25）

**范围修正**：`$vwap` 并不是"qlib 原生已有、只是没登记"——`qlib_data/features/*/` 里根本没有 `vwap.day.bin`，qlib 只会返回全 NaN 列（这正是那几条 vwap 因子实测覆盖 0% 的真因）。所以 A2 拆成两步：**先物化数据，再登记字段**。

1. **物化**：新增 `scripts/data/dump_vwap.py`，按与 `fill_close_open.py` 完全一致的前复权口径派生
   ```
   vwap = amount * 10 / vol * adj_factor / adj_latest
   ```
   量纲经实测确认：ClickHouse `daily_prices.amount` 为千元、`vol` 为手，`close/(amount/vol)` 比值中位 **10.006**，故系数取 10。
   结果：**3422 只标的写入 `vwap.day.bin`**（0 失败，64s）；抽样 `vwap/close` 比值中位 **1.0000**、5%~95% 分位 0.987~1.012，证明与 `$close` 同量纲同复权口径。
2. **登记**：`factor_data/field_registry.yaml` 增加 `$vwap`（source qlib、dim price、freq d、unit 元、available true）。数值字段 **27 → 28**。
3. **快照同步**（`search_space_version` 随字段池变化，必须同步）：
   | 项 | 旧 | 新 |
   |---|---:|---:|
   | level1 | 3861 | **4004** |
   | total | 208,683,189 | **224,428,204** |
   | 指纹（cs=False） | 7471bdd4186c | **5ebf163699d9** |
   | 指纹（cs=True） | 4658167ff0cc | **d73218aae2bf** |
   三个既有快照测试（`test_p0_operator_expansion` / `test_cs_size_neutral` / `test_operator_batch3`）已按上表更新并注明原因。
4. **实测效果**：真实面板上 `$vwap` 覆盖 **67.5%**（与 `$close` 一致）；`($vwap-$close)/$close`、`($vwap-Mean($vwap,20))/Mean($vwap,20)` 校验 0 错误、覆盖 67.5%。`gtja191` 里原本"未登记字段"的 5 条 vwap 条目，判定原因已收敛为纯窗口/量纲问题（Alpha13 剩"price×price 量纲混杂"，Alpha17/121/131 剩窗口越界，Alpha163 剩量纲+复杂度）。
5. **收益评估（诚实结论）**：A2 让"vwap 字段可用、数据齐备"，但**没有把任何条目变成 PASS**——它们仍卡在窗口白名单与复杂度上限。所以 A2 的价值是"消除一处数据缺口 + 让后续放开窗口时能立刻用上"，不是"救活 6 条因子"。若要真正让这批条目进链路，仍需 A1。

## 七、验证方式

```powershell
cd E:\Quant\Qlibworks
$env:PYTHONPATH="E:\Quant\Qlibworks\src"
& "E:\Conda_env\Qlib_env\python.exe" -m pytest tests\test_mining\test_alpha_translate.py -q   # 12 passed
& "E:\Conda_env\Qlib_env\python.exe" -m pytest tests\test_mining\test_field_registry_vwap.py -q  # 3 passed
& "E:\Conda_env\Qlib_env\python.exe" scripts\library\translate_legacy_alphas.py            # 109 条逐条判定
& "E:\Conda_env\Qlib_env\python.exe" scripts\data\dump_vwap.py --codes 000001.sz            # 物化 + 比值比对
```


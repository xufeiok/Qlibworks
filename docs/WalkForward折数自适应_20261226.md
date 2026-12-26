# Walk-Forward 折数按可用时长自适应（2026-12-26）

## 一句话结论

`min_windows=2` 的硬门槛在隔离窗口（2020-01-01~2022-12-31，约 735 个交易日）上必然 fail-closed：标准配置 `train=18月/valid=12月/step=12月`（378/252/252 天）只能切出 1 折。现在折数方案按可用时长自适应收缩（验证段 21 天步长向下试探，训练段按固定比例同步收缩），735 天可切 2 折；真实准入链上 CORD20 的 `walk_forward_check` 已由 fail-closed 变为 `通过: ICIR=8.678, 方向兑现=70.9%, 窗口=2`。

## 问题定性

| 项 | 事实 |
|---|---|
| 门槛 | `check_walk_forward_gate(min_windows=thresholds["min_wf_windows"]=2)` |
| 隔离窗口 | 2020-01-01 ~ 2022-12-31，735 个交易日 |
| 标准配置 | `wf_train_months=18`(378) / `wf_valid_months=12`(252) / `wf_step_months=12`(252)，`purge=5` / `embargo=10` |
| 可切折数 | 1（第 2 折验证段右端越界） |
| 后果 | 任何因子在隔离窗口上都拿不到"窗口≥2"，WF 门槛对全部因子统一 fail-closed，准入链事实上停摆 |

这不是因子质量问题，是**窗口布局与样本长度的算术矛盾**。原来的方案是把样本拉长（换隔离窗口），但那会改动评测口径基线（历史 IC 全部要重算），代价远大于收益。

## 实现

新增模块级函数 `plan_walk_forward_windows`（`src/qlworks/evaluation/runner.py` 顶端）：

```text
plan_walk_forward_windows(total_days, train_days, valid_days, step_days,
                          purge_days, embargo_days, min_folds, min_train_days,
                          min_valid_days, adaptive)
→ (windows_pos, fold_plan)
```

算法：

1. `adaptive=False` 或标准配置已满足 `min_folds` → 原样返回标准布局（`mode="default"`），行为与历史完全一致；
2. 否则验证段长度按 21 个交易日向下试探收缩（`min_valid_days=63` 为下限），训练段按 `train_days/valid_days` 固定比例同步收缩（不低于 `min_train_days=252`），步长取验证段长度使验证段互不重叠，purge/embargo 一律保留；
3. 返回"满足折数前提下验证段最长"的方案（`mode="adaptive"`）；
4. 样本过短无解 → `mode="insufficient"`、`n_folds=0`，**不伪造折数**。

`walk_forward_evaluate` 改用该函数，并把方案落盘到 `walk_forward.fold_plan`（`mode/train_days/valid_days/step_days/n_folds/min_folds/total_days`）。无可用外推窗口时也写入 `fold_plan` 且 `n_evaluated=0`，便于审计区分"样本太短"与"因子不稳"。

配置（`src/qlworks/evaluation/config.py`）新增 4 个字段：

| 字段 | 默认 | 含义 |
|---|---|---|
| `wf_adaptive_folds` | `True` | 折数不足时是否自适应收缩 |
| `wf_min_folds` | `2` | 折数下限（即原 `min_windows` 口径） |
| `wf_min_train_days` | `252` | 收缩后训练段下限 |
| `wf_min_valid_days` | `63` | 收缩后验证段下限 |

`check_walk_forward_gate`（`factor_stats.py`）折数不足时的说明追加折数方案文本（当前几折、需要几折、收缩后能到几折），让失败原因可读。

## 实测布局

| 样本天数 | mode | 折数 | 布局 |
|---|---|---|---|
| 735（当前隔离窗口） | adaptive | 2 | train=315 / valid=210 / step=210；第 1 折 train[0,309]、valid[325,534]；第 2 折 train[210,519]、valid[535,734] |
| 500 | adaptive | 2 | train=252 / valid=105 |
| 1250 | default | 3 | 标准 378/252/252 |
| 250 | insufficient | 0 | 无可用外推窗口 |

复现命令：

```powershell
cd E:\Quant\Qlibworks
$env:PYTHONPATH="E:\Quant\Qlibworks\src"
& "E:\Conda_env\Qlib_env\python.exe" -X utf8 <workspace>\wf_plan_check.py
```

## 真实准入链验证

单因子 `--admit`（CORD20，日志 `runtime/logs/factor_screen_20261226_151113.log`）：

- `walk_forward_check`：由 fail-closed → `通过: ICIR=8.678, 方向兑现=70.9%, 窗口=2`
- `marginal_check`：真实负边际 `−1.291`
- `failure_class`：`negative_marginal`
- 去向：watchlist（`added_to_watchlist_at: 2026-12-26T15:18:03`）

也就是说，WF 死门解除后，挡住 CORD20 的只剩它自己的真实负边际——门禁恢复成"能判"状态，而不是"一律判死"。

透视表：`factor_data/registry/candidate_pool.json` 里该条目的 `walk_forward_check.detail`。

## 护栏

`tests/test_evaluation/test_walk_forward_folds.py`，12 条：

1. 默认标准配置不收缩（`adaptive=False` 或已达标时行为不变）；
2. 735 天收缩为 2 折；
3. 收缩后的段长不越界（`train+valid ≤ total_days`）；
4. 验证段两折不重叠；
5. 短样本不伪造折数（`insufficient` 时 `n_folds=0`）；
6. 非自适应保持原行为；
7. 门槛文案包含折数方案。

运行：

```powershell
$env:PYTHONPATH="E:\Quant\Qlibworks\src"
& "E:\Conda_env\Qlib_env\python.exe" -m pytest tests\test_evaluation\test_walk_forward_folds.py -q
```

## 已知未决

`wf_icir = wf_mean/wf_std*sqrt(252)` 在日频 IC 序列上给出 8.678 这类大数值，是既有年化口径问题（本轮未改，属独立议题）。

## 改动位置

| 文件 | 改动 |
|---|---|
| `src/qlworks/evaluation/runner.py` | 新增 `plan_walk_forward_windows`；`walk_forward_evaluate` 接 `fold_plan` |
| `src/qlworks/evaluation/config.py` | 4 个 WF 配置字段 |
| `src/qlworks/evaluation/factor_stats.py` | 门槛说明带折数方案 |
| `tests/test_evaluation/test_walk_forward_folds.py` | 12 条护栏 |

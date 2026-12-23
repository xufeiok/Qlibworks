# 组合净边际默认值校准报告

- 生成时间：2026-12-23T16:06:55
- 准入截止日：`2023-01-01`（严格不含）
- 最终决策：`keep_current`
- 证据状态：`insufficient_sample`
- 原因：候选池或有效时间窗口低于可信门槛，禁止用有限样本放宽或收窄默认值

## 数据源与截止日

- 候选池：`C:\Users\Administrator\orca\workspaces\Qlibworks\factor-research\factor_data\registry\candidate_pool.json`，版本 `v39`，大小 104711 bytes
- 因子仓库：`C:\Users\Administrator\orca\workspaces\Qlibworks\factor-research\factor_data\warehouse`，候选落盘 13/13
- `trials.db`：`C:\Users\Administrator\orca\workspaces\Qlibworks\factor-research\factor_data\mining\trials.db`，factor_assets=81、trials=18345、catalog_runs=53、latest_data_cutoff=2025-12-31
- 共享行情：`C:\Users\Administrator\orca\workspaces\Qlibworks\factor-research\qlib_data`，日历 2010-01-04 ~ 2026-12-11，主池证券 3489 只
- 深评缓存：8 个 Parquet，字段集合含 `entry_gap=False`、`amount=False`；校准缺失字段由只读 Qlib bin 补足

## 候选池与样本量

| Horizon | 已准入因子 | 可信门槛 | 缺口 |
|---:|---:|---:|---:|
| 5 | 8 | 20 | 12 |
| 10 | 0 | 20 | 20 |
| 20 | 5 | 20 | 15 |
| 40 | 0 | 20 | 20 |
| 60 | 0 | 20 | 20 |

## 数据审计

| Horizon | 行情加载区间 | 安全信号终点 | 截面行数 | 证券数 | 收益覆盖率 | entry_gap 覆盖率 | T+1 可实施率 |
|---:|---|---|---:|---:|---:|---:|---:|
| 5 | 2020-01-01 ~ 2023-01-01 | 2022-12-23 | 2214207 | 3235 | 99.21% | 99.29% | 90.23% |
| 20 | 2018-01-01 ~ 2023-01-01 | 2022-12-02 | 3547275 | 3247 | 95.07% | 95.88% | 89.47% |

| Horizon | 分年有效因子数 | all.txt 行数 | st_periods 行数 | 研究资格率 | T+1 可实施率 |
|---:|---|---:|---:|---:|---:|
| 5 | 2020:8; 2021:8; 2022:8 | 5498 | 2160 | 90.81% | 90.23% |
| 20 | 2018:5; 2019:5; 2020:5; 2021:5; 2022:5 | 5498 | 2160 | 91.15% | 89.47% |

## 组合权重与成本网格

| Horizon | 配置 | 25bp 净收益 | 25bp Sharpe | 25bp 换手 | 50bp 净收益 | 75bp 净收益 | 最大行业权重 |
|---:|---|---:|---:|---:|---:|---:|---:|
| 5 | current (K=10, 单票≤10.00%, 行业≤30.00%) | -22.96% | -0.537 | 64.51% | -39.08% | -51.84% | 30.00% |
| 5 | concentrated_5x20 (K=5, 单票≤20.00%, 行业≤30.00%) | -39.88% | -0.891 | 60.18% | -51.72% | -61.24% | 30.00% |
| 5 | tight_industry_20 (K=10, 单票≤10.00%, 行业≤20.00%) | -23.17% | -0.614 | 58.28% | -37.85% | -49.74% | 20.00% |
| 5 | diversified_15 (K=15, 单票≤10.00%, 行业≤30.00%) | -11.99% | -0.183 | 69.43% | -31.61% | -46.89% | 30.00% |
| 20 | current (K=10, 单票≤10.00%, 行业≤30.00%) | 3.89% | 0.129 | 51.53% | -3.88% | -11.07% | 30.00% |
| 20 | concentrated_5x20 (K=5, 单票≤20.00%, 行业≤30.00%) | 10.39% | 0.213 | 54.51% | 1.73% | -6.26% | 30.00% |
| 20 | tight_industry_20 (K=10, 单票≤10.00%, 行业≤20.00%) | 11.07% | 0.221 | 49.91% | 3.05% | -4.41% | 20.00% |
| 20 | diversified_15 (K=15, 单票≤10.00%, 行业≤30.00%) | 20.93% | 0.317 | 51.69% | 11.90% | 3.53% | 30.00% |

## 时间分块与策略网格

| Horizon | Fold | 训练通过率(current) | 验证通过率(current) | 训练通过率(严格) | 验证通过率(严格) | 训练边际收益均值 | 验证边际收益均值 |
|---:|---|---:|---:|---:|---:|---:|---:|
| 5 | fold_2021 | 0.00% | 0.00% | 0.00% | 0.00% | 2.92% | -3.94% |
| 5 | fold_2022 | 0.00% | 0.00% | 0.00% | 0.00% | -2.06% | 0.55% |
| 20 | fold_2020 | 20.00% | 0.00% | 0.00% | 0.00% | 5.59% | -5.66% |
| 20 | fold_2021 | 0.00% | 0.00% | 0.00% | 0.00% | -1.84% | -10.28% |
| 20 | fold_2022 | 0.00% | 20.00% | 0.00% | 0.00% | -12.28% | 1.62% |

## 最终默认值

```json
{
  "top_k": 10,
  "max_position_weight": 0.1,
  "max_industry_weight": 0.3,
  "cost_bps": [
    25.0,
    50.0
  ],
  "min_factor_coverage": 0.8,
  "min_return_coverage": 0.8,
  "min_market_coverage": 0.8,
  "min_rebalance_periods": 6,
  "min_subperiod_periods": 2,
  "min_absolute_net_return": 0.0,
  "min_absolute_net_sharpe": null,
  "min_net_return_marginal": 0.0,
  "min_net_sharpe_marginal": 0.0,
  "max_subperiod_return_degradation": 0.0,
  "max_subperiod_sharpe_degradation": 0.0,
  "require_direction_consistency": true,
  "include_candidate_standalone": true,
  "include_periods": false
}
```

### 保持默认的原因

- 候选池或有效时间窗口低于可信门槛，禁止用有限样本放宽或收窄默认值
- 成本档位保持 25/50bp，未因通过率或收益下调。
- 负边际与子区间恶化耐受度保持 0，未用有限样本放宽。
- 覆盖率下限保持 0.80；当前样本不足以支持将经验分位直接固化为更高门槛。

### 重跑所需数据

- 每个 horizon 至少 20 个已准入因子，至少 2 个前推时间折。
- 5/10 日因子至少 3 年截止日前历史，20/40/60 日因子至少 5 年截止日前历史。
- 覆盖 10/40/60 日周期的真实候选因子，以及完整 entry_gap/volume/amount 行情。

## 复现命令

```powershell
E:\Conda_env\Qlib_env\python.exe scripts\research\calibrate_portfolio_net_marginal.py
```

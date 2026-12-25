# scripts/mining/selftests 说明

本目录存放挖掘链路的**自检/回归脚本**，与主链入口（`run_daily` / `mine_factors` /
`promote_pending` / `audit_admitted_factors` 等）分层，避免主链目录里混读。

## 已迁入（2026-12-25）

| 脚本 | 作用 |
|---|---|
| `selftest_grammar_p0.py` | P0 算子与语法门自检 |
| `selftest_p1.py` | P1 优化项自检（含 `pool_reconcile.py` 子进程调用） |
| `selftest_panel_verify.py` | 面板轮换复核逻辑自检 |
| `selftest_ref_pool.py` | 对照池与周频 IC 自检 |

迁移时已把脚本内 `ROOT = Path(__file__).resolve().parents[2]` 改为 `parents[3]`
（目录深一层），内容其余未改。

## 仍在主链目录（有引用，未迁）

| 脚本 | 引用方 | 原因 |
|---|---|---|
| `selftest_p0.py` | `mine_factors.py` 注释 | 与主链代码互引说明 |
| `verify_new_ops.py` | `factor_store.py`、`tests/test_mining/test_phase1_audit_gates.py` | 被代码/测试按路径引用 |
| `verify_store_grammar.py` | `factor_store.py` | 同上 |
| `verify_price_gate.py` | `audit_admitted_factors.py` | 被主链审计脚本调用 |
| `audit_admitted_factors.py` | `run_daily.py`、`factor_screen.py`、多份测试 | **主链入口，禁止移动** |
| `audit_deferred.py` | `tests/test_mining/test_risk_deferred_and_revive_family.py`、两处 docs | 被测试与文档引用 |
| `audit_family_rules.py` / `audit_fast_orthogonality.py` / `audit_price_exposure.py` | docs、`retire_price_disguise.py` | 被文档/脚本引用 |

移动这些会断链，故保留原位；新增自检脚本请直接放本目录。

"""整合意见第一阶段回归：SQL 回退、暴露门批次隔离、验证脚本退出码。"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]


def test_duckdb_falls_back_on_semantics_risky_ops():
    from qlworks.evaluation.factor_store import FactorStore

    # Greater/Less 是逐元素取大/取小，Log 负值口径与 Qlib 不同，负偏移是未来数据。
    for expr in (
        "Greater($close, 5)",
        "Less($close, 5)",
        "Log($close)",
        "Ref($close, -5)",
        "Delta($close, -5)",
    ):
        assert FactorStore._qlib_to_duckdb(expr) is None, expr


def test_duckdb_keeps_safe_window_translation():
    from qlworks.evaluation.factor_store import FactorStore

    assert "LAG(close,5)" in FactorStore._qlib_to_duckdb("Ref($close, 5)")
    assert "close - LAG(close,5)" in FactorStore._qlib_to_duckdb("Delta($close, 5)")
    assert FactorStore._qlib_to_duckdb("Abs($close)") == "ABS(close)"


def test_exposure_ok_series_does_not_fail_unselected_factors():
    from qlworks.mining.lite_eval import exposure_ok_series

    expo = pd.DataFrame(
        {
            "price_r2": [0.1, 0.2],
            "resid_keep": [0.8, 0.7],
            "indmv_ic": [np.nan, 0.03],
        },
        index=["mom", "qual"],
    )
    # 混合批次只要求 quality 计算了 indmv_ic，momentum 不应被连带判失败。
    out = exposure_ok_series(expo, ["qual"])
    assert out.to_dict() == {"mom": True, "qual": True}
    # 要求全量 indmv 时，缺值的 momentum 必须 fail-closed。
    out_all = exposure_ok_series(expo, None)
    assert out_all.to_dict() == {"mom": False, "qual": True}
    # 选中的因子缺少 indmv_ic 时必须失败。
    expo.loc["qual", "indmv_ic"] = np.nan
    assert exposure_ok_series(expo, ["qual"]).to_dict() == {"mom": True, "qual": False}
    # 缺价格暴露列时整体 fail-closed。
    assert not exposure_ok_series(expo[["indmv_ic"]], ["qual"]).any()


def _load_verify_module():
    path = ROOT / "scripts" / "mining" / "verify_new_ops.py"
    spec = importlib.util.spec_from_file_location("test_verify_new_ops_mod", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_verify_new_ops_exit_code_reflects_discrepancy(monkeypatch):
    mod = _load_verify_module()
    expr = "Greater($close, Mean($close, 20))"
    idx = pd.to_datetime(["2023-01-03", "2023-01-04"])
    midx = pd.MultiIndex.from_product([idx, ["000001.sz"]], names=["datetime", "instrument"])
    local = pd.DataFrame({"000001.sz": [1.0, 2.0]}, index=idx)
    ref = pd.DataFrame({expr: [1.0, 2.0]}, index=midx)

    monkeypatch.setattr(mod, "CASES", [expr])
    monkeypatch.setattr(mod, "_panel", lambda: {})
    monkeypatch.setattr(mod.G, "parse", lambda _e: object())
    monkeypatch.setattr(mod.G, "evaluate", lambda _n, _p: local)
    monkeypatch.setattr(mod.D, "features", lambda *_a, **_k: ref)

    assert mod.main() == 0

    bad = pd.DataFrame({expr: [1.0, 3.0]}, index=midx)
    monkeypatch.setattr(mod.D, "features", lambda *_a, **_k: bad)
    assert mod.main() == 1


def _load_mine_module():
    """动态加载挖掘脚本，验证过拟合硬门单元行为（不触发 main）。"""
    path = ROOT / "scripts" / "mining" / "mine_factors.py"
    spec = importlib.util.spec_from_file_location("test_mine_factors_mod", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _FakeConn:
    def execute(self, *_a, **_k):
        return self

    def fetchall(self):
        return [(52,)]


class _FakeLedger:
    def __init__(self, n_eff=1000.0, fail=False, mark_fail=False):
        self.conn = _FakeConn()
        self._n_eff = n_eff
        self._fail = fail
        self._mark_fail = mark_fail
        self.marks = []
        self.calls = []

    def effective_n(self, family=None, horizon=None, panel_version=None):
        self.calls.append(("effective_n", family, horizon))
        if self._fail:
            raise RuntimeError("ledger down")
        return self._n_eff

    def icir_history(self, limit=2000, family=None, horizon=None, panel_version=None):
        self.calls.append(("icir_history", family, horizon))
        return []

    def mark_verdict(self, fp, verdict, **kw):
        if self._mark_fail:
            raise RuntimeError("ledger mark down")
        self.marks.append((fp, verdict, kw))


def test_overfit_gate_rejects_low_dsr_and_fails_closed():
    """DSR 不足必须拦截；账本异常时 fail-closed 全部拦截。"""
    mod = _load_mine_module()
    rejected = {"overfit": 0}
    ledger = _FakeLedger()
    kept, report = mod._apply_overfit_gate(
        [("fp_low", 0.01, 0.01)], ledger, {"fp_low": "fam"}, {"fp_low": 5},
        "v", 0.95, 0.5, rejected)
    assert kept == []
    assert rejected["overfit"] == 1
    assert report["dsr"]["items"][0]["dsr"] < 0.95
    assert ledger.marks and ledger.marks[0][2]["overfit_gate"]["reason"] == "dsr_below_min"

    rejected2 = {"overfit": 0}
    kept2, report2 = mod._apply_overfit_gate(
        [("fp_a", 0.1, 1.0)], _FakeLedger(fail=True), {"fp_a": "fam"},
        {"fp_a": 5}, "v", 0.95, 0.5, rejected2)
    assert kept2 == []
    assert rejected2["overfit"] == 1
    assert "error" in report2


def test_pbo_degenerate_and_insufficient_fail_closed(monkeypatch):
    """退化 PBO 与序列不足都不得静默放行。"""
    from qlworks.mining.overfit import pbo

    assert np.isnan(pbo(np.full((20, 3), np.nan))["pbo"])
    assert np.isnan(pbo(np.ones((20, 3)))["pbo"])

    mod = _load_mine_module()
    import qlworks.mining.overfit as ov

    monkeypatch.setattr(mod, "_dsr_from_weekly_icir", lambda *_a, **_k: 1.0)
    monkeypatch.setattr(
        mod, "_load_pbo_series", lambda *_a, **_k: [np.arange(20)] * 2
    )
    rejected = {"overfit": 0}
    kept, report = mod._apply_overfit_gate(
        [("fp1", 0.05, 1.0)], _FakeLedger(), {"fp1": "fam"}, {"fp1": 5},
        "v", 0.95, 0.5, rejected,
    )
    assert kept == []
    assert report["pbo_by_group"]["fam_5d"]["frozen"] is True
    assert report["pbo_by_group"]["fam_5d"]["reason"] == "pbo_insufficient_series"

    monkeypatch.setattr(
        mod, "_load_pbo_series",
        lambda *_a, **_k: [np.arange(20) + i for i in range(3)],
    )
    monkeypatch.setattr(
        ov, "pbo",
        lambda *_a, **_k: {"pbo": float("nan"), "n_splits": 0,
                           "n_factors": 3, "n_obs": 20,
                           "median_logit": float("nan")},
    )
    rejected2 = {"overfit": 0}
    kept2, report2 = mod._apply_overfit_gate(
        [("fp1", 0.05, 1.0)], _FakeLedger(), {"fp1": "fam"}, {"fp1": 5},
        "v", 0.95, 0.5, rejected2,
    )
    assert kept2 == []
    assert report2["pbo_by_group"]["fam_5d"]["frozen"] is True
    assert report2["pbo_by_group"]["fam_5d"]["reason"] == "pbo_not_estimable"


def test_overfit_gate_groups_dsr_and_keeps_risk(monkeypatch):
    """DSR 按家族/周期查询，risk 走独立通道不参与 alpha 过拟合门。"""
    mod = _load_mine_module()
    monkeypatch.setattr(mod, "_dsr_from_weekly_icir", lambda *_a, **_k: 1.0)
    monkeypatch.setattr(
        mod, "_load_pbo_series", lambda *_a, **_k: [np.arange(20)] * 3
    )
    import qlworks.mining.overfit as ov

    monkeypatch.setattr(ov, "pbo", lambda *_a, **_k: {"pbo": 0.1, "n_splits": 10,
                                                       "n_factors": 3, "n_obs": 20,
                                                       "median_logit": -1.0})
    ledger = _FakeLedger()
    rejected = {"overfit": 0}
    kept, _ = mod._apply_overfit_gate(
        [("fp5", 0.05, 1.0), ("fp20", 0.04, 1.0)],
        ledger,
        {"fp5": "m", "fp20": "quality"},
        {"fp5": 5, "fp20": 20},
        "v", 0.95, 0.5, rejected,
    )
    assert {x[0] for x in kept} == {"fp5", "fp20"}
    assert ("effective_n", "m", 5) in ledger.calls
    assert ("effective_n", "quality", 20) in ledger.calls

    risk_rejected = {"overfit": 0}
    risk_kept, _ = mod._apply_overfit_gate(
        [("fp_risk", 0.001, 0.01)], _FakeLedger(),
        {"fp_risk": "risk"}, {"fp_risk": 5}, "v", 0.95, 0.5, risk_rejected,
    )
    assert [x[0] for x in risk_kept] == ["fp_risk"]
    assert risk_rejected["overfit"] == 0


def test_overfit_gate_exception_does_not_double_crash():
    """计算和账本回写同时失败时仍返回 fail-closed 报告。"""
    mod = _load_mine_module()
    ledger = _FakeLedger(fail=True, mark_fail=True)
    rejected = {"overfit": 0}
    kept, report = mod._apply_overfit_gate(
        [("fp1", 0.05, 1.0)], ledger, {"fp1": "fam"}, {"fp1": 5},
        "v", 0.95, 0.5, rejected,
    )
    assert kept == []
    assert rejected["overfit"] == 1
    assert "error" in report
    assert "fp1" in report.get("mark_errors", {})

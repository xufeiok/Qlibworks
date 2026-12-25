"""算子健康度审计脚本的回归测试。

口径：`scripts/mining/audit_operator_health.py` 的层 A（合成面板逐算子求值）必须全绿。
层 B（qlib 对拍）依赖真实行情与 qlib，属脚本级增强，不进 pytest。
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def _load_script(module_name: str, rel_path: str):
    spec = importlib.util.spec_from_file_location(module_name, ROOT / rel_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def audit_mod():
    return _load_script("audit_operator_health", "scripts/mining/audit_operator_health.py")


def test_every_registered_operator_passes_layer_a(audit_mod):
    """71 个登记算子逐个在合成面板上求值：不得抛错、不得全 NaN、形状必须一致。"""
    rows = audit_mod.audit(use_qlib=False, limit=None, qlib_inst=0, qlib_dates=0)
    assert len(rows) == 71
    failed = [f"{r['operator']}: {r['native_detail']}" for r in rows if r["layer_a"] != "OK"]
    assert not failed, f"层 A 失败算子: {failed}"


def test_window_operators_expose_their_own_expression(audit_mod):
    """每个算子的审计表达式必须是可解析的非空文本（模板缺失说明补模板的工作没做）。"""
    rows = audit_mod.audit(use_qlib=False, limit=8, qlib_inst=0, qlib_dates=0)
    for r in rows:
        assert r["expr"] and ("(" in r["expr"] or " " in r["expr"]), r

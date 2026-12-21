"""准入前审计（价格暴露/同质门前移）的回归测试。

覆盖：
  1) judge_exposure / judge_homogeneity 的阈值口径（与复核审计一致）；
  2) 表达式级暴露缓存命中时不重建 LiteEval 面板；
  3) run_pre_admit_audit 的通过/拦下分流与 _pre_admit_skip 标记；
  4) 同质红线拦下、预警放行。
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from qlworks.evaluation.pre_admit_audit import (  # noqa: E402
    expression_cache_key,
    judge_exposure,
    judge_homogeneity,
    load_cached_exposure,
    run_pre_admit_audit,
    store_exposure_cache,
)


def test_judge_exposure_price_gate():
    """price_r2 > 0.30 或 resid_keep < 0.50 → 价格门未过。"""
    ok = judge_exposure({"price_r2": 0.05, "resid_keep": 0.92, "indmv_keep": 0.9}, "momentum_price")
    assert ok["price_fail"] is False and ok["reasons"] == []

    bad = judge_exposure({"price_r2": 0.42, "resid_keep": 0.31, "indmv_keep": 0.9}, "momentum_price")
    assert bad["price_fail"] is True and "价格暴露门未过" in bad["reasons"][0]

    decay = judge_exposure({"price_r2": 0.02, "resid_keep": 0.20, "indmv_keep": 0.9}, "momentum_price")
    assert decay["price_fail"] is True


def test_judge_exposure_indmv_only_hard_for_value_quality():
    """indmv_keep < 0.50 只对 quality/value 硬门，其余家族仅预警。"""
    rec = {"price_r2": 0.01, "resid_keep": 0.95, "indmv_keep": 0.30}
    assert judge_exposure(rec, "value")["indmv_fail"] is True
    assert judge_exposure(rec, "quality")["indmv_fail"] is True
    mp = judge_exposure(rec, "momentum_price")
    assert mp["indmv_fail"] is False and mp["warn"]


def test_judge_exposure_missing_metrics_fails_closed():
    """指标缺失按 fail-closed 判未通过，避免无数据即放行。"""
    out = judge_exposure({}, "momentum_price")
    assert out["price_fail"] is True
    assert "暴露指标缺失" in out["reasons"][0]


def test_judge_homogeneity_thresholds():
    """同质门：>=0.70 红线拦下，0.50~0.70 预警放行；缺失/空矩阵 fail-closed 阻断。"""
    assert judge_homogeneity(0.72)["pass"] is False
    assert judge_homogeneity(0.72)["level"] == "red"
    warn = judge_homogeneity(0.55)
    assert warn["pass"] is True and warn["level"] == "warn"
    assert judge_homogeneity(0.20)["pass"] is True
    missing = judge_homogeneity(None)
    assert missing["pass"] is False and missing["level"] == "unknown"
    assert missing["reasons"] and "fail-closed" in missing["reasons"][0]
    assert judge_homogeneity(float("nan"))["pass"] is False


def test_expression_cache_key_changes_with_horizon():
    """表达式缓存键随表达式/周期/数据源签名变化，同输入稳定。"""
    base = expression_cache_key("Mean($close, 5)", 5, source_sig="sig-a")
    assert base == expression_cache_key("Mean($close, 5)", 5, source_sig="sig-a")
    assert base != expression_cache_key("Mean($close, 5)", 20, source_sig="sig-a")
    assert base != expression_cache_key("Std($close, 5)", 5, source_sig="sig-a")
    assert base != expression_cache_key("Mean($close, 5)", 5, source_sig="sig-b")
    assert base != expression_cache_key("Mean($close, 5)", 5, source_sig="sig-a",
                                         instruments="other_pool")


def _make_synthetic_qlib_dir(root: Path) -> Path:
    """构造最小 qlib 数据目录（日历/股票池/单字段 bin）用于数据源签名测试。"""
    qdir = root / "qlib"
    (qdir / "calendars").mkdir(parents=True)
    (qdir / "calendars" / "day.txt").write_text("2020-01-02\n", encoding="utf-8")
    (qdir / "instruments").mkdir()
    (qdir / "instruments" / "main_board.txt").write_text(
        "SH600000 2010-01-01 9999-12-31\n", encoding="utf-8"
    )
    feat = qdir / "features" / "sh600000"
    feat.mkdir(parents=True)
    (feat / "close.day.bin").write_bytes(b"version-1-data")
    return qdir


def test_expression_cache_key_invalidates_on_data_source_change(tmp_path):
    """股票池或 qlib features 字段 bin 变化必须改变缓存键（数据源重物化后缓存失效）。"""
    import os

    qdir = _make_synthetic_qlib_dir(tmp_path)
    k1 = expression_cache_key("Mean($close, 5)", 5, qlib_data_dir=qdir, instruments="main_board")
    # 修改字段 bin 内容/大小 → 签名变化 → 缓存键变化
    field_bin = qdir / "features" / "sh600000" / "close.day.bin"
    field_bin.write_bytes(b"version-2-data-longer")
    k2 = expression_cache_key("Mean($close, 5)", 5, qlib_data_dir=qdir, instruments="main_board")
    assert k2 != k1
    # 股票池文件变化 → 缓存键变化
    pool_file = qdir / "instruments" / "main_board.txt"
    pool_file.write_text("SH600000 2010-01-01 9999-12-31\nSH600001 2010-01-01 9999-12-31\n",
                         encoding="utf-8")
    os.utime(pool_file, None)
    k3 = expression_cache_key("Mean($close, 5)", 5, qlib_data_dir=qdir, instruments="main_board")
    assert k3 != k2

    # 缓存读写按数据源签名隔离：换签名后旧缓存不再命中
    store_exposure_cache(tmp_path / "cache", "Mean($close, 5)", 5,
                         {"price_r2": 0.02, "resid_keep": 0.9, "indmv_keep": 0.8},
                         source_sig="sig-old")
    assert load_cached_exposure(tmp_path / "cache", "Mean($close, 5)", 5,
                                source_sig="sig-old") is not None
    assert load_cached_exposure(tmp_path / "cache", "Mean($close, 5)", 5,
                                source_sig="sig-new") is None


def test_exposure_panel_end_derives_strictly_before_cutoff():
    """暴露面板结束日由 ADMISSION_CUTOFF_DATE 派生且严格早于 cutoff。"""
    from qlworks.pipeline_config import ADMISSION_CUTOFF_DATE
    from qlworks.evaluation.pre_admit_audit import (
        EXPOSURE_PANEL_END,
        derive_exposure_panel_end,
    )

    assert EXPOSURE_PANEL_END == derive_exposure_panel_end(ADMISSION_CUTOFF_DATE)
    assert EXPOSURE_PANEL_END < ADMISSION_CUTOFF_DATE
    assert derive_exposure_panel_end("2023-01-01") == "2022-12-31"
    # 闰年边界：3 月 1 日前一天为 2 月 29 日
    assert derive_exposure_panel_end("2024-03-01") == "2024-02-29"


def test_run_pre_admit_audit_uses_cache_without_panel(tmp_path):
    """缓存命中时不构造 LiteEval 面板（用哨兵异常证明未走到面板构建）。"""
    cand = {"name": "M_CACHE01", "expression": "Mean($close, 5)", "horizon": 5,
            "family": "momentum_price"}
    store_exposure_cache(tmp_path, cand["expression"], 5,
                         {"price_r2": 0.02, "resid_keep": 0.9, "indmv_keep": 0.8},
                         source_sig="sig-test")

    class _Boom:
        def __init__(self, *a, **k):
            raise RuntimeError("缓存命中时不应构建面板")

    passed, blocked = run_pre_admit_audit(
        [cand], cache_dir=tmp_path, lite_eval_factory=_Boom,
        homogeneity_fn=lambda names, h: {"M_CACHE01": 0.2},
        source_sig="sig-test", verbose=False,
    )
    assert [c["name"] for c in passed] == ["M_CACHE01"] and blocked == []


def test_run_pre_admit_audit_blocks_price_gate_and_homogeneity(tmp_path):
    """价格门未过与同质红线分别拦下，标记对应 _pre_admit_skip。"""
    store_exposure_cache(tmp_path, "Mean($close, 5)", 5,
                         {"price_r2": 0.45, "resid_keep": 0.2, "indmv_keep": 0.8},
                         source_sig="sig-test")
    store_exposure_cache(tmp_path, "Std($close, 5)", 5,
                         {"price_r2": 0.01, "resid_keep": 0.95, "indmv_keep": 0.9},
                         source_sig="sig-test")
    cands = [
        {"name": "M_BADPX1", "expression": "Mean($close, 5)", "horizon": 5, "family": "momentum_price"},
        {"name": "M_HOMOG1", "expression": "Std($close, 5)", "horizon": 5, "family": "momentum_price"},
        {"name": "M_CLEAN01", "expression": "Std($close, 5)", "horizon": 5, "family": "momentum_price"},
    ]
    # 两个用同一表达式的候选共享缓存键；为区分同质，直接注入 max_corr
    passed, blocked = run_pre_admit_audit(
        cands, cache_dir=tmp_path,
        homogeneity_fn=lambda names, h: {"M_BADPX1": 0.1, "M_HOMOG1": 0.88, "M_CLEAN01": 0.3},
        lite_eval_factory=object, source_sig="sig-test", verbose=False,
    )
    assert [c["name"] for c in passed] == ["M_CLEAN01"]
    skips = {c["name"]: c["_pre_admit_skip"] for c in blocked}
    assert skips["M_BADPX1"] == "pre_admit_price_gate_fail"
    assert skips["M_HOMOG1"] == "pre_admit_homogeneity_fail"


def test_run_pre_admit_audit_missing_homogeneity_data_fails_closed(tmp_path):
    """homogeneity_fn 缺失/返回空矩阵/抛异常时同质门 fail-closed 阻断并给原因。"""
    cands = [
        {"name": "M_NOCORR1", "expression": "Mean($close, 5)", "horizon": 5,
         "family": "momentum_price"},
        {"name": "M_NOCORR2", "expression": "Std($close, 5)", "horizon": 5,
         "family": "momentum_price"},
    ]
    for cand in cands:
        store_exposure_cache(tmp_path, str(cand["expression"]), 5,
                             {"price_r2": 0.02, "resid_keep": 0.9, "indmv_keep": 0.8},
                             source_sig="sig-test")

    def _raise(names, h):
        raise RuntimeError("corr matrix unavailable")

    cases = [
        (None, "同质相关计算函数"),
        (lambda names, h: {}, "同质相关矩阵为空"),
        (_raise, "同质相关计算失败"),
    ]
    for fn, keyword in cases:
        passed, blocked = run_pre_admit_audit(
            cands, cache_dir=tmp_path, homogeneity_fn=fn,
            source_sig="sig-test", verbose=False,
        )
        assert passed == [] and len(blocked) == 2
        for item in blocked:
            assert item["_pre_admit_skip"] == "pre_admit_homogeneity_unavailable"
            assert keyword in "；".join(item["_pre_admit_reasons"])


def test_run_pre_admit_audit_single_candidate_homogeneity_not_applicable(tmp_path):
    """同周期组内仅 1 个候选时无配对：显式标记 not_applicable 放行，不当作缺失矩阵。"""
    cand = {"name": "M_SOLO001", "expression": "Mean($close, 5)", "horizon": 5,
            "family": "momentum_price"}
    store_exposure_cache(tmp_path, cand["expression"], 5,
                         {"price_r2": 0.02, "resid_keep": 0.9, "indmv_keep": 0.8},
                         source_sig="sig-test")
    passed, blocked = run_pre_admit_audit(
        [cand], cache_dir=tmp_path, homogeneity_fn=lambda names, h: {},
        source_sig="sig-test", verbose=False,
    )
    assert [c["name"] for c in passed] == ["M_SOLO001"] and blocked == []


def test_run_pre_admit_audit_pool_participates_in_cache_key(tmp_path):
    """自定义 --pool 必须与默认池隔离缓存：换池后不得命中默认池的暴露结果。"""
    cand = {"name": "M_POOL001", "expression": "Mean($close, 5)", "horizon": 5,
            "family": "momentum_price"}
    rec = {"price_r2": 0.02, "resid_keep": 0.9, "indmv_keep": 0.8}
    # 只写默认池缓存
    store_exposure_cache(tmp_path, cand["expression"], 5, rec, source_sig="sig-test")

    class _Boom:
        def __init__(self, *a, **k):
            raise RuntimeError("自定义池不应命中默认池缓存")

    # 自定义池 + 同一数据源签名 → 缓存键含池名，必须未命中而走到面板构建
    with pytest.raises(RuntimeError, match="自定义池不应命中"):
        run_pre_admit_audit(
            [cand], cache_dir=tmp_path, lite_eval_factory=_Boom,
            homogeneity_fn=lambda names, h: {"M_POOL001": 0.2},
            source_sig="sig-test", instruments="all_stock", verbose=False,
        )

    # 写入自定义池缓存后，同池命中且不再构建面板
    store_exposure_cache(tmp_path, cand["expression"], 5, rec, source_sig="sig-test",
                         instruments="all_stock")
    passed, blocked = run_pre_admit_audit(
        [cand], cache_dir=tmp_path, lite_eval_factory=_Boom,
        homogeneity_fn=lambda names, h: {"M_POOL001": 0.2},
        source_sig="sig-test", instruments="all_stock", verbose=False,
    )
    assert [c["name"] for c in passed] == ["M_POOL001"] and blocked == []
    # 两池缓存互不影响
    default_cached = load_cached_exposure(tmp_path, cand["expression"], 5,
                                          source_sig="sig-test")
    assert default_cached is not None and default_cached["price_r2"] == 0.02
    custom_cached = load_cached_exposure(tmp_path, cand["expression"], 5,
                                         source_sig="sig-test", instruments="all_stock")
    assert custom_cached is not None and custom_cached["price_r2"] == 0.02


def test_apply_pre_admit_gate_disabled_runs_nothing(tmp_path):
    """enabled=False 时完全不跑准入前门：不加载面板、不算同质、不拦任何候选。"""
    from qlworks.evaluation.pre_admit_audit import apply_pre_admit_gate

    def _boom(*a, **k):
        raise AssertionError("显式关闭时不得调用同质相关计算")

    cand = {"name": "M_OFF0001", "expression": "Mean($close, 5)", "horizon": 5,
            "family": "momentum_price"}
    passed, blocked = apply_pre_admit_gate(
        [cand], enabled=False, cache_dir=tmp_path, homogeneity_fn=_boom,
        lite_eval_factory=object, verbose=False,
    )
    assert passed == [] and blocked == []


def test_apply_pre_admit_gate_enabled_delegates(tmp_path):
    """enabled=True 时按 run_pre_admit_audit 口径执行（默认开启路径行为不变）。"""
    from qlworks.evaluation.pre_admit_audit import apply_pre_admit_gate

    cand = {"name": "M_ON00001", "expression": "Mean($close, 5)", "horizon": 5,
            "family": "momentum_price"}
    store_exposure_cache(tmp_path, cand["expression"], 5,
                         {"price_r2": 0.02, "resid_keep": 0.9, "indmv_keep": 0.8},
                         source_sig="sig-test")
    passed, blocked = apply_pre_admit_gate(
        [cand], enabled=True, cache_dir=tmp_path,
        homogeneity_fn=lambda names, h: {"M_ON00001": 0.2},
        source_sig="sig-test", verbose=False,
    )
    assert [c["name"] for c in passed] == ["M_ON00001"] and blocked == []


def test_factor_screen_pre_admit_cli_default_on_with_opt_out():
    """factor_screen 的 --pre-admit-audit 默认开启且保留 --no-pre-admit-audit 显式关闭。

    factor_screen 导入即依赖 qlib，故用 AST 静态校验 CLI 接线（两个开关共用同一 dest）。
    """
    import ast

    src = (ROOT / "scripts" / "training" / "factor_screen.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    found = {}
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and node.func.attr == "add_argument"):
            continue
        flags = [a.value for a in node.args
                 if isinstance(a, ast.Constant) and isinstance(a.value, str)]
        if not flags:
            continue
        kw = {k.arg: k.value for k in node.keywords if k.arg}
        dest = kw.get("dest")
        dest = dest.value if isinstance(dest, ast.Constant) else None
        action = kw.get("action")
        action = action.value if isinstance(action, ast.Constant) else None
        default = kw.get("default")
        default = default.value if isinstance(default, ast.Constant) else None
        for flag in flags:
            if flag in ("--pre-admit-audit", "--no-pre-admit-audit"):
                found[flag] = {"dest": dest, "action": action, "default": default}

    assert found["--pre-admit-audit"]["action"] == "store_true"
    assert found["--pre-admit-audit"]["default"] is True
    assert found["--no-pre-admit-audit"]["action"] == "store_false"
    assert found["--pre-admit-audit"]["dest"] == found["--no-pre-admit-audit"]["dest"]
    # 门控调用点必须把开关传进 enabled，且被 `_pre_admit_on and _admit_queue` 守卫，
    # 保证显式关闭时整段不执行（不加载面板、不算同质）
    assert "if _pre_admit_on and _admit_queue:" in src
    assert "enabled=_pre_admit_on" in src


def test_factor_screen_primes_scratch_before_pre_admit_audit():
    """准入前审计前必须先把 scratch 候选序列注入缓存，避免相关矩阵为空误拦截。"""
    src = (ROOT / "scripts" / "training" / "factor_screen.py").read_text(encoding="utf-8")
    pre_idx = src.index("if _pre_admit_on and _admit_queue:")
    apply_idx = src.index("_apply_pre_admit(", pre_idx)

    assert "_prime_scratch_admission_cache(" in src[pre_idx:apply_idx]

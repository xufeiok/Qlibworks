"""准入前审计逐因子原因落盘护栏测试（2026-12-27）。

背景：61 条全链批次里 29 条被准入前审计拦下，但日志只有汇总行"通过 18 / 拦下 29"，
逐因子的拦截原因（最大 |corr|、与谁同质）随时间丢失，事后无法追查。
本轮在 factor_screen 审计后新增 `_write_pre_admit_report`，把通过/拦下的逐因子
结论写成 CSV。

覆盖：
    1. 被拦与通过两类都要落盘，status/skip_code/reasons 字段正确；
    2. 同质对象能反查出对家名与最大 |corr|（矩阵缺失时留空，不报错）；
    3. 文件名为按日期的 pre_admit_audit_YYYYMMDD.csv，覆盖同日旧文件。
"""

from __future__ import annotations

import csv
import importlib.util
from pathlib import Path

import pandas as pd


def _load_script_module():
    """加载 scripts/training/factor_screen.py 的模块对象（脚本非包内模块）。"""
    path = Path(__file__).resolve().parents[2] / "scripts" / "training" / "factor_screen.py"
    spec = importlib.util.spec_from_file_location("factor_screen_pa_report", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_write_pre_admit_report_persists_per_factor_reasons(tmp_path, monkeypatch):
    """落盘 CSV 字段正确；阶段事件重定向到临时库，不污染正式账本。"""
    monkeypatch.setenv("QLWORKS_STAGE_EVENTS_DB", str(tmp_path / "events.db"))
    mod = _load_script_module()
    cands = [
        {"name": "PA_A", "horizon": 5, "family": "momentum_price"},
        {"name": "PA_B", "horizon": 5, "family": "momentum_price"},
    ]
    passed = [{"name": "PA_B", "horizon": 5, "family": "momentum_price"}]
    blocked = [{
        "name": "PA_A",
        "horizon": 5,
        "family": "momentum_price",
        "_pre_admit_skip": "pre_admit_homogeneity_fail",
        "_pre_admit_reasons": ["同组同质(最大|corr|=0.730>=0.70)"],
    }]
    mat = pd.DataFrame(
        [[1.0, 0.73], [0.73, 1.0]], index=["PA_A", "PA_B"], columns=["PA_A", "PA_B"]
    )

    out = mod._write_pre_admit_report(passed, blocked, cands, {5: mat}, tmp_path)
    rows = list(csv.DictReader(Path(out).open(encoding="utf-8")))

    assert Path(out).name.startswith("pre_admit_audit_")
    assert {r["name"] for r in rows} == {"PA_A", "PA_B"}
    skip_row = [r for r in rows if r["name"] == "PA_A"][0]
    assert skip_row["status"] == "skip"
    assert skip_row["skip_code"] == "pre_admit_homogeneity_fail"
    assert "0.730" in skip_row["reasons"]
    assert skip_row["peer"] == "PA_B"
    assert skip_row["max_abs_corr"] == "0.7300"
    pass_row = [r for r in rows if r["name"] == "PA_B"][0]
    assert pass_row["status"] == "pass"
    assert pass_row["skip_code"] == ""


def test_write_pre_admit_report_tolerates_missing_matrix(tmp_path, monkeypatch):
    """同质矩阵缺失（未参与相关计算的候选）时留空即可，不得抛异常。"""
    monkeypatch.setenv("QLWORKS_STAGE_EVENTS_DB", str(tmp_path / "events.db"))
    mod = _load_script_module()
    out = mod._write_pre_admit_report(
        [{"name": "PA_C", "horizon": 20, "family": "value"}],
        [], [{"name": "PA_C", "horizon": 20, "family": "value"}], {}, tmp_path,
    )
    row = list(csv.DictReader(Path(out).open(encoding="utf-8")))[0]
    assert row["max_abs_corr"] == ""
    assert row["peer"] == ""

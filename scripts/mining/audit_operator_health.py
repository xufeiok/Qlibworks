#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""算子健康度审计：逐个算子验证"能不能真的算出来"。

两层验证，缺一不可：
  层 A（引擎）   合成面板上逐算子求值：能否构造合法表达式、grammar 求值是否抛错、
                 输出形状是否与面板一致、是否全 NaN（窗口预热允许部分 NaN）。
  层 B（跨后端） 对 qlib 可表达的算子，用**真实行情**取同一面板，比较
                 grammar 原生求值与 qlib 真跑结果（排除预热区后比数值）。

产出：控制台表格 + `outputs/operator_health_<时间戳>.csv`（每算子一行）。
退出码：任一层存在失败算子时为 1，便于 CI/定时任务拦截。

用法:
    python scripts/mining/audit_operator_health.py                # 两层都跑
    python scripts/mining/audit_operator_health.py --no-qlib      # 只跑层 A（秒级）
    python scripts/mining/audit_operator_health.py --limit 20     # 只审计前 20 个算子
    python scripts/mining/audit_operator_health.py --out x.csv
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from qlworks.mining import grammar as G          # noqa: E402
from qlworks.mining import operator_spec as OS   # noqa: E402

# 合成面板规模：22 个交易日足够覆盖最大窗口 5（窗口 > 天数时预热全 NaN 会被判失败），
# 故取 220 日 × 30 只，保证 250 日窗口外的算子都有足够有效样本。
N_DATES = 220
N_INST = 30
WINDOW = 5          # 审计统一用最小合法窗口，避免预热吃掉全部样本

_PRICE_FIELDS = ("$close", "$open", "$high", "$low")
_NUM_FIELDS = _PRICE_FIELDS + ("$volume", "$amount", "$circ_mv", "$total_mv")
_CAT_FIELD = "$sw_l1"


def build_synthetic_panel(seed: int = 20261225) -> dict:
    """构造审计用合成面板（价格为正、成交量正值、行业编码为类别字段）。

    入参: seed 随机种子，保证可复现。
    出参: {字段名: 宽表(index=datetime, columns=instrument)}，覆盖注册表主要数值字段。
    边界: 价格用几何随机游走且乘 5 保证 Log/Sqrt 等定义域安全；行业编码按股票固定分配。
    """
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2020-01-01", periods=N_DATES)
    insts = [f"S{i:03d}" for i in range(N_INST)]
    rets = rng.normal(0.0, 0.02, size=(N_DATES, N_INST))
    close = 5.0 * np.exp(np.cumsum(rets, axis=0))
    panel = {
        "$close": pd.DataFrame(close, index=dates, columns=insts),
        "$open": pd.DataFrame(close * (1 + rng.normal(0, 0.005, (N_DATES, N_INST))),
                              index=dates, columns=insts),
        "$high": pd.DataFrame(close * (1 + np.abs(rng.normal(0, 0.01, (N_DATES, N_INST)))),
                              index=dates, columns=insts),
        "$low": pd.DataFrame(close * (1 - np.abs(rng.normal(0, 0.01, (N_DATES, N_INST)))),
                             index=dates, columns=insts),
        "$volume": pd.DataFrame(rng.lognormal(12, 0.5, (N_DATES, N_INST)),
                                index=dates, columns=insts),
        "$amount": pd.DataFrame(rng.lognormal(15, 0.5, (N_DATES, N_INST)),
                                index=dates, columns=insts),
        "$circ_mv": pd.DataFrame(rng.lognormal(16, 0.6, (N_DATES, N_INST)),
                                 index=dates, columns=insts),
        "$total_mv": pd.DataFrame(rng.lognormal(17, 0.6, (N_DATES, N_INST)),
                                  index=dates, columns=insts),
        # 类别字段：每只股票一个固定行业码（8 个行业），供分组类算子使用
        _CAT_FIELD: pd.DataFrame(
            np.tile(np.arange(N_INST) % 8 + 1, (N_DATES, 1)).astype(float),
            index=dates, columns=insts),
    }
    return panel


# 逐算子的表达式模板：键为算子名，值为可直接 parse 的表达式字符串。
# 未登记模板的算子按 arg_types 自动拼装（见 _auto_expr）。
_TPL = {
    "Log": "Log(Abs($close))",
    "Sqrt": "Sqrt(Abs($close))",
    "Power": "Power(Abs($close), Div($open, $high))",
    "SignedPower": "SignedPower($close, 0.5)",
    "Not": "Not(Gt($close, $open))",
    "And": "And(Gt($close, $open), Gt($volume, Mean($volume, 5)))",
    "Or": "Or(Gt($close, $open), Gt($volume, Mean($volume, 5)))",
    "If": "If(Gt($close, $open), $close, $open)",
    "SafeDiv": "SafeDiv($close, $volume)",
    "SumIf": "SumIf($close, Gt($close, $open), 5)",
    "CountIf": "CountIf(Gt($close, $open), 5)",
    "Sequence": "Sequence(Gt($close, $open), 5)",
    "Hump": "Hump($close, 0.01)",
    "Quantile": "Quantile($close, 5, 0.2)",
    "CSWinsorize": "CSWinsorize($close, 3.0)",
    "CSSizeNeutral": "CSSizeNeutral($close, $circ_mv)",
    "CSNeutral": f"CSNeutral($close, {_CAT_FIELD})",
    "CSGroupRank": f"CSGroupRank($close, {_CAT_FIELD})",
    "CSGroupDemean": f"CSGroupDemean($close, {_CAT_FIELD})",
    "CSGroupZScore": f"CSGroupZScore($close, {_CAT_FIELD})",
    "CSGroupBackfill": f"CSGroupBackfill($close, {_CAT_FIELD})",
    "Sma": "Sma($close, 5, 3)",
    "Corr": "Corr($close, $volume, 5)",
    "Cov": "Cov($close, $volume, 5)",
    "Beta": "Beta($close, $volume, 5)",
    "Slope": "Slope($close, 5)",
    "IdxMax": "IdxMax($close, 5)",
    "IdxMin": "IdxMin($close, 5)",
    "Eq": "Eq($close, $open)",
    "Neq": "Neq($close, $open)",
    "Greater": "Greater($close, $open)",
    "Less": "Less($close, $open)",
    "Gt": "Gt($close, $open)",
    "Lt": "Lt($close, $open)",
    "Ge": "Ge($close, $open)",
    "Le": "Le($close, $open)",
}

_SERIES_A = "$close"
_SERIES_B = "$open"


def _auto_expr(spec) -> str:
    """按 arg_types 自动拼装表达式（仅在 _TPL 未登记时兜底）。

    入参: spec 为 OperatorSpec。
    出参: 可 parse 的表达式文本；无法识别参数类型时抛 ValueError。
    边界: window 统一取最小合法窗口；group 用类别字段；size 用流通市值。
    """
    parts = []
    seen_series = 0
    for kind in spec.arg_types:
        if kind == "series":
            parts.append(_SERIES_A if seen_series == 0 else _SERIES_B)
            seen_series += 1
        elif kind == "window":
            parts.append(str(WINDOW))
        elif kind == "const":
            parts.append("0.5")
        elif kind == "group":
            parts.append(_CAT_FIELD)
        elif kind == "size":
            parts.append("$circ_mv")
        else:
            raise ValueError(f"未知参数类型: {kind}")
    if spec.category == "arithmetic":   # + - * / 这类中缀算子，表达式层面本就是中缀写法
        return f"{parts[0]} {spec.name} {parts[1]}"
    return f"{spec.name}({', '.join(parts)})"


def _check_wide(out, panel: dict, spec) -> tuple[bool, str]:
    """校验求值结果的形状与有效性。

    入参: out 求值结果；panel 输入面板；spec 算子规格。
    出参: (是否通过, 说明)。
    边界: 窗口类算子允许前 WINDOW-1 行为 NaN；全 NaN 判失败（说明样本/语义不对）。
    异常: out 非 DataFrame 时返回失败说明，不抛。
    """
    ref = panel["$close"]
    if not isinstance(out, pd.DataFrame):
        return False, f"返回类型不是 DataFrame: {type(out).__name__}"
    if out.shape != ref.shape:
        return False, f"形状不一致: {out.shape} vs {ref.shape}"
    finite = int(np.isfinite(out.to_numpy(dtype=float, na_value=np.nan)).sum())
    total = int(out.size)
    if finite == 0:
        return False, "全 NaN"
    valid_ratio = finite / total if total else 0.0
    if spec.category == "ts_window" and valid_ratio < 0.5:
        return False, f"有效样本过少 {valid_ratio:.1%}"
    return True, f"有效 {valid_ratio:.1%}"


def _cmp_native_vs_qlib(expr: str, node, panel: dict, instruments, start, end,
                        warm_rows: int, spec=None) -> tuple[bool, str]:
    """层 B：同一真实面板上比较 grammar 原生求值与 qlib 真跑。

    入参:
        expr: 表达式文本（仅用于报错信息）。
        node: 已解析 AST。
        panel: 真实行情构造的字段宽表。
        instruments/start/end: qlib 取数区间与股票列表。
        warm_rows: 预热行数（前 N 行不参与比较）。
        spec: 算子规格；用于判断 NaN 口径差异是否为已文档化行为。
    出参: (是否通过, 说明含最大绝对/相对差与 NaN 口径差异)。
    边界:
        qlib 结果缺列或为空判失败（无法对拍）。
        数值比较只在"双方都非 NaN"的格子上做：本项目部分算子按 spec.nan_policy
        （skip_missing / false_on_nan / cond_nan_true）有意与 qlib 不同口径，
        这些位置的 NaN 差异记为"已文档化口径差异"，不算失败；
        preserve_missing 类算子仍要求 NaN 位置一致。
    异常: qlib 侧异常由调用方捕获并记为失败。
    """
    from qlworks.mining import expression_adapters as EA

    native = G.evaluate(node, panel)
    qlib = EA.QlibAdapter().evaluate(node, instruments, start, end)
    if qlib is None or qlib.empty:
        return False, "qlib 返回空结果"
    common_cols = [c for c in native.columns if c in qlib.columns]
    common_idx = native.index.intersection(qlib.index)
    if not common_cols or len(common_idx) <= warm_rows:
        return False, "无共同比对区间"
    a = native.loc[common_idx, common_cols].to_numpy(dtype=float, na_value=np.nan)[warm_rows:]
    b = qlib.loc[common_idx, common_cols].to_numpy(dtype=float, na_value=np.nan)[warm_rows:]
    both_nan = np.isnan(a) & np.isnan(b)
    one_nan = np.isnan(a) ^ np.isnan(b)
    valid = ~np.isnan(a) & ~np.isnan(b)
    nan_mismatch_ratio = float(one_nan.sum()) / max(one_nan.size, 1)

    if valid.any():
        va, vb = a[valid], b[valid]
        abs_diff = np.abs(va - vb)
        scale = max(float(np.nanmax(np.abs(vb))), 1e-12)
        max_abs = float(abs_diff.max())
        max_rel = float(abs_diff.max() / scale)
        num_ok = bool(np.allclose(va, vb, rtol=1e-4, atol=1e-6 * scale))
    else:
        max_abs = max_rel = 0.0
        num_ok = False

    nan_policy = (getattr(spec, "nan_policy", "") or "") if spec is not None else ""
    documented_divergence = nan_policy in {
        "skip_missing", "false_on_nan", "cond_nan_true", "nan_participates_as_extreme",
    }
    nan_ok = nan_mismatch_ratio <= 0.01 or documented_divergence
    ok = num_ok and nan_ok
    detail = (f"最大绝对差 {max_abs:.2e}（相对 {max_rel:.2e}），"
              f"可比格子 {int(valid.sum())}/{int(valid.size)}，NaN 位置差异 {nan_mismatch_ratio:.2%}")
    if nan_mismatch_ratio > 0.01 and documented_divergence:
        detail += f"（已文档化：nan_policy={nan_policy}，与 qlib 刻意不同口径）"
    return ok, detail


def audit(use_qlib: bool, limit: int | None, qlib_inst: int, qlib_dates: int) -> list:
    """执行两层审计，返回逐算子结果列表。

    入参:
        use_qlib: 是否执行层 B（需要 qlib 与本地行情）。
        limit: 仅审计前 N 个算子（调试用）。
        qlib_inst/qlib_dates: 层 B 的股票数与交易日数（控制耗时）。
    出参: [{"operator","category","layer_a","layer_b","native_detail","qlib_detail"}]。
    异常: 单个算子的异常被捕获并记为该算子失败，不中断整体审计。
    """
    panel = build_synthetic_panel()
    specs = OS.list_operator_specs()
    if limit:
        specs = specs[:limit]
    rows = []

    qlib_ctx = None
    if use_qlib:
        qlib_ctx = _prepare_qlib(qlib_inst, qlib_dates)

    for spec in specs:
        row = {
            "operator": spec.name, "category": spec.category,
            "qlib_supported": spec.qlib_supported, "duckdb_support": spec.duckdb_support,
            "layer_a": "FAIL", "layer_b": "N/A",
            "native_detail": "", "qlib_detail": "",
        }
        expr = _TPL.get(spec.name) or _auto_expr(spec)
        row["expr"] = expr
        node = None
        try:
            node = G.parse(expr)
            G.validate(node) if hasattr(G, "validate") else None
            out = G.evaluate(node, panel)
            ok, detail = _check_wide(out, panel, spec)
            row["layer_a"] = "OK" if ok else "FAIL"
            row["native_detail"] = detail
        except Exception as exc:  # noqa: BLE001 单算子失败不应中断审计
            row["native_detail"] = f"{type(exc).__name__}: {exc}"
            node = None

        if use_qlib and spec.qlib_supported and node is not None and qlib_ctx:
            try:
                ok_b, detail_b = _cmp_native_vs_qlib(
                    expr, node, qlib_ctx["panel"], qlib_ctx["instruments"],
                    qlib_ctx["start"], qlib_ctx["end"], qlib_ctx["warm_rows"],
                    spec=spec,
                )
                row["layer_b"] = "OK" if ok_b else "FAIL"
                row["qlib_detail"] = detail_b
            except Exception as exc:  # noqa: BLE001
                row["layer_b"] = "FAIL"
                row["qlib_detail"] = f"{type(exc).__name__}: {exc}"
        elif use_qlib and spec.qlib_supported and node is not None and not qlib_ctx:
            row["layer_b"] = "SKIP"
            row["qlib_detail"] = "qlib 不可用或取数失败"
        rows.append(row)
        print(f"  {row['operator']:16s} A={row['layer_a']:4s} B={row['layer_b']:4s} "
              f"{row['native_detail'][:60]}")
    return rows


def _prepare_qlib(n_inst: int, n_dates: int) -> dict | None:
    """准备层 B 的真实面板：取行情字段并构造宽表。

    入参: n_inst 股票数；n_dates 交易日数。
    出参:
        {"panel": {字段: 宽表}, "instruments": [...], "start": "YYYY-MM-DD",
         "end": "YYYY-MM-DD", "warm_rows": int}；取数失败返回 None。
    边界:
        区间固定在数据末端 n_dates 个交易日，并前推 40 个自然日保证预热样本。
    """
    try:
        import qlib
        from qlib.config import REG_CN
        from qlib.data import D

        from qlworks.config import QLIB_DATA_DIR

        qlib.init(provider_uri=str(QLIB_DATA_DIR), region=REG_CN,
                  joblib_backend="threading", maxtasksperchild=1)
        ins_file = Path(str(QLIB_DATA_DIR)) / "instruments" / "main_board.txt"
        if not ins_file.exists():
            print(f"[层B] 股票池文件缺失: {ins_file}")
            return None
        codes = [ln.split()[0] for ln in ins_file.read_text(encoding="utf-8").splitlines()
                 if ln.strip()][:n_inst]
        cal = D.calendar(start_time="2019-01-01", end_time="2030-01-01")
        if len(cal) < n_dates + 60:
            return None
        end = pd.Timestamp(cal[-1])
        start = pd.Timestamp(cal[-n_dates])
        fetch_from = (start - pd.Timedelta(days=40)).strftime("%Y-%m-%d")
        fields = ["$close", "$open", "$high", "$low", "$volume", "$amount",
                  "$circ_mv", "$total_mv"]
        raw = D.features(codes, fields, fetch_from, end.strftime("%Y-%m-%d"))
        if raw is None or raw.empty:
            return None
        panel = {}
        for f in fields:
            if f not in raw.columns.get_level_values(0):
                continue
            wide = raw[f].unstack("instrument")
            wide.columns = [str(c).lower() for c in wide.columns]
            panel[f] = wide.sort_index()
        warm_rows = int((panel["$close"].index < start).sum())
        print(f"[层B] 真实面板 {len(codes)} 只 × {len(panel['$close'])} 日"
              f"（预热 {warm_rows} 行，比对区间 {start.date()} ~ {end.date()}）")
        return {"panel": panel, "instruments": [c.lower() for c in codes],
                "start": start.strftime("%Y-%m-%d"), "end": end.strftime("%Y-%m-%d"),
                "warm_rows": warm_rows}
    except Exception as exc:  # noqa: BLE001 层 B 是增强项，失败不影响层 A 结论
        print(f"[层B] 准备失败: {type(exc).__name__}: {exc}")
        traceback.print_exc(limit=1)
        return None


def main() -> int:
    """命令行入口：运行审计、落 CSV、打印汇总与失败清单。

    出参: 0 表示全部通过；1 表示存在失败算子。
    """
    ap = argparse.ArgumentParser(description="算子健康度审计（层A 引擎 / 层B 跨后端）")
    ap.add_argument("--no-qlib", action="store_true", help="只跑层 A，不调用 qlib")
    ap.add_argument("--limit", type=int, default=None, help="只审计前 N 个算子")
    ap.add_argument("--qlib-inst", type=int, default=20, help="层B 股票数（默认 20）")
    ap.add_argument("--qlib-dates", type=int, default=160, help="层B 交易日数（默认 160）")
    ap.add_argument("--out", default=None, help="CSV 输出路径（默认 outputs/operator_health_<ts>.csv）")
    args = ap.parse_args()

    t0 = time.perf_counter()
    print(f"[审计] 算子总数 {len(OS.list_operator_specs())}，层B={'关' if args.no_qlib else '开'}")
    rows = audit(not args.no_qlib, args.limit, args.qlib_inst, args.qlib_dates)

    out = Path(args.out) if args.out else (
        ROOT / "outputs" / f"operator_health_{time.strftime('%Y%m%d_%H%M%S')}.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    a_fail = [r["operator"] for r in rows if r["layer_a"] != "OK"]
    b_run = [r for r in rows if r["layer_b"] in ("OK", "FAIL")]
    b_fail = [r["operator"] for r in b_run if r["layer_b"] == "FAIL"]
    print(f"\n[汇总] 层A 通过 {len(rows) - len(a_fail)}/{len(rows)}；"
          f"层B 参与 {len(b_run)}、通过 {len(b_run) - len(b_fail)}")
    if a_fail:
        print(f"  层A 失败: {a_fail}")
    if b_fail:
        print(f"  层B 失败: {b_fail}")
    print(f"[输出] {out}（耗时 {time.perf_counter() - t0:.1f}s）")
    return 0 if not (a_fail or b_fail) else 1


if __name__ == "__main__":
    raise SystemExit(main())

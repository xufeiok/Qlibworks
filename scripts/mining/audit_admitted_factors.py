"""入池（admitted）因子三项离线审计：价格暴露 / 同质相关 / 2023+ 样本外。

设计原则:
    1. 输入只取干净清单 factor_data/factor_sets/mining_admitted_h*.json（按周期分组），
       后续新入池因子自动纳入，无需改脚本。
    2. 三项审计互相独立、可单独跳过；所有判定阈值写在文件顶部并输出到报告，避免事后改口径。
    3. 决策不使用 2023+ 数据（避免测试期泄漏）：同质相关只在 2020-2022 计算；2023+ 只做 OOS 验证。

口径与事实源:
    - 价格/行业市值暴露: LiteEval 800 股抽样面板（2010-2022，含 $sw_l1 与 $circ_mv），
      复用 _exposure_metrics_wide（price_r2 / resid_keep / indmv_ic 与快筛、深评同源）。
      缓存键 = 表达式 + 周期 + 抽样股数 + 面板窗口 + 股票池名 + qlib 数据源签名
      （日历/股票池/字段 bin/标签管线源码），数据源或股票池变化后 --incremental 旧结果自动失效。
      价格门阈值与 mine_factors / verify_price_gate 一致：price_r2 > 0.30 或
      resid_keep 落在 (0, 0.50) ∪ (-inf, 0] 判为价格伪装。
      行业/市值污染阈值：indmv_ic 符号翻转或 |indmv_ic / ic|<0.50；
      value/quality 视为硬门（与 _exposure_metrics_wide 设计一致），量价族仅预警。
    - 同质相关: factor_stats.compute_correlation_matrix（与准入第一关同一实现），
      窗口 2020-01-01 ~ 准入截止日前一天（严格早于 ADMISSION_CUTOFF_DATE）；>=0.70 高同质、0.50~0.70 预警。
    - 2023+ 样本外: warehouse 物化因子值 + main_board DK_L 中性化标签（与深评/准入同一
      load_label_frame 口径），daily_ic_series + calc_ic_stats 计算 IC / ICIR_NW / t_nw，
      对照 factor_assets 里入池时（深评阶段）冻结的 ic_mean / icir_nw。
      OOS 判据：方向一致 + |t_nw|>=2.0 + |IC_oos|/|IC_is|>=0.50 + 分年符号稳定。

输出:
    factor_data/reports/admitted_audit/audit_<ts>.json / .md 以及 latest.json / latest.md
    factor_data/reports/admitted_audit/oos_review_watchlist.json（2023+ OOS 人工复核清单）

OOS 处理规则（重要）:
    2023+ 样本外转「需处理」= 进人工复核/watchlist，**不删除、不退役、不移出候选池**。
    原因：用测试期数据剔除因子属于选择偏差泄漏；OOS 只作监测信号，退役必须人工确认
    （先备份候选池再走 retire 流程）。只有 2023 前审计（价格暴露/正交/同质）未过的因子
    才会被 --quarantine-failed 隔离。
    周期监控入口：`python scripts/mining/audit_admitted_factors.py --review-only`
    只读既有审计登记档刷新复核清单，不重算、不依赖新挖掘，可挂计划任务/cron。
    人工复核完成后用 `--close-review <因子名> [...]` 显式关闭条目（幂等、不自动退役因子）。
    建议调度（未内置定时任务）：每日盘后或每周一开盘前执行一次 `--review-only`
    （秒级只读登记档）；关闭条目按人工复核结论再显式执行 `--close-review`。

用法:
    python scripts/mining/audit_admitted_factors.py
    python scripts/mining/audit_admitted_factors.py --skip-exposure   # 只跑同质+OOS
    python scripts/mining/audit_admitted_factors.py --review-only     # 只刷新 OOS 复核清单
    python scripts/mining/audit_admitted_factors.py --close-review M_XXXXXXXX
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from qlworks.asset_catalog import FactorAssetCatalog          # noqa: E402
from qlworks.config import QLIB_DATA_DIR                      # noqa: E402
from qlworks.evaluation.factor_stats import (                 # noqa: E402
    compute_correlation_matrix,
    daily_ic_series,
    load_label_frame,
    load_warehouse_series,
    qlib_source_signature,
)
from qlworks.evaluation.ic_analysis import calc_ic_stats       # noqa: E402
from qlworks.mining import grammar as G                       # noqa: E402
from qlworks.mining.lite_eval import LiteEval                 # noqa: E402
from qlworks.pipeline_config import (                         # noqa: E402
    ADMISSION_CUTOFF_DATE,
    INSTRUMENTS,
    admission_window_years_for_horizon,
)

FACTOR_SETS_DIR = ROOT / "factor_data" / "factor_sets"
WAREHOUSE_ROOT = ROOT / "factor_data" / "warehouse"
LABEL_CACHE_DIR = ROOT / "factor_data" / "mining" / "cache" / "labels"
OUT_DIR = ROOT / "factor_data" / "reports" / "admitted_audit"
AUDIT_REGISTRY = OUT_DIR / "factor_audit_registry.json"
# 2023+ 样本外转"需处理"时的人工复核清单（只登记，不删除、不移出候选池）
REVIEW_QUEUE = OUT_DIR / "oos_review_watchlist.json"

# ── 预注册阈值 ──
PRICE_R2_MAX = 0.30          # 价格暴露门：price_r2 上限
RESID_KEEP_MIN = 0.50        # 价格暴露门：剔除 log(价格) 后 IC 保留率下限
INDMV_KEEP_MIN = 0.50        # 行业+市值双正交后 IC 保留率下限
HOMOGENEITY_RED = 0.70       # 同组两两相关红线（与准入第一关阈值一致）
HOMOGENEITY_WARN = 0.50      # 同组两两相关预警线
OOS_T_MIN = 2.0              # OOS 显著性下限（|t_nw|）
OOS_DECAY_MIN = 0.50         # OOS IC 相对入池时 IC 保留率下限
OOS_START = "2023-01-01"
# OOS 标签中性化口径：base=行业+市值（历史）；extended=追加动量/反转/beta 风格列
STYLE_SET = "base"
EXPOSURE_PANEL_START = "2010-01-01"
# 暴露面板结束日由准入截止日派生（截止日前一天），保证面板严格早于 ADMISSION_CUTOFF_DATE，
# 避免 cutoff 变更后仍沿用硬编码日期造成前视泄漏。
EXPOSURE_PANEL_END = (pd.Timestamp(ADMISSION_CUTOFF_DATE) - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
HOMOGENEITY_START = "2020-01-01"
HOMOGENEITY_END = EXPOSURE_PANEL_END
LITE_N = 800


def _iso_window_for_horizon(h: int) -> tuple[str, str]:
    """返回指定周期官方准入研究窗口（严格早于 ADMISSION_CUTOFF_DATE）。"""
    cutoff = ADMISSION_CUTOFF_DATE
    years = admission_window_years_for_horizon(int(h), 3)
    start_date = pd.Timestamp(cutoff).replace(year=pd.Timestamp(cutoff).year - int(years))
    end_date = pd.Timestamp(cutoff) - pd.Timedelta(days=1)
    return start_date.strftime("%Y-%m-%d"), end_date.strftime("%Y-%m-%d")


def load_admitted_groups(root: Path) -> tuple[dict[int, list[dict]], dict[str, dict]]:
    """从统一资产目录读取全部 admitted 因子（不依赖导出清单，避免审计/过滤循环依赖）。"""
    groups: dict[int, list[dict]] = {}
    assets: dict[str, dict] = {}
    try:
        with FactorAssetCatalog(root=root) as catalog:
            for asset in catalog.list_assets(statuses=("admitted",)):
                nm = asset["name"]
                assets[nm] = asset
                horizon = asset.get("label_horizon")
                if horizon is None:
                    horizon = asset.get("suggested_rebalance_days")
                try:
                    h = int(round(float(horizon)))
                except (TypeError, ValueError):
                    continue
                definition = asset.get("definition") or {}
                expression = definition.get("expression") or {}
                qlib_expr = asset.get("expression_qlib") or (
                    expression.get("qlib") if isinstance(expression, dict) else ""
                ) or ""
                if not qlib_expr:
                    continue
                groups.setdefault(h, []).append({
                    "name": nm,
                    "category": asset.get("family") or "",
                    "horizon": h,
                    "expression": qlib_expr,
                })
    except Exception as exc:
        raise RuntimeError(
            f"统一资产目录读取失败，拒绝静默跳过 admitted 因子: {exc}"
        ) from exc
    return groups, assets


def _finite(v) -> float | None:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if np.isfinite(f) else None


def _audit_source_sig(
    qlib_data_dir: str | Path | None = None,
    instruments: str | None = None,
) -> str:
    """审计缓存的数据源签名（复用 factor_stats.qlib_source_signature 同一口径）。

    入参:
        qlib_data_dir: Qlib 数据根目录；None 时取全局 QLIB_DATA_DIR。
        instruments: 股票池名；None 时取全局 INSTRUMENTS。
    出参:
        16 位数据源内容签名（日历/股票池/相关字段 bin/标签管线源码摘要）。
    说明:
        暴露/OOS 缓存键共用本签名，Qlib 数据重物化或股票池文件更新后旧缓存自动失效；
        单次审计运行内由调用方计算一次并复用，避免逐因子重复扫描字段 bin。
    """
    qdir = Path(qlib_data_dir) if qlib_data_dir is not None else Path(QLIB_DATA_DIR)
    pool = str(instruments or INSTRUMENTS)
    return qlib_source_signature(qdir, pool)


def _exposure_sig(
    expr: str,
    h: int,
    n: int,
    *,
    instruments: str | None = None,
    source_sig: str | None = None,
) -> str:
    """暴露审计缓存签名（面板区间/样本量/表达式/周期/股票池/数据源任一变化即失效）。

    入参:
        expr: 因子表达式。
        h: 标签周期。
        n: LiteEval 抽样股数。
        instruments: 股票池名；None 时取全局 INSTRUMENTS。
        source_sig: 已算好的数据源签名；None 时现算（批量调用应显式传入）。
    出参:
        缓存签名串（含版本号，便于整体失效旧口径缓存）。
    """
    pool = str(instruments or INSTRUMENTS)
    sig = source_sig if source_sig is not None else _audit_source_sig(instruments=pool)
    return (f"exp_v2|{EXPOSURE_PANEL_START}~{EXPOSURE_PANEL_END}|n={int(n)}|h{int(h)}"
            f"|pool={pool}|src={sig}|{expr}")


def _oos_sig(
    expr: str,
    h: int,
    oos_end: str,
    *,
    instruments: str | None = None,
    source_sig: str | None = None,
) -> str:
    """OOS 审计缓存签名（区间终点/表达式/周期/股票池/数据源任一变化即失效）。

    入参/出参同 _exposure_sig；oos_end 为 OOS 区间实际终点（由交易日历决定）。
    """
    pool = str(instruments or INSTRUMENTS)
    sig = source_sig if source_sig is not None else _audit_source_sig(instruments=pool)
    return f"oos_v2|{OOS_START}~{oos_end}|h{int(h)}|pool={pool}|src={sig}|{expr}"


def run_exposure_audit(groups: dict[int, list[dict]],
                       cached: dict[str, dict] | None = None,
                       n: int = LITE_N,
                       *,
                       instruments: str | None = None,
                       qlib_data_dir: str | Path | None = None) -> dict:
    """价格暴露 + 行业/市值双正交审计（LiteEval 2010-2022 面板，复用缓存）。

    cached: {因子名: registry 条目}；仅有 exposure 子记录且签名一致的因子会跳过重算。
    instruments/qlib_data_dir: 参与缓存键的股票池与数据源；None 时取全局配置。
    """
    t0 = time.monotonic()
    pool = str(instruments or INSTRUMENTS)
    source_sig = _audit_source_sig(qlib_data_dir, pool)
    records: dict[str, dict] = {}
    needed: dict[int, list[dict]] = {}
    for h, factors in sorted(groups.items()):
        for f in factors:
            nm = f["name"]
            old = ((cached or {}).get(nm) or {}).get("exposure") or {}
            sig = _exposure_sig(f["expression"], h, n, instruments=pool,
                                source_sig=source_sig)
            if old and old.get("_exposure_sig") == sig:
                records[nm] = dict(old)
            else:
                needed.setdefault(int(h), []).append(f)
    if not needed:
        print(f"[暴露审计] 全部命中缓存（{len(records)} 个因子）")
        return {"seconds": round(time.monotonic() - t0, 1), "records": records,
                "cached": len(records)}

    lite = LiteEval(n_instruments=n, start=EXPOSURE_PANEL_START,
                    end=EXPOSURE_PANEL_END, seed=7)
    lite.prepare()
    print(f"[暴露审计] 面板就绪 {time.monotonic() - t0:.1f}s "
          f"({len(lite.instruments)} 股 × {len(lite._dates)} 日)")

    for h, factors in sorted(needed.items()):
        lite.use_horizon(int(h))
        lite._ensure_label_wide()
        wides: dict[str, pd.DataFrame] = {}
        for f in factors:
            try:
                node = G.parse(f["expression"])
                wides[f["name"]] = G.evaluate(node, lite.panel)
            except Exception as exc:  # noqa: BLE001
                records[f["name"]] = {"error": f"LiteEval 求值失败: {exc}"}
        if not wides:
            continue
        idx = lite._label_wide.index
        cols = lite._label_wide.columns
        y_full = lite._label_wide.to_numpy(dtype="float64")

        daily = lite._daily_ic_wide(wides)
        # 全样本 IC（与 indmv_ic 同窗口，用于计算 indmv 保留率）
        ones = pd.Series(1.0, index=list(wides))
        nuniq1 = pd.Series(1, index=list(wides))
        full_metrics, _ = lite._metrics_core(daily, ones, nuniq1, list(wides))

        # 官方准入窗口内指标（校核，与冻结深评口径互为参考）
        is_start, is_end = _iso_window_for_horizon(h)
        mask = (idx >= pd.Timestamp(is_start)) & (idx <= pd.Timestamp(is_end))
        y_win = y_full[mask]
        y_valid = np.isfinite(y_win).sum()
        cov, nuniq = {}, {}
        for nm, w in wides.items():
            v = w.reindex(index=idx[mask], columns=cols).to_numpy(dtype="float64")
            finite = np.isfinite(v)
            cov[nm] = float((finite & np.isfinite(y_win)).sum()) / y_valid if y_valid else 0.0
            nuniq[nm] = int(np.unique(v[finite]).size)
        win_metrics, _ = lite._metrics_core(
            daily.loc[mask], pd.Series(cov), pd.Series(nuniq), list(wides)
        )

        expo = lite._exposure_metrics_wide(wides, indmv_names=list(wides))

        for f in factors:
            nm = f["name"]
            if nm not in wides or nm not in expo.index:
                records.setdefault(nm, {"error": "缺少暴露指标"})
                continue
            er = expo.loc[nm]
            ic_full = _finite(full_metrics.loc[nm, "ic"])
            ic_win = _finite(win_metrics.loc[nm, "ic"])
            icir_win = _finite(win_metrics.loc[nm, "icir_nw"])
            price_r2 = _finite(er.get("price_r2"))
            resid_keep = _finite(er.get("resid_keep"))
            indmv_ic = _finite(er.get("indmv_ic"))
            indmv_keep = (indmv_ic / ic_full) if (indmv_ic is not None and ic_full not in (None, 0.0)) else None

            price_fail = False
            price_note = "通过"
            if price_r2 is None or resid_keep is None:
                price_note = "暴露指标缺失(跳过价格门)"
            else:
                hits = []
                if price_r2 > PRICE_R2_MAX:
                    hits.append(f"price_r2={price_r2:.3f}>{PRICE_R2_MAX}")
                if resid_keep <= 0 or resid_keep < RESID_KEEP_MIN:
                    hits.append(f"resid_keep={resid_keep:.3f}")
                if hits:
                    price_fail = True
                    price_note = "价格伪装嫌疑: " + ", ".join(hits)

            indmv_fail = False
            indmv_note = "通过"
            if indmv_ic is None or ic_full is None or indmv_keep is None:
                indmv_note = "indmv 指标缺失(跳过)"
            else:
                hits = []
                if ic_full * indmv_ic < 0:
                    hits.append("正交后方向翻转")
                if abs(indmv_keep) < INDMV_KEEP_MIN:
                    hits.append(f"保留率={indmv_keep:.1%}")
                if hits:
                    indmv_fail = True
                    indmv_note = "行业/市值污染: " + ", ".join(hits)

            records[nm] = {
                "_exposure_sig": _exposure_sig(f.get("expression") or "", h, n,
                                               instruments=pool, source_sig=source_sig),
                "horizon": int(h),
                "family": f.get("category") or "",
                "expression": f.get("expression") or "",
                "ic_is_window": ic_win,
                "icir_nw_is_window": icir_win,
                "ic_full_sample": ic_full,
                "px_corr": _finite(er.get("px_corr")),
                "price_r2": price_r2,
                "resid_keep": resid_keep,
                "resid_ic": _finite(er.get("resid_ic")),
                "resid_icir": _finite(er.get("resid_icir")),
                "indmv_ic": indmv_ic,
                "indmv_icir": _finite(er.get("indmv_icir")),
                "indmv_keep": indmv_keep,
                "price_fail": bool(price_fail),
                "price_note": price_note,
                "indmv_fail": bool(indmv_fail),
                "indmv_note": indmv_note,
            }
        print(f"[暴露审计] horizon={h}: {len(wides)} 个因子完成")
    return {"seconds": round(time.monotonic() - t0, 1), "records": records}


def run_homogeneity_audit(groups: dict[int, list[dict]]) -> dict:
    """同组内两两截面 RankIC 相关矩阵与高同质聚类。"""
    t0 = time.monotonic()
    out: dict[str, dict] = {}
    for h, factors in sorted(groups.items()):
        names = [f["name"] for f in factors]
        if len(names) < 2:
            continue
        mat = compute_correlation_matrix(WAREHOUSE_ROOT, names, HOMOGENEITY_START, HOMOGENEITY_END)
        if mat.empty:
            out[str(h)] = {"error": "相关矩阵为空（缺 warehouse 数据）"}
            continue
        mat = mat.round(4)
        pairs = []
        max_abs = {n: 0.0 for n in names}
        for i in range(len(names)):
            for j in range(i + 1):
                a, b = names[i], names[j]
                if i == j or a not in mat.index or b not in mat.columns:
                    continue
                c = _finite(mat.loc[a, b])
                if c is None:
                    continue
                pairs.append({"a": a, "b": b, "corr": round(c, 4)})
                max_abs[a] = max(max_abs[a], abs(c))
                max_abs[b] = max(max_abs[b], abs(c))
        pairs.sort(key=lambda p: -abs(p["corr"]))

        # 高同质聚类（|corr| >= HOMOGENEITY_RED 的连通分量）
        adj = {n: set() for n in names}
        for p in pairs:
            if abs(p["corr"]) >= HOMOGENEITY_RED:
                adj[p["a"]].add(p["b"])
                adj[p["b"]].add(p["a"])
        clusters: list[list[str]] = []
        seen: set[str] = set()
        for n in names:
            if n in seen:
                continue
            stack, comp = [n], set()
            while stack:
                cur = stack.pop()
                if cur in seen:
                    continue
                seen.add(cur)
                comp.add(cur)
                stack.extend(adj[cur] - seen)
            if len(comp) > 1:
                clusters.append(sorted(comp))

        out[str(h)] = {
            "matrix": mat.to_dict(),
            "pairs": pairs,
            "clusters": clusters,
            "max_abs_corr": {k: round(v, 4) for k, v in max_abs.items()},
            "window": f"{HOMOGENEITY_START}~{HOMOGENEITY_END}",
        }
        print(f"[同质审计] horizon={h}: 最高相关 {pairs[0]['corr']:+.3f}" if pairs else
              f"[同质审计] horizon={h}: 无配对")
    return {"seconds": round(time.monotonic() - t0, 1), "groups": out}


def run_oos_audit(groups: dict[int, list[dict]], assets: dict[str, dict],
                  cached: dict[str, dict] | None = None,
                  *,
                  instruments: str | None = None,
                  qlib_data_dir: str | Path | None = None) -> dict:
    """2023+ 样本外验证：main_board DK_L 中性化标签 + warehouse 物化因子值。

    cached: {因子名: registry 条目}；oos 子记录签名一致时跳过重算（标签构建也跳过）。
    instruments/qlib_data_dir: 参与缓存键的股票池与数据源；None 时取全局配置。
    """
    t0 = time.monotonic()
    import qlib
    from qlib.config import REG_CN
    from qlib.data import D

    pool = str(instruments or INSTRUMENTS)
    source_sig = _audit_source_sig(qlib_data_dir, pool)
    qlib.init(provider_uri=str(qlib_data_dir or QLIB_DATA_DIR), region=REG_CN,
              joblib_backend="threading")
    cal = D.calendar(start_time=OOS_START)
    if len(cal) == 0:
        return {"error": "qlib 日历为空", "records": {}}
    oos_end = str(pd.Timestamp(cal[-1]))[:10]
    print(f"[OOS] 区间 {OOS_START} ~ {oos_end}（股票池 {pool}）")

    records: dict[str, dict] = {}
    needed: dict[int, list[dict]] = {}
    for h, factors in sorted(groups.items()):
        for f in factors:
            nm = f["name"]
            old = ((cached or {}).get(nm) or {}).get("oos") or {}
            sig = _oos_sig(f["expression"], h, oos_end, instruments=pool,
                           source_sig=source_sig)
            if old and old.get("_oos_sig") == sig:
                records[nm] = dict(old)
            else:
                needed.setdefault(int(h), []).append(f)
    if not needed:
        print(f"[OOS] 全部命中缓存（{len(records)} 个因子）")
        return {"seconds": round(time.monotonic() - t0, 1), "oos_start": OOS_START,
                "oos_end": oos_end, "records": records, "cached": len(records)}

    labels: dict[int, pd.Series | None] = {}
    for h in sorted(needed):
        expr = f"Ref($close, -{int(h)}) / Ref($open, -1) - 1"
        lname = f"LABEL_{int(h)}D"
        t_l = time.monotonic()
        lab = load_label_frame(
            expr, lname, pool, Path(qlib_data_dir or QLIB_DATA_DIR),
            OOS_START, oos_end, horizon=int(h), cache_dir=LABEL_CACHE_DIR,
            style_set=STYLE_SET,
        )
        labels[h] = lab
        print(f"[OOS] horizon={h} 标签 {'就绪' if lab is not None else '构建失败'} "
              f"{time.monotonic() - t_l:.1f}s")

    for h, factors in sorted(needed.items()):
        lab = labels.get(int(h))
        for f in factors:
            nm = f["name"]
            base = {"horizon": int(h), "family": f.get("category") or "",
                    "expression": f.get("expression") or ""}
            if lab is None:
                records[nm] = {**base, "error": "OOS 标签不可用"}
                continue
            series = load_warehouse_series(WAREHOUSE_ROOT, nm, OOS_START, oos_end)
            if series is None or series.empty:
                records[nm] = {**base, "error": "warehouse 无 OOS 区间数据"}
                continue
            ic_s = daily_ic_series(series, lab, min_cross=20)
            if ic_s.empty:
                records[nm] = {**base, "error": "OOS IC 序列为空"}
                continue
            stats = calc_ic_stats(ic_s, annual_factor=252.0, horizon=int(h))
            stats.pop("ic_series", None)
            n_obs = int(ic_s.dropna().shape[0])
            t_nw = (stats.get("icir_nw") or 0.0) * np.sqrt(n_obs / 252.0) if n_obs > 0 else 0.0
            by_year = {int(y): round(float(v), 5)
                       for y, v in ic_s.groupby(ic_s.index.year).mean().items()}

            is_metrics = (assets.get(nm) or {}).get("metrics") or {}
            is_ic = _finite(is_metrics.get("ic_mean"))
            is_icir = _finite(is_metrics.get("icir_nw"))

            sign_ok = None
            decay = None
            reasons = []
            if is_ic not in (None, 0.0):
                sign_ok = bool((stats["ic_mean"] or 0.0) * is_ic > 0)
                decay = abs(stats["ic_mean"]) / abs(is_ic)
                if not sign_ok:
                    reasons.append("方向翻转")
                if decay < OOS_DECAY_MIN:
                    reasons.append(f"IC保留={decay:.0%}<50%")
            else:
                reasons.append("缺入池基准IC")
            if abs(t_nw) < OOS_T_MIN:
                reasons.append(f"|t_nw|={abs(t_nw):.2f}<2")
            years = list(by_year.values())
            if is_ic not in (None, 0.0) and len(years) >= 2:
                same = sum(1 for v in years if v * is_ic > 0)
                if same < max(2, len(years) - 1):
                    reasons.append(f"分年同号仅{same}/{len(years)}年")

            if sign_ok is False:
                oos_status = "预警(方向翻转)"
            elif reasons:
                oos_status = "观察"
            else:
                oos_status = "通过"

            records[nm] = {
                **base,
                "_oos_sig": _oos_sig(f.get("expression") or "", h, oos_end,
                                     instruments=pool, source_sig=source_sig),
                "n_days": n_obs,
                "ic_oos": stats.get("ic_mean"),
                "icir_oos": stats.get("icir"),
                "icir_nw_oos": stats.get("icir_nw"),
                "t_nw_oos": round(float(t_nw), 3),
                "win_rate_oos": stats.get("win_rate"),
                "t_stat_oos": stats.get("t_stat"),
                "ic_by_year": by_year,
                "is_ic": is_ic,
                "is_icir_nw": is_icir,
                "sign_ok": sign_ok,
                "decay": round(float(decay), 4) if decay is not None else None,
                "reasons": reasons,
                "status": oos_status,
            }
            print(f"[OOS] {nm}: IC {stats.get('ic_mean'):+.4f} | "
                  f"t_nw {t_nw:+.2f} | {oos_status}")
    return {"seconds": round(time.monotonic() - t0, 1), "oos_start": OOS_START,
            "oos_end": oos_end, "records": records}


def assemble_verdicts(groups, assets, exposure, homogeneity, oos) -> dict[str, dict]:
    """合并三项审计，生成每因子红旗/黄旗与处理建议。"""
    exp_records = (exposure or {}).get("records") or {}
    oos_records = (oos or {}).get("records") or {}
    homo_groups = (homogeneity or {}).get("groups") or {}

    per_factor: dict[str, dict] = {}
    for h, factors in sorted(groups.items()):
        hg = homo_groups.get(str(h)) or {}
        max_corr = hg.get("max_abs_corr") or {}
        clusters = hg.get("clusters") or []
        in_cluster = {n: i for i, comp in enumerate(clusters) for n in comp}
        for f in factors:
            nm = f["name"]
            family = f.get("category") or ""
            red: list[str] = []
            warn: list[str] = []

            er = exp_records.get(nm) or {}
            if er.get("error"):
                warn.append(er["error"])
            if er.get("price_fail"):
                red.append(er.get("price_note") or "价格暴露门未过")
            elif "嫌疑" in str(er.get("price_note") or ""):
                warn.append(er.get("price_note"))
            if er.get("indmv_fail"):
                if family in ("quality", "value"):
                    red.append(er.get("indmv_note") or "行业/市值正交不达标")
                else:
                    warn.append(er.get("indmv_note") or "行业/市值正交偏弱")

            mc = max_corr.get(nm)
            if mc is not None:
                if mc >= HOMOGENEITY_RED:
                    red.append(f"同组同质(最大|corr|={mc:.3f}>=0.70)")
                elif mc >= HOMOGENEITY_WARN:
                    warn.append(f"同组相关偏高(最大|corr|={mc:.3f})")

            orr = oos_records.get(nm) or {}
            if orr.get("error"):
                warn.append(orr["error"])
            else:
                st = orr.get("status")
                if st and st.startswith("预警"):
                    red.append("2023+ 样本外方向翻转")
                elif st == "观察":
                    warn.append("2023+ 样本外未达判据: " + "；".join(orr.get("reasons") or []))

            if red:
                status = "需处理"
                advice = "建议复核/退役（先备份候选池，再走 retire 流程）"
            elif warn:
                status = "观察"
                advice = "可保留但降权或补充复核，训练时不宜给高权重"
            else:
                status = "通过"
                advice = "三项审计通过，可按当前周期正常进入训练"
            per_factor[nm] = {
                "horizon": int(h),
                "family": family,
                "expression": f.get("expression") or "",
                "red_flags": red,
                "warn_flags": warn,
                "status": status,
                "advice": advice,
                "cluster": in_cluster.get(nm),
            }
    return per_factor


def _fmt(v, pct=False, sign=True):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "—"
    if pct:
        return f"{v:.1%}"
    return f"{v:+.4f}" if sign else f"{v:.4f}"


def build_markdown(groups, exposure, homogeneity, oos, verdicts, meta) -> str:
    lines: list[str] = []
    lines.append("# 入池挖掘因子三项审计报告")
    lines.append("")
    lines.append(f"- 生成时间：{meta['generated_at']}")
    lines.append("- 输入：统一因子资产目录 `factor_assets`（`status=admitted`；"
                 + "、".join(f"h{h}={len(v)}" for h, v in sorted(groups.items())) + "）")
    lines.append("- 审计项：① 价格/行业市值暴露（LiteEval 2010-2022） ② 同组同质相关（2020-2022） ③ 2023+ 样本外验证")
    lines.append("- 阈值：`price_r2>0.30` 或 `resid_keep<0.50` → 价格伪装；`|indmv_ic/ic|<0.50` 或方向翻转 → 行业/市值污染（value/quality 硬门）；"
                 "`|corr|>=0.70` 高同质、`>=0.50` 预警；OOS：方向一致 且 `|t_nw|>=2` 且 `IC保留>=50%` 且分年同号")
    lines.append("")

    # ── ① 暴露审计 ──
    lines.append("## ① 价格 / 行业市值暴露审计")
    lines.append("")
    lines.append("| 因子 | 家族 | H | IS IC | price_r2 | resid_keep | indmv_keep | 判定 |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---|")
    exp_records = (exposure or {}).get("records") or {}
    for h, factors in sorted(groups.items()):
        for f in factors:
            nm = f["name"]; er = exp_records.get(nm) or {}
            if er.get("error"):
                lines.append(f"| {nm} | {f.get('category','')} | {h} | — | — | — | — | {er['error']} |")
                continue
            notes = []
            if er.get("price_fail"):
                notes.append("❌" + (er.get("price_note") or ""))
            if er.get("indmv_fail"):
                notes.append("⚠️" + (er.get("indmv_note") or ""))
            verdict = "；".join(notes) if notes else "通过"
            lines.append(
                f"| {nm} | {f.get('category','')} | {h} | {_fmt(er.get('ic_is_window'))} | "
                f"{_fmt(er.get('price_r2'), sign=False)} | {_fmt(er.get('resid_keep'), pct=True)} | "
                f"{_fmt(er.get('indmv_keep'), pct=True)} | {verdict} |"
            )
    lines.append("")

    # ── ② 同质审计 ──
    lines.append(f"## ② 同组同质相关（{HOMOGENEITY_START} ~ {HOMOGENEITY_END}，RankIC 相关）")
    lines.append("")
    homo_groups = (homogeneity or {}).get("groups") or {}
    for h, factors in sorted(groups.items()):
        hg = homo_groups.get(str(h)) or {}
        if hg.get("error"):
            lines.append(f"- h{h}：{hg['error']}")
            continue
        pairs = hg.get("pairs") or []
        hi = [p for p in pairs if abs(p["corr"]) >= HOMOGENEITY_WARN]
        lines.append(f"**h{h}**（{len(factors)} 个因子）")
        if hi:
            lines.append("")
            lines.append("| 因子A | 因子B | corr | 级别 |")
            lines.append("|---|---|---:|---|")
            for p in hi:
                lvl = "❌高同质" if abs(p["corr"]) >= HOMOGENEITY_RED else "⚠️偏高"
                lines.append(f"| {p['a']} | {p['b']} | {p['corr']:+.3f} | {lvl} |")
        else:
            lines.append("- 无 |corr|>=0.50 的配对（同组较分散）")
        clusters = hg.get("clusters") or []
        if clusters:
            lines.append("")
            lines.append("- 高同质聚类（|corr|>=0.70）：" + "；".join("{" + ", ".join(c) + "}" for c in clusters))
        lines.append("")

    # ── ③ OOS ──
    lines.append(f"## ③ 2023+ 样本外验证（{meta.get('oos_start')} ~ {meta.get('oos_end')}）")
    lines.append("")
    oos_records = (oos or {}).get("records") or {}
    lines.append("| 因子 | H | IS IC | IS ICIR_NW | OOS IC | OOS ICIR_NW | t_nw | IC保留 | OOS胜率 | 分年IC | 判定 |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|")
    for h, factors in sorted(groups.items()):
        for f in factors:
            nm = f["name"]; orr = oos_records.get(nm) or {}
            if orr.get("error"):
                lines.append(f"| {nm} | {h} | — | — | — | — | — | — | — | — | {orr['error']} |")
                continue
            yrs = " ".join(f"{y}:{v:+.4f}" for y, v in sorted((orr.get("ic_by_year") or {}).items()))
            st = orr.get("status", "—")
            if orr.get("reasons"):
                st = f"{st}（{'；'.join(orr['reasons'])}）"
            lines.append(
                f"| {nm} | {h} | {_fmt(orr.get('is_ic'))} | {_fmt(orr.get('is_icir_nw'))} | "
                f"{_fmt(orr.get('ic_oos'))} | {_fmt(orr.get('icir_nw_oos'))} | "
                f"{orr.get('t_nw_oos', 0.0):+.2f} | {_fmt(orr.get('decay'), pct=True)} | "
                f"{_fmt(orr.get('win_rate_oos'), sign=False)} | {yrs} | {st} |"
            )
    lines.append("")

    # ── 综合结论 ──
    lines.append("## 综合结论与建议")
    lines.append("")
    lines.append("| 因子 | H | 家族 | 结论 | 原因 | 建议 |")
    lines.append("|---|---:|---|---|---|---|")
    for h, factors in sorted(groups.items()):
        for f in factors:
            nm = f["name"]; v = verdicts.get(nm) or {}
            reasons = "；".join((v.get("red_flags") or []) + (v.get("warn_flags") or [])) or "三项均达标"
            lines.append(
                f"| {nm} | {h} | {v.get('family','')} | {v.get('status','—')} | {reasons} | {v.get('advice','')} |"
            )
    lines.append("")
    counts = {}
    for v in verdicts.values():
        counts[v["status"]] = counts.get(v["status"], 0) + 1
    lines.append("汇总：" + " / ".join(f"{k} {v}" for k, v in sorted(counts.items())))
    lines.append("")

    lines.append("## 口径与注意事项")
    lines.append("")
    lines.append("- 暴露审计：LiteEval 800 股分层抽样面板（2010-2022，缓存命中），"
                 "`_exposure_metrics_wide` 与挖掘快筛/深评同源；标签为 DK_L 行业+市值中性化、可交易过滤后的周频口径。")
    lines.append("- 同质相关：`factor_stats.compute_correlation_matrix` 与准入第一关同一实现；"
                 "窗口统一 2020-2022（严格早于准入截止日 2023-01-01，不触碰测试期；warehouse 数据起于 2020-01，故 20d 组也按 2020 起算）。")
    lines.append("- OOS：标签由 `load_label_frame` 按 `main_board` + 可交易过滤 + DK_L 中性化构建（与深评/准入同源）；"
                 "因子值取 warehouse 物化序列；`IS IC/ICIR_NW` 为入池时（深评窗口：5d 2020-2022、20d 2018-2022）冻结值。")
    lines.append("- 局限性：800 股抽样面板存在抽样噪声；OOS 判据为复核参考而非自动退役规则，"
                 "任何退役仍需人工确认并备份候选池；同质只检查同周期组内（跨周期因子进入不同模型，不构成同质）。")
    lines.append("- OOS 处置：2023+ 转「需处理」的因子登记 "
                 "`factor_data/reports/admitted_audit/oos_review_watchlist.json`，"
                 "**保留在候选池**（可降权），不自动退役；周期刷新用 `--review-only`。")
    lines.append("- 复现命令：`python scripts/mining/audit_admitted_factors.py`（可加 `--skip-exposure` 跳过耗时项）。")
    lines.append("")
    return "\n".join(lines)


def build_registry_entries(groups, exposure, homogeneity, oos, verdicts,
                           prev: dict | None = None,
                           generated_at: str | None = None) -> dict[str, dict]:
    """把本轮三项审计结果汇总成按因子索引的审计登记档（供导出过滤/展示）。

    说明:
        pre_cutoff_gate_pass 只由 2022 年底前数据的审计项决定（价格暴露/正交/同质）；
        2023+ OOS 仅作监测标记，不参与准入或导出过滤（避免测试期泄漏）。
    """
    now = generated_at or datetime.now().isoformat(timespec="seconds")
    exp_records = (exposure or {}).get("records") or {}
    oos_records = (oos or {}).get("records") or {}
    homo_groups = (homogeneity or {}).get("groups") or {}
    prev = prev or {}
    entries: dict[str, dict] = {}
    for h, factors in sorted(groups.items()):
        hg = homo_groups.get(str(h)) or {}
        max_corr = hg.get("max_abs_corr") or {}
        clusters = hg.get("clusters") or []
        in_cluster = {n for comp in clusters for n in comp}
        for f in factors:
            nm = f["name"]
            family = f.get("category") or ""
            er = exp_records.get(nm) or (prev.get(nm) or {}).get("exposure") or {}
            orr = oos_records.get(nm) or (prev.get(nm) or {}).get("oos") or {}
            v = verdicts.get(nm) or {}
            mc = max_corr.get(nm)
            if mc is None:
                mc = ((prev.get(nm) or {}).get("homogeneity") or {}).get("max_abs_corr")
            level = ("red" if (mc is not None and mc >= HOMOGENEITY_RED)
                     else "warn" if (mc is not None and mc >= HOMOGENEITY_WARN) else "ok")

            pre_pass = True
            if not er or er.get("error") or er.get("price_fail") is None:
                pre_pass = False
            elif er.get("price_fail"):
                pre_pass = False
            if er.get("indmv_fail") and family in ("quality", "value"):
                pre_pass = False
            if level == "red":
                pre_pass = False

            entries[nm] = {
                "name": nm,
                "horizon": int(h),
                "family": family,
                "expression": f.get("expression") or "",
                "exposure": er or None,
                "oos": orr or None,
                "homogeneity": {
                    "level": level,
                    "max_abs_corr": mc,
                    "in_red_cluster": nm in in_cluster,
                    "window": f"{HOMOGENEITY_START}~{HOMOGENEITY_END}",
                },
                "verdict": {
                    "status": v.get("status"),
                    "red_flags": v.get("red_flags") or [],
                    "warn_flags": v.get("warn_flags") or [],
                    "advice": v.get("advice") or "",
                },
                "pre_cutoff_gate_pass": bool(pre_pass),
                "oos_status": orr.get("status") if orr else None,
                "audited_at": now,
            }
    return entries


def _load_review_doc() -> dict:
    """读取 OOS 复核清单文档；文件不存在或损坏时返回空文档。"""
    if not REVIEW_QUEUE.exists():
        return {}
    try:
        doc = json.loads(REVIEW_QUEUE.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return {}
    return doc if isinstance(doc, dict) else {}


def update_oos_review_watchlist(entries: dict[str, dict]) -> list[str]:
    """把 2023+ 样本外转「需处理」的入池因子登记到人工复核清单（不删除、不退役）。

    规则:
        - OOS 只作监测信号：方向翻转 / 未达判据的因子进入人工复核清单，
          保留在候选池 factors 中，训练端照常可见（可降权）；
        - 不因 OOS 结果自动退役：用测试期数据做剔除属于选择偏差泄漏，
          退役仍需人工确认（先备份候选池再走 retire 流程）；
        - 2023 前审计（价格暴露/正交/同质）未过才由 quarantine_failed_factors 隔离；
        - 已通过 --close-review 人工关闭的条目不再重新登记（closed 区保留追溯）。

    入参:
        entries: build_registry_entries 产出的 {因子名: 审计条目}。
    出参:
        本次登记（新增或更新）的因子名列表。
    说明:
        清单落盘 factor_data/reports/admitted_audit/oos_review_watchlist.json，
        按因子名幂等更新；已不在审计范围内的历史条目保留（可人工关闭）。
    """
    doc = _load_review_doc()
    prev: dict[str, dict] = dict(doc.get("factors") or {})
    closed: dict[str, dict] = dict(doc.get("closed") or {})
    flagged: dict[str, dict] = {}
    now = datetime.now().isoformat(timespec="seconds")
    for nm, e in (entries or {}).items():
        if nm in closed:
            # 已人工复核关闭：保持关闭状态，不被后续审计重新登记
            continue
        verdict = e.get("verdict") or {}
        if verdict.get("status") != "需处理":
            continue
        oos = e.get("oos") or {}
        oos_status = e.get("oos_status") or ""
        reds = verdict.get("red_flags") or []
        # 只有与 2023+ 样本外相关的红旗才进复核清单；纯 2023 前问题走隔离
        oos_reds = [r for r in reds if "样本外" in str(r)]
        if not oos_reds:
            continue
        flagged[nm] = {
            "name": nm,
            "horizon": e.get("horizon"),
            "family": e.get("family"),
            "expression": e.get("expression") or "",
            "oos_status": oos_status,
            "oos_ic": oos.get("ic_oos"),
            "oos_icir_nw": oos.get("icir_nw_oos"),
            "oos_t_nw": oos.get("t_nw_oos"),
            "is_ic": oos.get("is_ic"),
            "red_flags": oos_reds,
            "warn_flags": verdict.get("warn_flags") or [],
            "action": "人工复核：保留在候选池（可降权），确认后再决定是否退役",
            "rule": "OOS 只作监测信号，不自动退役（避免测试期选择偏差）",
            "first_seen": now,
            "last_seen": now,
        }
    if not flagged:
        print("[OOS 复核] 无 2023+ 样本外需处理因子")
        return []

    REVIEW_QUEUE.parent.mkdir(parents=True, exist_ok=True)
    for nm, rec in flagged.items():
        old = prev.get(nm) or {}
        if old.get("first_seen"):
            rec["first_seen"] = old["first_seen"]
        prev[nm] = rec

    REVIEW_QUEUE.write_text(json.dumps({
        "_meta": {
            "updated_at": now,
            "note": "2023+ 样本外转「需处理」的人工复核清单；条目保留在候选池，不自动退役",
            "rule": "OOS 仅监测；退役需人工确认并备份候选池",
            "count": len(prev),
            "closed_count": len(closed),
        },
        "factors": prev,
        "closed": closed,
    }, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(f"[OOS 复核] 已登记 {len(flagged)} 个因子 → {REVIEW_QUEUE}")
    for nm, rec in flagged.items():
        print(f"  - {nm}: {'；'.join(rec['red_flags'])}")
    return sorted(flagged)


def close_oos_review_entries(
    names,
    *,
    note: str = "",
    closed_by: str = "manual",
) -> list[str]:
    """显式关闭已人工复核的 OOS 复核条目（幂等，只改复核清单，不自动退役因子）。

    入参:
        names: 待关闭的因子名序列。
        note: 人工复核结论备注。
        closed_by: 关闭来源标记（默认 manual）。
    出参:
        本次新关闭的因子名列表；不存在或已关闭的条目幂等跳过。
    说明:
        从 factors 移入 closed 区保留原记录与关闭时间/备注；不修改候选池与 factor_assets。
    """
    target_names = [str(n) for n in (names or []) if n]
    if not target_names:
        return []
    doc = _load_review_doc()
    active: dict[str, dict] = dict(doc.get("factors") or {})
    closed: dict[str, dict] = dict(doc.get("closed") or {})
    now = datetime.now().isoformat(timespec="seconds")
    newly: list[str] = []
    for nm in target_names:
        if nm in closed:
            continue
        rec = active.pop(nm, None)
        if rec is None:
            continue
        closed[nm] = {
            **rec,
            "closed_at": now,
            "close_note": str(note or ""),
            "closed_by": str(closed_by or "manual"),
        }
        newly.append(nm)
    if not newly:
        print("[OOS 复核] 无可关闭条目（不存在或已关闭）")
        return []
    meta = dict(doc.get("_meta") or {})
    meta.update({
        "updated_at": now,
        "count": len(active),
        "closed_count": len(closed),
    })
    REVIEW_QUEUE.write_text(json.dumps({
        "_meta": meta,
        "factors": active,
        "closed": closed,
    }, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(f"[OOS 复核] 已关闭 {len(newly)} 个复核条目: {newly}（候选池不变，不自动退役）")
    return sorted(newly)


def quarantine_failed_factors(entries: dict[str, dict]) -> list[str]:
    """把未通过「2023 前数据审计」的入池因子移出候选池并标记退役。

    只处理 pre_cutoff_gate_pass=False 的因子；2023+ OOS 预警不在这里自动退役
    （用测试期数据做剔除属于选择偏差泄漏）。返回实际隔离的因子名列表。
    """
    failing = [nm for nm, e in entries.items() if not e.get("pre_cutoff_gate_pass")]
    if not failing:
        print("[审计门] 无需隔离（全部入池因子通过 2023 前审计）")
        return []

    import shutil
    from qlworks.evaluation.factor_stats import load_candidate_pool, save_candidate_pool
    from qlworks.mining.ledger import Ledger

    pool_path = ROOT / "factor_data" / "registry" / "candidate_pool.json"
    pool = load_candidate_pool(pool_path, {})
    names_in_pool = {str(x.get("name")) for x in (pool.get("factors") or [])}
    todo = [nm for nm in failing if nm in names_in_pool]
    if not todo:
        print(f"[审计门] 待隔离因子不在候选池（{failing}），跳过")
        return []

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    bak = pool_path.with_name(f"candidate_pool.json.bak_{stamp}")
    shutil.copy2(pool_path, bak)
    print(f"[审计门] 候选池已备份 → {bak.name}")

    now = datetime.now().isoformat(timespec="seconds")
    pool["factors"] = [x for x in (pool.get("factors") or [])
                       if str(x.get("name")) not in todo]
    retired = pool.setdefault("retired", [])
    retired_names = {str(x.get("name")) for x in retired}
    db = ROOT / "factor_data" / "mining" / "trials.db"
    led = Ledger(str(db))
    try:
        for nm in todo:
            e = entries[nm]
            er = e.get("exposure") or {}
            hmg = e.get("homogeneity") or {}
            reasons = []
            if er.get("price_fail"):
                reasons.append(er.get("price_note") or "价格暴露门未过")
            if er.get("indmv_fail") and e.get("family") in ("quality", "value"):
                reasons.append(er.get("indmv_note") or "行业/市值正交不达标")
            if hmg.get("level") == "red":
                reasons.append(f"同组同质(|corr|={hmg.get('max_abs_corr')}>=0.70)")
            if nm not in retired_names:
                retired.append({
                    "name": nm,
                    "expression": e.get("expression") or "",
                    "category": e.get("family") or "",
                    "retired_at": now,
                    "retired_reason": "自动审计未通过（2023 前数据）: " + "；".join(reasons),
                    "evidence": {
                        "price_r2": er.get("price_r2"),
                        "resid_keep": er.get("resid_keep"),
                        "indmv_keep": er.get("indmv_keep"),
                        "max_abs_corr": hmg.get("max_abs_corr"),
                    },
                    "audit_script": "scripts/mining/audit_admitted_factors.py",
                })
            # 账本标记 reject（附审计证据）
            fp = None
            row = led.conn.execute(
                "SELECT fingerprint FROM factor_assets WHERE name=?", (nm,)
            ).fetchone()
            if row is not None:
                fp = row[0]
            if fp:
                try:
                    led.mark_verdict(
                        fp, "reject", commit=False,
                        deep_reject="audit_gate_fail",
                        audit_gate_fail="; ".join(reasons),
                        audit_pre_cutoff_gate_pass=False,
                        audit_evidence={
                            "price_r2": er.get("price_r2"),
                            "resid_keep": er.get("resid_keep"),
                            "indmv_keep": er.get("indmv_keep"),
                            "max_abs_corr": hmg.get("max_abs_corr"),
                        },
                    )
                except Exception as exc:  # noqa: BLE001
                    print(f"  [审计门] {nm} 账本回写跳过: {exc}")
            print(f"  [审计门] 隔离 {nm}: {'；'.join(reasons)}")
        led.flush()
    finally:
        led.close()

    stats = pool.setdefault("stats", {})
    stats["admitted"] = sum(1 for x in pool["factors"] if x.get("status") == "admitted")
    stats["total_candidates"] = len(pool["factors"])
    stats["retired"] = len(retired)
    pool.setdefault("_meta", {})["updated_at"] = now
    save_candidate_pool(pool, pool_path)
    print(f"[审计门] 已隔离 {len(todo)} 个因子并刷新候选池/因子集合: {todo}")
    return todo


def _harden_stdout_encoding() -> None:
    """避免 Windows GBK 控制台打印报告中的特殊符号时抛出编码错误。"""
    reconfigure = getattr(sys.stdout, "reconfigure", None)
    if not callable(reconfigure):
        return
    try:
        reconfigure(errors="replace")
    except (AttributeError, OSError, ValueError):
        pass


def main(argv=None) -> int:
    _harden_stdout_encoding()
    parser = argparse.ArgumentParser(description="入池挖掘因子三项审计（暴露/同质/2023+样本外）")
    parser.add_argument("--skip-exposure", action="store_true", help="跳过价格暴露审计")
    parser.add_argument("--skip-homogeneity", action="store_true", help="跳过同质相关审计")
    parser.add_argument("--skip-oos", action="store_true", help="跳过 2023+ 样本外验证")
    parser.add_argument("--incremental", action="store_true",
                        help="增量模式：复用 factor_audit_registry.json 中签名一致的暴露/OOS 结果")
    parser.add_argument("--quarantine-failed", action="store_true",
                        help="把未通过 2023 前审计（价格暴露/正交/同质红线）的入池因子移出候选池")
    parser.add_argument("--review-only", action="store_true",
                        help="只从既有审计登记档刷新 2023+ OOS 人工复核清单（不重算、不依赖新挖掘）")
    parser.add_argument("--close-review", nargs="+", metavar="NAME",
                        help="显式关闭已人工复核的 OOS 复核条目（幂等，不修改候选池/不退役因子）")
    parser.add_argument("--close-note", default="",
                        help="--close-review 的复核结论备注")
    parser.add_argument("--out-dir", default=str(OUT_DIR), help="报告输出目录")
    parser.add_argument("--instruments", default=INSTRUMENTS,
                        help="审计股票池名（默认取 pipeline_config.INSTRUMENTS；参与暴露/OOS 缓存键）")
    parser.add_argument("--qlib-data-dir", default=str(QLIB_DATA_DIR),
                        help="Qlib 数据根目录（默认取 config.QLIB_DATA_DIR；参与缓存键）")
    parser.add_argument("--style-set", default="base", choices=("base", "extended"),
                        help="OOS 标签中性化口径：extended 追加动量/反转/beta 风格列")
    parser.add_argument(
        "--allow-catalog-fallback",
        action="store_true",
        help="显式允许资产目录刷新失败时保留旧因子集并继续（打印 WARNING）",
    )
    args = parser.parse_args(argv)
    pool = str(args.instruments or INSTRUMENTS)
    qdir = str(args.qlib_data_dir or QLIB_DATA_DIR)
    global STYLE_SET
    STYLE_SET = str(args.style_set or "base")

    t_all = time.monotonic()
    if args.close_review:
        closed = close_oos_review_entries(
            args.close_review, note=str(getattr(args, "close_note", "") or "")
        )
        print(f"[复核] 关闭完成：本次关闭 {len(closed)} 个条目（幂等，候选池未改动）")
        return 0
    if args.review_only:
        # 周期审计监控入口：只读既有审计登记档 → 刷新 OOS 复核清单，
        # 不重算暴露/同质/OOS，也不依赖新一轮挖掘结果（可放 cron/计划任务）。
        if not AUDIT_REGISTRY.exists():
            print(f"[复核] 审计登记档不存在: {AUDIT_REGISTRY}，请先跑一次完整审计")
            return 1
        registry_doc = json.loads(AUDIT_REGISTRY.read_text(encoding="utf-8"))
        entries = registry_doc.get("factors") or {}
        names = update_oos_review_watchlist(entries)
        print(f"[复核] 完成：{len(names)} 个因子需人工复核（登记档更新于 "
              f"{(registry_doc.get('_meta') or {}).get('updated_at')}）")
        return 0

    groups, assets = load_admitted_groups(ROOT)
    if not groups:
        print("[审计] 没有入池因子（统一资产目录 factor_assets 中无 status=admitted 记录），中止")
        return 1
    print("[审计] 入池因子: " + ", ".join(f"h{h}×{len(v)}" for h, v in sorted(groups.items())))

    registry_doc = {}
    if AUDIT_REGISTRY.exists():
        try:
            registry_doc = json.loads(AUDIT_REGISTRY.read_text(encoding="utf-8"))
        except Exception:
            registry_doc = {}
    cached_factors = registry_doc.get("factors") or {}

    exposure = {} if args.skip_exposure else run_exposure_audit(
        groups, cached=cached_factors if args.incremental else None,
        instruments=pool, qlib_data_dir=qdir)
    homogeneity = {} if args.skip_homogeneity else run_homogeneity_audit(groups)
    oos = {} if args.skip_oos else run_oos_audit(
        groups, assets, cached=cached_factors if args.incremental else None,
        instruments=pool, qlib_data_dir=qdir)
    if oos:
        try:
            from qlworks.mining.ledger import Ledger

            _led = Ledger(str(ROOT / "factor_data" / "mining" / "trials.db"))
            _led.record_oos_access(
                "audit_admitted_factors",
                str(oos.get("oos_start") or OOS_START),
                str(oos.get("oos_end") or ""),
                n_factors=len(oos.get("records") or {}),
                note="2023+ 样本外审计访问",
            )
            _led.close()
        except Exception as exc:
            raise RuntimeError(f"OOS 访问账本写入失败，已中止审计: {exc}") from exc

    verdicts = assemble_verdicts(groups, assets, exposure, homogeneity, oos)
    generated_at = datetime.now().isoformat(timespec="seconds")
    meta = {
        "generated_at": generated_at,
        "groups": {str(h): [f["name"] for f in v] for h, v in groups.items()},
        "thresholds": {
            "price_r2_max": PRICE_R2_MAX, "resid_keep_min": RESID_KEEP_MIN,
            "indmv_keep_min": INDMV_KEEP_MIN, "homogeneity_red": HOMOGENEITY_RED,
            "homogeneity_warn": HOMOGENEITY_WARN, "oos_t_min": OOS_T_MIN,
            "oos_decay_min": OOS_DECAY_MIN,
        },
        "windows": {
            "exposure_panel": f"{EXPOSURE_PANEL_START}~{EXPOSURE_PANEL_END}",
            "homogeneity": f"{HOMOGENEITY_START}~{HOMOGENEITY_END}",
            "oos": f"{(oos or {}).get('oos_start', OOS_START)}~{(oos or {}).get('oos_end', '')}",
            "is_window_by_horizon": {str(h): list(_iso_window_for_horizon(h)) for h in sorted(groups)},
        },
        "oos_start": (oos or {}).get("oos_start", OOS_START),
        "oos_end": (oos or {}).get("oos_end", ""),
        "instruments": pool,
        "elapsed_seconds": round(time.monotonic() - t_all, 1),
    }

    # 仅在未跳项（三项完整/增量）时更新审计登记档，避免 --skip-* 半成品覆盖既有审计结论
    if not (args.skip_exposure or args.skip_homogeneity or args.skip_oos):
        entries = build_registry_entries(groups, exposure, homogeneity, oos,
                                         verdicts, prev=cached_factors,
                                         generated_at=generated_at)
        AUDIT_REGISTRY.parent.mkdir(parents=True, exist_ok=True)
        AUDIT_REGISTRY.write_text(json.dumps({
            "_meta": {
                "updated_at": generated_at,
                "oos_end": meta["oos_end"],
                "thresholds": meta["thresholds"],
                "note": "入池因子自动审计登记档；export_admitted_factor_sets 仅导出 pre_cutoff_gate_pass=True 的因子",
            },
            "factors": entries,
        }, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
        print(f"[审计] 登记档更新: {AUDIT_REGISTRY}（{len(entries)} 个因子）")
        # 2023+ OOS 转「需处理」→ 登记人工复核清单（不删除、不退役、不移出候选池）
        update_oos_review_watchlist(entries)
        # 审计完成后立即刷新干净因子集合（过滤未审计/未过门因子并写入 audit 摘要）
        try:
            with FactorAssetCatalog(root=ROOT) as _cat:
                _written = _cat.export_admitted_factor_sets(ROOT)
            print("[审计] 已刷新入池因子集合: " + ", ".join(
                f"{k}({v})" for k, v in sorted(_written.items())))
        except Exception as exc:  # noqa: BLE001
            if not args.allow_catalog_fallback:
                raise RuntimeError(
                    f"刷新入池因子集合失败，拒绝静默跳过: {exc}"
                ) from exc
            print(
                "[WARNING][审计] 显式允许资产目录刷新失败后继续: "
                f"{exc}"
            )
        if args.quarantine_failed:
            quarantine_failed_factors(entries)
    else:
        print("[审计] 使用了 --skip-* 选项：仅生成报告，不更新审计登记档")

    payload = {
        "meta": meta,
        "verdicts": verdicts,
        "exposure": exposure,
        "homogeneity": homogeneity,
        "oos": oos,
    }

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    json_text = json.dumps(payload, ensure_ascii=False, indent=2, default=str)
    md_text = build_markdown(groups, exposure, homogeneity, oos, verdicts, meta)
    (out_dir / f"audit_{ts}.json").write_text(json_text, encoding="utf-8")
    (out_dir / "latest.json").write_text(json_text, encoding="utf-8")
    (out_dir / f"audit_{ts}.md").write_text(md_text, encoding="utf-8")
    (out_dir / "latest.md").write_text(md_text, encoding="utf-8")

    # 同批审计快照只保留最新 3 组，旧 audit_<ts>.{json,md} 移入 _archive（不删除），
    # latest.{json,md} 始终指向本次结果，不受影响。
    try:
        sys.path.insert(0, str(ROOT / "src"))
        from qlworks.evaluation.report_archive import archive_stale_snapshots

        archive_stale_snapshots(out_dir, prefixes=("audit_",), keep_last=3)
    except Exception as exc:  # noqa: BLE001
        print(f"[审计] 快照归档跳过: {exc}")

    print("\n" + "=" * 78)
    print(md_text)
    print(f"[审计] 报告已写入 {out_dir / 'latest.md'}（耗时 {meta['elapsed_seconds']}s）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

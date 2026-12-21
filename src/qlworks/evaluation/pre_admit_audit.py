"""准入前审计校验：价格暴露 / 同质相关门前移到 factor_screen --admit。

[为什么需要]
    现状：价格暴露门在挖掘快筛（mine_factors，LiteEval 抽样面板）里跑一次，
    同质相关门在准入第一关（factor_stats.compute_correlation_matrix）里跑一次，
    但入池后的复核审计（scripts/mining/audit_admitted_factors.py）会重算一遍
    暴露/同质，于是出现"入池后才发现 price_r2 超标/同组高同质"的返工。

[本模块做什么]
    把 audit_admitted_factors 已在用的两个函数（LiteEval._exposure_metrics_wide、
    factor_stats.compute_correlation_matrix）包成"带表达式级缓存的一次性校验"，
    供 factor_screen 在 --admit 之前调用：
        - 面板只预加载一次（LiteEval 缓存命中约 0~1s，冷启动分钟级）；
        - 单因子暴露含 indmv 实测约 2.8s（800 股 × 3159 日，缓存命中）；
        - 同质相关对 N 个候选 + 现有池实测约 7.5s（3 因子，含序列加载）。
        6 个候选一批总耗时约 10~20s，相对单条深评 5~10 分钟可忽略。

[重要 — 默认开启，可显式关闭]
    factor_screen 的 --admit/--admit-only 默认执行本门（DSHPro 2026-12-21 二轮复核裁决），
    显式 --no-pre-admit-audit 关闭时完全不跑，准入退回原三关口径（等价于该门不存在）。
    启用后准入行为变化：价格暴露/同质红线未过的因子在入池前被拦下，
    不再"先入池再靠复核审计剔除"。本模块只复用既有阈值常量与既有实现，不新增算法。

[口径来源（与既有实现完全一致，不另立标准）]
    价格暴露门：price_r2 > 0.30 或 resid_keep 落在 (0, 0.50) ∪ (-inf, 0]
    行业/市值：indmv_keep < 0.50 且家族为 quality/value（硬门），其余仅预警
    同质红线：同周期组内两两 |corr| >= 0.70
    暴露面板：2010-01-01 ~ (ADMISSION_CUTOFF_DATE - 1 天)，结束日派生而非硬编码

[缓存与失败口径]
    暴露缓存键 = 表达式 + 周期 + 抽样股数 + 面板窗口 + 股票池名 + qlib 数据源签名，
    数据源（日历/股票池/字段 bin/标签管线）变化即失效；
    同质门 fail-closed：相关矩阵缺失/为空/计算异常一律阻断并给出原因
    （组内仅 1 个候选时无配对，显式标记 not_applicable 放行）。
"""

from __future__ import annotations

import hashlib
import json
import time
from datetime import date, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from qlworks.pipeline_config import ADMISSION_CUTOFF_DATE, INSTRUMENTS

# 与 scripts/mining/audit_admitted_factors.py 顶部预注册阈值保持一致
PRICE_R2_MAX = 0.30
RESID_KEEP_MIN = 0.50
INDMV_KEEP_MIN = 0.50
HOMOGENEITY_RED = 0.70
HOMOGENEITY_WARN = 0.50
EXPOSURE_PANEL_START = "2010-01-01"


def derive_exposure_panel_end(cutoff_date: str = ADMISSION_CUTOFF_DATE) -> str:
    """由准入截止日派生暴露面板结束日（截止日前一天，保证面板严格早于 cutoff）。

    入参:
        cutoff_date: 准入数据截止日（不含），ISO 日期字符串。
    出参:
        截止日前一天的 ISO 日期字符串。
    """
    return (date.fromisoformat(str(cutoff_date)) - timedelta(days=1)).isoformat()


EXPOSURE_PANEL_END = derive_exposure_panel_end(ADMISSION_CUTOFF_DATE)
LITE_N = 800

_CACHE_VERSION = "v2"


def _cache_path(cache_dir: Path, key: str) -> Path:
    """暴露缓存文件路径（按表达式+周期+面板/数据源签名分文件）。"""
    return Path(cache_dir) / f"pre_admit_exposure_{_CACHE_VERSION}_{key}.json"


def _resolve_source_signature(
    qlib_data_dir: Optional[str | Path] = None,
    instruments: Optional[str] = None,
) -> str:
    """生成暴露缓存的数据源签名（复用 factor_stats.qlib_source_signature）。

    入参:
        qlib_data_dir: Qlib 数据根目录；None 时取全局 QLIB_DATA_DIR。
        instruments: 股票池名（如 main_board）；None 时取全局 INSTRUMENTS。
    出参:
        数据源内容签名（日历/股票池/相关字段 bin/标签管线源码摘要）。
    说明:
        签名覆盖股票池文件与 qlib features 字段 bin，任一数据源更新都会使旧暴露缓存失效。
    """
    if qlib_data_dir is None:
        from qlworks.config import QLIB_DATA_DIR
        qlib_data_dir = QLIB_DATA_DIR
    pool_name = instruments or INSTRUMENTS
    from .factor_stats import qlib_source_signature

    return qlib_source_signature(Path(qlib_data_dir), str(pool_name))


def expression_cache_key(
    expression: str,
    horizon: int,
    n: int = LITE_N,
    *,
    instruments: Optional[str] = None,
    qlib_data_dir: Optional[str | Path] = None,
    source_sig: Optional[str] = None,
) -> str:
    """表达式级暴露缓存键：表达式 + 周期 + 抽样股数 + 面板窗口 + 数据源签名。

    入参:
        expression: 因子表达式（qlib 语法）。
        horizon: 标签周期。
        n: LiteEval 抽样股数。
        instruments: 股票池名；None 时使用全局 INSTRUMENTS 并参与签名。
        qlib_data_dir: Qlib 数据根目录；None 时使用全局 QLIB_DATA_DIR。
        source_sig: 已计算好的数据源签名（批量调用时复用，避免重复扫描）。
    出参:
        16 位十六进制键。
    说明:
        任一要素（含股票池/qlib 数据源签名）变化即视为不同缓存，避免换数据源后
        复用旧暴露指标。
    """
    pool_name = instruments or INSTRUMENTS
    sig = source_sig if source_sig is not None else _resolve_source_signature(
        qlib_data_dir, pool_name
    )
    raw = "|".join([
        str(expression or ""), str(int(horizon)), str(int(n)),
        EXPOSURE_PANEL_START, EXPOSURE_PANEL_END,
        str(pool_name), str(sig),
    ])
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]


def judge_exposure(record: dict, family: str = "") -> dict:
    """按预注册阈值判定暴露门结论（纯函数，便于单测）。

    入参:
        record: _exposure_metrics_wide 的单因子指标（price_r2/resid_keep/indmv_keep）。
        family: 因子家族；quality/value 的 indmv 为硬门。
    出参:
        {price_fail, indmv_fail, reasons, warn}。
    边界:
        指标缺失（None/NaN）时 fail-closed 判为未通过并给出原因，避免"无数据即放行"。
    """
    def _num(key: str) -> Optional[float]:
        v = record.get(key)
        if v is None:
            return None
        try:
            f = float(v)
        except (TypeError, ValueError):
            return None
        return f if np.isfinite(f) else None

    price_r2 = _num("price_r2")
    resid_keep = _num("resid_keep")
    indmv_keep = _num("indmv_keep")
    reasons: List[str] = []
    warn: List[str] = []

    if price_r2 is None or resid_keep is None:
        reasons.append("暴露指标缺失（price_r2/resid_keep 不可用）")
        price_fail = True
    else:
        price_fail = bool(price_r2 > PRICE_R2_MAX or resid_keep <= 0 or resid_keep < RESID_KEEP_MIN)
        if price_fail:
            reasons.append(f"价格暴露门未过: price_r2={price_r2:.3f}, resid_keep={resid_keep:.3f}")

    indmv_fail = False
    if indmv_keep is not None and indmv_keep < INDMV_KEEP_MIN:
        if family in ("quality", "value"):
            indmv_fail = True
            reasons.append(f"行业/市值正交不达标: indmv_keep={indmv_keep:.3f}")
        else:
            warn.append(f"行业/市值正交偏弱: indmv_keep={indmv_keep:.3f}")

    return {
        "price_fail": price_fail,
        "indmv_fail": indmv_fail,
        "price_r2": price_r2,
        "resid_keep": resid_keep,
        "indmv_keep": indmv_keep,
        "reasons": reasons,
        "warn": warn,
    }


def judge_homogeneity(max_abs_corr: Optional[float]) -> dict:
    """同质门判定（fail-closed）：>=0.70 红线拦下，0.50~0.70 预警放行，缺失矩阵阻断。

    入参:
        max_abs_corr: 同组两两最大 |corr|；None/NaN 表示相关矩阵缺失或为空。
    出参:
        {level, pass, max_abs_corr, reasons}；缺失数据返回 level=unknown 且 pass=False。
    """
    if max_abs_corr is None or not np.isfinite(max_abs_corr):
        return {
            "level": "unknown", "pass": False, "max_abs_corr": None,
            "reasons": ["同质相关矩阵缺失或为空（无法判定同组最大|corr|），按 fail-closed 拦下"],
        }
    mc = float(max_abs_corr)
    if mc >= HOMOGENEITY_RED:
        return {
            "level": "red", "pass": False, "max_abs_corr": mc,
            "reasons": [f"同组同质(最大|corr|={mc:.3f}>=0.70)"],
        }
    if mc >= HOMOGENEITY_WARN:
        return {"level": "warn", "pass": True, "max_abs_corr": mc, "reasons": []}
    return {"level": "ok", "pass": True, "max_abs_corr": mc, "reasons": []}


def load_cached_exposure(
    cache_dir: Path,
    expression: str,
    horizon: int,
    n: int = LITE_N,
    *,
    instruments: Optional[str] = None,
    qlib_data_dir: Optional[str | Path] = None,
    source_sig: Optional[str] = None,
) -> Optional[dict]:
    """读取表达式级暴露缓存；缺失/损坏返回 None（调用方重算）。"""
    path = _cache_path(cache_dir, expression_cache_key(
        expression, horizon, n,
        instruments=instruments, qlib_data_dir=qlib_data_dir, source_sig=source_sig,
    ))
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return None
    return data if isinstance(data, dict) else None


def store_exposure_cache(
    cache_dir: Path,
    expression: str,
    horizon: int,
    record: dict,
    n: int = LITE_N,
    *,
    instruments: Optional[str] = None,
    qlib_data_dir: Optional[str | Path] = None,
    source_sig: Optional[str] = None,
) -> None:
    """写入表达式级暴露缓存（失败只告警，不影响准入主流程）。"""
    path = _cache_path(cache_dir, expression_cache_key(
        expression, horizon, n,
        instruments=instruments, qlib_data_dir=qlib_data_dir, source_sig=source_sig,
    ))
    try:
        Path(cache_dir).mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(record, ensure_ascii=False, default=str), encoding="utf-8")
    except Exception as exc:  # noqa: BLE001
        print(f"[准入前审计] 暴露缓存写入失败 {path.name}: {exc}")


def apply_pre_admit_gate(
    candidates: Sequence[dict],
    *,
    enabled: bool = True,
    cache_dir: Path,
    homogeneity_fn=None,
    lite_eval_factory=None,
    n: int = LITE_N,
    source_sig: Optional[str] = None,
    instruments: Optional[str] = None,
    qlib_data_dir: Optional[str | Path] = None,
    verbose: bool = True,
) -> Tuple[List[dict], List[dict]]:
    """按开关决定是否执行准入前审计门（关闭时完全不跑，返回空拦下集合）。

    入参:
        candidates: 同 run_pre_admit_audit。
        enabled: 是否启用准入前审计；False 时直接返回 ([], [])，不加载面板、不算同质。
        其余参数同 run_pre_admit_audit。
    出参:
        (通过列表, 被拦下列表)；未启用时被拦下列表为空。
    说明:
        关闭分支保持"原三关口径"：调用方据此不修改准入队列，等价于该门不存在。
    """
    if not enabled or not candidates:
        return [], []
    return run_pre_admit_audit(
        candidates,
        cache_dir=cache_dir,
        homogeneity_fn=homogeneity_fn,
        lite_eval_factory=lite_eval_factory,
        n=n,
        source_sig=source_sig,
        instruments=instruments,
        qlib_data_dir=qlib_data_dir,
        verbose=verbose,
    )


def run_pre_admit_audit(
    candidates: Sequence[dict],
    *,
    cache_dir: Path,
    homogeneity_fn=None,
    lite_eval_factory=None,
    n: int = LITE_N,
    source_sig: Optional[str] = None,
    instruments: Optional[str] = None,
    qlib_data_dir: Optional[str | Path] = None,
    verbose: bool = True,
) -> Tuple[List[dict], List[dict]]:
    """对准入候选跑价格暴露 + 同质门校验（表达式级缓存，面板只加载一次）。

    入参:
        candidates: [{name, expression, horizon, family}]；expression 为空则跳过该项校验。
        cache_dir: 暴露缓存目录（建议 factor_data/mining/cache/pre_admit）。
        homogeneity_fn: 可选注入的同质相关计算函数
            signature: (names, horizon) -> {name: max_abs_corr}。
            同质门 fail-closed：homogeneity_fn 未提供/抛异常/返回空矩阵时，候选被阻断并附原因。
        lite_eval_factory: 可选注入的 LiteEval 构造器（单测用），默认 qlworks.mining.lite_eval.LiteEval。
        n: 抽样股数。
        source_sig: 已计算好的数据源签名；None 时按 instruments/qlib_data_dir 计算一次。
        instruments: 实际股票池名（如 factor_screen --pool 指定的池）；None 时取全局 INSTRUMENTS。
            该值参与暴露缓存键，避免自定义池与默认池互相误命中缓存。
        qlib_data_dir: Qlib 数据根目录；None 时取全局 QLIB_DATA_DIR。
    出参:
        (通过列表, 被拦下列表)；被拦下条目附 _pre_admit_skip 与 _pre_admit_reasons。
    说明:
        同质门只对同一周期组内计算，跨周期不构成同质（与复核审计口径一致）。
    边界:
        LiteEval 抽样面板目前固定按全局 INSTRUMENTS 抽样，自定义池只影响缓存键与数据源签名；
        池名与全局不同时打印提示，避免误以为暴露面板换了股票池。
    """
    t0 = time.monotonic()
    passed: List[dict] = []
    blocked: List[dict] = []
    if not candidates:
        return passed, blocked

    pool_name = str(instruments or INSTRUMENTS)
    if source_sig is None:
        source_sig = _resolve_source_signature(qlib_data_dir, pool_name)
    if verbose and pool_name != str(INSTRUMENTS):
        print(f"[准入前审计] 自定义股票池 {pool_name}：暴露缓存按池名隔离，"
              f"LiteEval 抽样面板仍按全局 {INSTRUMENTS} 抽样")

    # ── ① 价格暴露：先查缓存，未命中才构建面板 ──
    need: Dict[int, List[dict]] = {}
    exposure: Dict[str, dict] = {}
    for cand in candidates:
        expr = str(cand.get("expression") or "")
        horizon = int(cand.get("horizon") or 5)
        if not expr:
            continue
        cached = load_cached_exposure(cache_dir, expr, horizon, n, source_sig=source_sig,
                                      instruments=pool_name, qlib_data_dir=qlib_data_dir)
        if cached is not None:
            exposure[cand["name"]] = cached
        else:
            need.setdefault(horizon, []).append(cand)

    if need:
        if lite_eval_factory is None:
            from qlworks.mining.lite_eval import LiteEval as _LiteEval
            lite_eval_factory = _LiteEval
        from qlworks.mining import grammar as G

        lite = lite_eval_factory(n_instruments=n, start=EXPOSURE_PANEL_START,
                                 end=EXPOSURE_PANEL_END, seed=7)
        lite.prepare()
        if verbose:
            print(f"[准入前审计] 面板就绪 {time.monotonic() - t0:.1f}s，待算 {sum(len(v) for v in need.values())} 个因子")
        for horizon, group in sorted(need.items()):
            lite.use_horizon(int(horizon))
            lite._ensure_label_wide()
            wides = {}
            for cand in group:
                try:
                    wides[cand["name"]] = G.evaluate(G.parse(cand["expression"]), lite.panel)
                except Exception as exc:  # noqa: BLE001
                    exposure[cand["name"]] = {"error": f"LiteEval 求值失败: {exc}"}
            if not wides:
                continue
            try:
                metrics = lite._exposure_metrics_wide(
                    wides,
                    indmv_names=[c["name"] for c in group
                                 if (c.get("family") in ("quality", "value"))],
                )
            except Exception as exc:  # noqa: BLE001
                for name in wides:
                    exposure[name] = {"error": f"暴露指标计算失败: {exc}"}
                continue
            for cand in group:
                name = cand["name"]
                if name not in wides:
                    continue
                rec = {}
                if metrics is not None and name in getattr(metrics, "index", []):
                    rec = {k: (None if pd.isna(v) else float(v) if isinstance(v, (int, float, np.floating)) else v)
                           for k, v in metrics.loc[name].items()}
                rec["family"] = cand.get("family") or ""
                exposure[name] = rec
                store_exposure_cache(
                    cache_dir, str(cand.get("expression") or ""), horizon, rec, n,
                    source_sig=source_sig, instruments=pool_name,
                    qlib_data_dir=qlib_data_dir,
                )

    # ── ② 同质相关：按周期组算组内最大 |corr|（缺失/空矩阵 fail-closed）──
    max_corr: Dict[str, float] = {}
    corr_missing: Dict[int, str] = {}
    corr_not_applicable: Dict[int, str] = {}
    if homogeneity_fn is None:
        for cand in candidates:
            h = int(cand.get("horizon") or 5)
            corr_missing.setdefault(
                h, "未提供同质相关计算函数（homogeneity_fn=None），同质门按 fail-closed 阻断",
            )
    else:
        by_h: Dict[int, List[dict]] = {}
        for cand in candidates:
            by_h.setdefault(int(cand.get("horizon") or 5), []).append(cand)
        for horizon, group in sorted(by_h.items()):
            if len(group) < 2:
                # 组内仅 1 个候选：不存在配对，同质门不适用（显式记录，不静默）
                corr_not_applicable[horizon] = (
                    f"同周期组内仅 {len(group)} 个候选，无配对可算同质相关，同质门不适用"
                )
                continue
            try:
                res = homogeneity_fn([c["name"] for c in group], horizon) or {}
            except Exception as exc:  # noqa: BLE001
                corr_missing[horizon] = f"同质相关计算失败(h={horizon}): {exc}"
                print(f"[准入前审计] 同质相关计算失败(h={horizon})，按 fail-closed 阻断: {exc}")
                continue
            if not res:
                corr_missing[horizon] = (
                    f"同质相关矩阵为空(h={horizon})（无同组有效数据），按 fail-closed 阻断"
                )
                print(f"[准入前审计] 同质相关矩阵为空(h={horizon})，按 fail-closed 阻断")
                continue
            for name, value in res.items():
                if value is None:
                    continue
                try:
                    fv = float(value)
                except (TypeError, ValueError):
                    continue
                if np.isfinite(fv):
                    max_corr[name] = fv

    # ── ③ 汇总判定 ──
    for cand in candidates:
        name = cand["name"]
        horizon = int(cand.get("horizon") or 5)
        expo = exposure.get(name)
        reasons: List[str] = []
        skip = ""
        if expo and expo.get("error"):
            reasons.append(str(expo["error"]))
            skip = "pre_admit_exposure_error"
        elif expo:
            verdict = judge_exposure(expo, family=str(cand.get("family") or ""))
            reasons.extend(verdict["reasons"])
            if verdict["price_fail"]:
                skip = "pre_admit_price_gate_fail"
            elif verdict["indmv_fail"]:
                skip = "pre_admit_indmv_gate_fail"
        # 同质门：正常/红线/预警来自 judge_homogeneity；缺失数据 fail-closed；
        # 组内仅 1 个候选时无配对，显式标记 not_applicable（不静默放行）。
        homo: Dict[str, object]
        homo_reasons: List[str]
        if name in max_corr:
            verdict_h = judge_homogeneity(max_corr[name])
            homo = {"level": verdict_h["level"], "pass": verdict_h["pass"]}
            homo_reasons = list(verdict_h["reasons"])
        elif horizon in corr_not_applicable:
            homo = {"level": "not_applicable", "pass": True}
            homo_reasons = [corr_not_applicable[horizon]]
        else:
            homo = {"level": "unknown", "pass": False}
            homo_reasons = [corr_missing.get(
                horizon, f"同质相关矩阵缺失(h={horizon})，无法判定同组最大|corr|，按 fail-closed 阻断",
            )]
        if not homo["pass"]:
            reasons.extend(homo_reasons)
            if not skip:
                skip = (
                    "pre_admit_homogeneity_unavailable"
                    if homo["level"] == "unknown"
                    else "pre_admit_homogeneity_fail"
                )

        if skip:
            blocked.append({**cand, "_pre_admit_skip": skip, "_pre_admit_reasons": reasons})
        else:
            passed.append(cand)

    if verbose:
        print(f"[准入前审计] 通过 {len(passed)} / 拦下 {len(blocked)}"
              f"（耗时 {time.monotonic() - t0:.1f}s）")
        for item in blocked:
            print(f"  - {item['name']}: {item['_pre_admit_skip']} — {'；'.join(item['_pre_admit_reasons'])}")
    return passed, blocked

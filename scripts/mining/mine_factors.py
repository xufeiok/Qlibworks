"""mine_factors.py — 因子自动挖掘主脚本。

[链路]
    生成（模板/随机） → 账本+warehouse 指纹去重 → 抽样快筛（周频 IC） → 配额截断
    → 写 mining_pending.yaml + factor-list.json → 交回既有 A/B/C 管线

[纪律]
    - 本脚本不写 warehouse、不写 registry、不写候选池。
      它只产出"待评估清单"，是否入库由 factor_screen 的 A/B/C 三关决定。
    - 每条试次（含被拒的）都写入账本，保证多重检验的校正基数真实。
    - 通过者按 |ICIR| 排序后按 --quota 截断，避免下游全量计算被冲垮。

[用法]
    # 冒烟（300 条，约 2 分钟）
    python scripts/mining/mine_factors.py --budget 300 --n-instruments 120

    # 正式一批（5000 条，默认最低配置放行 alpha 10 + risk 2）
    python scripts/mining/mine_factors.py --budget 5000 --n-instruments 500

[产出]
    factor_data/mining/trials.db                          试次账本
    factor_data/mining/mine_summary_<ts>.json             本批统计
    factor_data/mining/mining_pending.yaml              待评估因子定义
    factor_data/mining/pending_factors.json               待评估名单（--factor-list 可直接用）
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from qlworks.mining import grammar as G            # noqa: E402
from qlworks.mining import bridge                   # noqa: E402
from qlworks.mining import quota_policy            # noqa: E402 配额口径与 run_daily 共用
from qlworks.mining.generator import Generator      # noqa: E402
from qlworks.mining.ledger import (  # noqa: E402
    LEGACY_PANEL_VERSION,
    Ledger,
    TrialRecord,
)
from qlworks.mining.lite_eval import LiteEval       # noqa: E402
from qlworks.runtime_manifest import collect_runtime_manifest  # noqa: E402
from qlworks.evaluation.weekly_ic import WEEKLY_IC_VERSION  # noqa: E402
from qlworks.experiment_identity import build_experiment_identity  # noqa: E402
from qlworks.pipeline_config import (  # noqa: E402
    COST_MODEL_VERSION,
    ELIGIBILITY_VERSION,
    FAMILY_CORE_THRESHOLDS,
    FAMILY_DEFAULT_HORIZON,
    INSTRUMENTS,
    MINING_END_DATE,
    MINING_START_DATE,
)

import numpy as np                                  # noqa: E402
import pandas as pd                                 # noqa: E402


# 子进程内复用的评测器（Windows spawn 下每个进程各建一份，面板走 parquet 缓存）
_WORKER: Optional[LiteEval] = None

SLOW_LABEL_HORIZON = 20
FAST_LABEL_HORIZON = 5
# 兼容既有统计/Selftest：慢周期家族由单一配置源派生。
SLOW_LABEL_FAMILIES = tuple(
    fam for fam, h in FAMILY_DEFAULT_HORIZON.items() if int(h) == SLOW_LABEL_HORIZON
)
# 家族内做排序的最低样本数：低于此数走"家族绝对门逐条判"（见 _FAMILY_FLOOR）。
# 注意: 绝对门不是免检——家族门槛本身就比全局地板高一档（quality 0.015/0.30 对 0.005/0.14）。
# [2026-12-16 3→20] 原值 3 的实测后果：sentiment 批 12 条候选只放 1 条，其中
#   Ref($turnover_rate,10) |IC|=0.044 |ICIR|=0.55、Log(Max($turnover_rate,250)) |IC|=0.043 |ICIR|=0.67，
#   两条与库内 359 个量价因子的最大相关性都是 0.000（全新信号），ICIR 都是绝对门的 1.4~1.7 倍，
#   却因"族内只有 12 条、前 5% 只能取 1 名"被判分位不足。
#   分位是产能分配，不是质量底线；样本量不该决定谁能过。20 以下一律用绝对门逐条判。
_MIN_FAMILY_QUANTILE_N = 20

# [A1] 家族绝对门槛（与 scripts/training/factor_screen.py 的 FAMILY_DEFS 对齐）。
# 为什么需要：族内分位在小族上失效后会退到"全局地板"（--min-ic 0.005 / --min-icir 0.10），
#   而 quality 族常年只有 1~2 条合格候选，等于该家族从未被自己的 0.015/0.30 量过。
#   quality 2,525 次试次仅 12 条进深评（0.5%），却有相当部分走了这条免检路径。
# 漂移提醒：改 FAMILY_DEFS 的 ic_min/icir_min 必须同步此表，
#          selftest 会断言两者一致（见 selftest_p0.py::check_family_floor_sync）。
_FAMILY_FLOOR = {
    fam: (float(v["ic_min"]), float(v["icir_min"]))
    for fam, v in FAMILY_CORE_THRESHOLDS.items()
    if v.get("ic_min") is not None and v.get("icir_min") is not None
}


# 标签周期覆盖：None=按家族默认（FAMILY_DEFAULT_HORIZON）；设为 5/10/20 等则全家族统一
_HORIZON_OVERRIDE: Optional[int] = None


def _horizon_for_family(family: str) -> int:
    """家族 → 评估标签周期；--label-horizon 覆盖时全家族统一用该周期。"""
    if _HORIZON_OVERRIDE is not None:
        return int(_HORIZON_OVERRIDE)
    return int(FAMILY_DEFAULT_HORIZON.get(family, FAST_LABEL_HORIZON))


_FAMILY_HYPOTHESIS_DIRECTION = {
    "quality": "positive",
    "value": "negative",
    "momentum_price": "positive",
    "sentiment": "positive",
    "risk": "negative",
    "other": "positive",
}


def _pre_evaluation_direction(args, family: str) -> str:
    """在评估前生成候选的显式方向假设。

    入参:
        args: 含 expected_direction 的运行参数；auto 使用家族先验，
            positive/negative 为整批显式覆写。
        family: 表达式形态推断的质检家族。
    出参:
        positive 或 negative。
    边界:
        只依赖预注册假设与家族先验，不读取 IC/ICIR/收益等评估结果。
    异常:
        expected_direction 非法时抛出 ValueError，避免静默产生缺失方向。
    注意:
        该方向在求值前写入账本 gate_json，并随晋升/准入/归档全链路传递。
    """
    override = str(getattr(args, "expected_direction", "auto") or "auto").strip().lower()
    if override in ("positive", "negative"):
        return override
    if override != "auto":
        raise ValueError(
            f"expected_direction 必须为 auto/positive/negative，当前为 {override!r}"
        )
    fam = str(family or "other").strip().lower()
    return _FAMILY_HYPOTHESIS_DIRECTION.get(fam, "positive")


def _candidate_directions(args, fam_of_fp: Dict[str, str]) -> Dict[str, str]:
    """为整批候选指纹生成求值前方向映射。

    入参:
        args: 运行参数，支持 expected_direction=auto/positive/negative。
        fam_of_fp: 指纹到形态推断家族的映射，仅基于表达式结构。
    出参:
        {fingerprint: positive/negative}。
    边界:
        必须在任何 IC/ICIR 求值之前调用；不修改输入字典。
    异常:
        非法 expected_direction 由 _pre_evaluation_direction 抛出。
    注意:
        该映射写回 TrialRecord.extra，作为账本方向事实源。
    """
    return {
        str(fp): _pre_evaluation_direction(args, fam)
        for fp, fam in fam_of_fp.items()
    }


def _build_identity_context(args, lite, panel_version: str, manifest: dict) -> Dict[str, str]:
    """构造挖掘阶段统一实验身份上下文。

    入参:
        args: 含 engine/start/end/n_instruments 的运行参数。
        lite: LiteEval 实例，提供样本与 Qlib 数据源签名。
        panel_version: 由抽样与面板配置生成的版本。
        manifest: 运行时数据快照清单。
    出参:
        可直接传入 build_experiment_identity 的上下文字典。
    边界:
        universe_version 同时编码基础股票池、抽样数量与样本签名，池变化必产生新身份。
    异常:
        lite 缺少签名方法时向上抛出，避免用空版本静默生成身份。
    注意:
        searcher 记录真实搜索来源；trial_kind 固定 auto，仅生产自动挖掘入口使用。
    """
    return {
        "data_snapshot_id": str(manifest.get("data_snapshot_id") or ""),
        "qlib_source_sig": lite.qlib_source_sig(),
        "panel_version": str(panel_version),
        "eligibility_version": ELIGIBILITY_VERSION,
        "engine": str(args.engine),
        "window_start": str(args.start),
        "window_end": str(args.end),
        "universe_version": (
            f"{INSTRUMENTS}:sample_n={int(args.n_instruments)}:{lite._sample_sig()}"
        ),
        "searcher": str(args.engine),
        "trial_kind": "auto",
        "weekly_ic_version": WEEKLY_IC_VERSION,
    }


def _risk_fast_gate(row: dict, min_coverage: float) -> bool:
    """risk 家族快筛门。

    入参:
        row: 单条快筛指标，至少包含 coverage、nunique。
        min_coverage: 最低覆盖率。
    出参:
        数据可用时为 True；risk 不要求 IC/ICIR。
    说明:
        risk 因子用于风控备选池，不是收益预测因子，不能套用 alpha 门槛。
    """
    return (
        not row.get("error")
        and float(row.get("coverage") or 0.0) >= float(min_coverage)
        and int(row.get("nunique") or 0) >= 50
    )


def _dsr_from_weekly_icir(icir: float, n_eff: float, sr_std: float, n_obs: int,
                          skew: float = 0.0, kurt: float = 3.0) -> float:
    """用周频未年化 ICIR 计算 Deflated Sharpe Ratio。

    入参:
        icir: 周频 IC 均值 / 周频 NW 标准差，不再除以 sqrt(52)。
        n_eff: 有效独立试次数。
        sr_std: 周频 ICIR 的经验标准差。
        n_obs: 周频观测数。
        skew/kurt: 显式传入的经验偏度与非超额峰度；省略时为高斯近似，
            由上层报告中的 statistics_mode 明确标注。
    出参:
        DSR 概率。
    """
    from qlworks.mining.overfit import deflated_sharpe

    return deflated_sharpe(
        abs(float(icir)),
        n_trials=max(int(round(float(n_eff))), 1),
        sr_std=float(sr_std),
        n_obs=max(int(n_obs), 2),
        skew=float(skew),
        kurt=float(kurt),
    )


def _sr_std_from_signed_history(values: Sequence[float], n_obs: int) -> float:
    """由带符号周频 ICIR 样本估计 DSR 的先验离散度。

    入参:
        values: 历史试次的带符号周频 ICIR 序列。
        n_obs: 当前周频观测数。
    出参:
        1%/99% 截尾后的样本标准差，并以纯噪声下界 1/sqrt(n_obs) 兜底。
    说明:
        不能对 ICIR 先取绝对值再求标准差，否则半正态折叠会把标准差低估约 40%。
    """
    arr = np.asarray(
        [float(v) for v in values if v is not None and np.isfinite(float(v))],
        dtype=float,
    )
    if arr.size >= 100:
        lo, hi = np.percentile(arr, [1, 99])
        arr = np.clip(arr, lo, hi)
    empirical = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
    noise_floor = 1.0 / np.sqrt(max(int(n_obs or 0), 2))
    return max(empirical, noise_floor)


def _dedup_passing(
    passing: List[Tuple[str, float, float]],
    wk_of: Dict[str, Optional[pd.Series]],
    h_of_fp: Dict[str, int],
    fam_of_fp: Dict[str, str],
    threshold: float,
) -> Tuple[List[Tuple[str, float, float]], List[Tuple[str, str]]]:
    """按同标签周期做批内相关性去重。

    入参:
        passing: 待放行 [(fp, ic, icir), ...]。
        wk_of: 指纹到周频 IC 序列的映射。
        h_of_fp: 指纹到标签周期的映射。
        fam_of_fp: 指纹到家族的映射。
        threshold: 批内冗余阈值。
    出参:
        (保留列表, 剔除列表)；剔除项为 (fp, 命中描述)。
    说明:
        risk 不参与 alpha 去重；5 日与 20 日因子不得互相比较。
    """
    ordered = sorted(passing, key=lambda x: abs(x[2]), reverse=True)
    if threshold <= 0:
        return ordered, []
    kept: List[Tuple[str, float, float]] = []
    dups: List[Tuple[str, str]] = []
    for item in ordered:
        fp = item[0]
        if fam_of_fp.get(fp) == "risk":
            kept.append(item)
            continue
        hit = ""
        for prev in kept:
            prev_fp = prev[0]
            if h_of_fp.get(fp) != h_of_fp.get(prev_fp):
                continue
            corr = _weekly_corr(wk_of.get(fp), wk_of.get(prev_fp))
            if np.isfinite(corr) and abs(corr) >= threshold:
                hit = f"{prev_fp}({corr:+.3f})"
                break
        if hit:
            dups.append((fp, hit))
        else:
            kept.append(item)
    return kept, dups


def align_weekly_by_dates(pairs: list, min_overlap: int = 52) -> list:
    """多序列周频 IC 按公共日期对齐；日期缺失或交集不足时回退原数组顺序。

    直接复用 Ledger._align_ic_entries 单一实现，保持调用签名与 min_overlap 默认值兼容。
    """
    return Ledger._align_ic_entries(pairs, min_overlap=int(min_overlap))


def _load_pbo_series(led, family: str, horizon: int, panel_version: str = "",
                     limit: int = 60) -> List[np.ndarray]:
    """按家族、标签周期与面板版本读取 PBO 所需的 IC 序列（优先按公共日期交集对齐）。

    入参/出参语义与原版一致；当序列均带 ic_weekly_dates 且公共周 >=52 时按日期重排对齐，
    避免不同批次首尾截断后 s[-m:] 把不同自然周当成同一周。
    """
    cols = {r[1] for r in led.conn.execute("PRAGMA table_info(trials)").fetchall()}
    has_dates = "ic_weekly_dates" in cols
    has_gate = "gate_json" in cols
    sel = (
        "SELECT ic_weekly, horizon"
        + (", ic_weekly_dates" if has_dates else "")
        + (", gate_json" if has_gate else "")
        + " FROM trials WHERE family = ? AND horizon = ? "
    )
    args: List = [family, int(horizon)]
    if panel_version:
        sel += " AND panel_version IN (?, ?, '')"
        args.extend([str(panel_version), LEGACY_PANEL_VERSION])
    sel += (
        " AND weekly_ic_version = ? "
        " AND ic_weekly IS NOT NULL AND length(ic_weekly) > 0 "
        "ORDER BY rowid DESC LIMIT ?"
    )
    args.extend([WEEKLY_IC_VERSION, int(limit)])
    rows = led.conn.execute(sel, args).fetchall()
    pairs: list = []
    for row in rows:
        raw = row["ic_weekly"]
        try:
            if isinstance(raw, (bytes, bytearray, memoryview)):
                arr = np.frombuffer(bytes(raw), dtype=np.float32).astype(float)
            elif isinstance(raw, str):
                arr = np.asarray(json.loads(raw), dtype=float)
            else:
                continue
        except Exception:
            continue
        if arr.size >= 52:
            # 按预评估方向对齐符号，避免负向预期因子（如 value/反转）在 PBO 的 argmax(sr_tr) 中被当成最差策略。
            if has_gate and row["gate_json"]:
                try:
                    gate = json.loads(row["gate_json"])
                    if isinstance(gate, dict) and str(gate.get("expected_direction") or "").strip().lower() == "negative":
                        arr = -arr
                except (TypeError, ValueError):
                    pass
            ds = None
            if has_dates and row["ic_weekly_dates"]:
                try:
                    parsed = json.loads(row["ic_weekly_dates"])
                    if isinstance(parsed, list) and len(parsed) == arr.size:
                        ds = [str(d)[:10] for d in parsed]
                except (TypeError, ValueError):
                    ds = None
            pairs.append((ds, arr))
    return align_weekly_by_dates(pairs, min_overlap=52)


def _candidate_pvalue(icir, n_weeks) -> float:
    """由周频 ICIR 与有效周数近似双尾正态 p 值；样本不足或非有限值返回 1.0（保守拦截）。"""
    try:
        v = float(icir)
        nw = int(n_weeks or 0)
    except (TypeError, ValueError):
        return 1.0
    if not math.isfinite(v) or nw < 4:
        return 1.0
    t_stat = abs(v) * math.sqrt(float(nw))
    return float(math.erfc(t_stat / math.sqrt(2.0)))


def _apply_multiplicity_gate(
    passing: list, ledger: Ledger, fam_of_fp: dict, h_of_fp: dict,
    icir_of_fp: dict, n_weeks_of_fp: dict,
    panel_version: str = "", gate: str = "none", alpha: float = 0.05,
    search_space_version: Optional[str] = None,
) -> tuple:
    """显式多重检验硬门（Bonferroni / BHY）；gate='none' 时原样返回。

    分组口径: 按 (family, horizon) 分组，与族内分位配额及 correction_level 一致。
    BHY 语义: bhy_step_up 的 rejected=True 表示拒绝“零预测力”原假设，故保留；
              未被拒绝者标记 fast_reject，不占用后续 DSR/配额名额。
    """
    if gate == "none" or not passing:
        return list(passing), {"method": gate, "dropped": 0}
    groups: dict = {}
    for item in passing:
        fp = item[0]
        groups.setdefault((fam_of_fp.get(fp, "other"), int(h_of_fp.get(fp, 5))), []).append(item)
    kept: list = []
    group_stats = []
    for (fam, h), items in sorted(groups.items()):
        pvals = [_candidate_pvalue(icir_of_fp.get(x[0]), n_weeks_of_fp.get(x[0])) for x in items]
        if gate == "bonferroni":
            corr = ledger.correction_level(
                family=fam, horizon=h, alpha=float(alpha), panel_version=panel_version,
                search_space_version=search_space_version,
            )
            t_crit = float(corr["t_crit"])
            mask = [bool(p <= math.erfc(t_crit / math.sqrt(2.0))) for p in pvals]
            extra_info = {"t_crit": round(t_crit, 4), "n_eff": corr.get("n_eff")}
        else:
            res = ledger.bhy_step_up(pvals, alpha=float(alpha))
            mask = list(res["rejected"])
            extra_info = {"m_eff": res["m_eff"], "p_cutoff": res["p_cutoff"]}
        n_kept = 0
        for item, ok, p in zip(items, mask, pvals):
            if ok:
                kept.append(item)
                n_kept += 1
            else:
                try:
                    ledger.mark_verdict(
                        item[0], "fast_reject", commit=False,
                        multiplicity_gate=gate, multiplicity_p=round(float(p), 6),
                    )
                except Exception:  # noqa: BLE001 mock 账本不支持 mark_verdict 时不阻断
                    pass
        group_stats.append({"family": fam, "horizon": h, "n": len(items),
                            "kept": n_kept, **extra_info})
    dropped_n = len(passing) - len(kept)
    report = {
        "method": gate, "alpha": float(alpha), "tested": len(passing),
        "kept": len(kept), "dropped": dropped_n, "groups": group_stats,
    }
    return kept, report


def precheck_overfit_gates(ledger: Ledger, panel_version: Optional[str] = None) -> dict:
    """准入门预检：统计当前周频口径下各 (family,horizon) 可用于 DSR/PBO 的历史序列数。

    DSR 历史 <2 或 PBO 序列 <3 的组，新候选（除 risk 豁免）会被 fail-closed 拦截。
    panel_version 参数仅作记录：历史重算后旧行 panel_version 各异，预检按组整体可用性统计。
    """
    sql = ("SELECT family, COALESCE(horizon, 5) AS h, COUNT(*) AS n FROM trials "
           "WHERE weekly_ic_version = ? GROUP BY family, COALESCE(horizon, 5) ORDER BY family, h")
    groups = {}
    for r in ledger.conn.execute(sql, (WEEKLY_IC_VERSION,)).fetchall():
        fam, h = str(r["family"]), int(r["h"])
        try:
            dsr_hist = ledger.icir_history(
                family=fam, horizon=h, panel_version=None, transform="weekly_raw_sharpe")
        except TypeError:
            dsr_hist = ledger.icir_history(family=fam, horizon=h, panel_version=None)
        except Exception:
            dsr_hist = []
        try:
            pbo_series = _load_pbo_series(ledger, fam, h, panel_version="", limit=200)
        except Exception:
            pbo_series = []
        groups[f"{fam}/{h}"] = {
            "current_rows": int(r["n"]),
            "dsr_history_n": len(dsr_hist),
            "pbo_series_n": len(pbo_series),
            "dsr_ready": len(dsr_hist) >= 2,
            "pbo_ready": len(pbo_series) >= 3,
        }
    blocked = [k for k, v in groups.items() if not (v["dsr_ready"] and v["pbo_ready"])]
    report = {
        "weekly_ic_version": WEEKLY_IC_VERSION,
        "panel_version": panel_version or "",
        "n_groups": len(groups),
        "n_blocked": len(blocked),
        "blocked_keys": blocked,
        "groups": groups,
    }
    if blocked:
        print(f"  [准入门预检][告警] 共 {len(blocked)}/{len(groups)} 个族-周期组的 DSR/PBO 历史不足，"
              f"非 risk 候选将被 fail-closed 拦截: {blocked[:8]}；"
              "请先运行 scripts/mining/recompute_weekly_ic.py 重算历史周频 IC")
    elif not groups:
        print("  [准入门预检][告警] 账本中尚无当前版本周频 IC 记录，非 risk 候选的 DSR/PBO 将不可用")
    return report


def _overlap_resample_step(horizon: int) -> int:
    """按标签持有期计算 PBO 周频序列的非重叠降采样步长。"""
    return max(int(np.ceil(max(int(horizon or 5), 1) / 5.0)), 1)


def _apply_overfit_gate(
    passing: List[Tuple[str, float, float]],
    ledger,
    fam_of_fp: Dict[str, str],
    h_of_fp: Dict[str, int],
    panel_version: str,
    min_dsr: float,
    max_pbo: float,
    rejected: dict,
    weekly_of: Optional[Dict[str, Sequence[float]]] = None,
) -> Tuple[List[Tuple[str, float, float]], dict]:
    """DSR/PBO 硬门：DSR 不足或家族 PBO 过热时拦截 alpha 候选。

    入参:
        passing: 已通过前序门的候选 [(fp, ic, icir), ...]。
        ledger: 账本实例，调用前须已 flush 本批试次。
        fam_of_fp/h_of_fp: 指纹到家族/标签周期的映射。
        panel_version: 当前快筛面板版本。
        min_dsr: 允许准入的最低 DSR。
        max_pbo: 超过即冻结该家族/周期分组的 PBO 上限。
        rejected: 拒绝计数（就地累加 overfit）。
        weekly_of: 指纹到周频 IC 序列的映射。传入时启用经验矩 DSR；
            任一候选缺序列即 fail-closed。仅旧调用不传时保留显式标注的高斯近似。
    出参:
        (通过候选, 过拟合报告)；计算异常或证据不足时 fail-closed 拦截 alpha。
    异常:
        计算异常会转为空结果；账本回写异常只记录在报告，不再次向外抛出。
    注意:
        risk 家族走独立风险备选池，不参与 alpha 的 DSR/PBO 硬门。
    """
    from qlworks.mining.overfit import pbo as _pbo_fn

    overfit: dict = {"min_dsr": float(min_dsr), "max_pbo": float(max_pbo)}

    def _safe_mark(fp: str, payload: dict) -> Optional[str]:
        """回写拒绝状态；账本故障时返回错误文本，不向主流程继续抛出。"""
        try:
            ledger.mark_verdict(
                fp, "fast_reject", commit=False, overfit_gate=payload
            )
            return None
        except Exception as exc:  # noqa: BLE001
            return str(exc)

    try:
        risk_items = [x for x in passing if fam_of_fp.get(x[0]) == "risk"]
        alpha_items = [x for x in passing if fam_of_fp.get(x[0]) != "risk"]
        if not alpha_items:
            overfit["dsr"] = {"items": []}
            overfit["pbo_by_group"] = {}
            overfit["pbo"] = {"pbo": None, "note": "本批无 alpha 候选"}
            return risk_items, overfit

        # DSR 先按 (family, horizon) 统计样本长度、N_eff 和历史离散度；
        # 避免 5 日/20 日标签混算，也避免风险候选被 alpha 过拟合门误杀。
        group_stats: Dict[Tuple[str, int], dict] = {}
        dsr_rows: List[dict] = []
        dsr_kept: List[Tuple[str, float, float]] = []
        dsr_fails: List[Tuple[Tuple[str, float, float], dict, float]] = []
        for item in alpha_items:
            fp, _ic, icir = item
            fam = fam_of_fp.get(fp) or "other"
            h = int(h_of_fp.get(fp) or _horizon_for_family(fam))
            key = (fam, h)
            if key not in group_stats:
                rows = ledger.conn.execute(
                    "SELECT n_weeks FROM trials WHERE n_weeks IS NOT NULL "
                    "AND n_weeks > 0 AND family = ? AND horizon = ? "
                    "AND panel_version IN (?, ?, '') ORDER BY trial_id DESC LIMIT 200",
                    (fam, h, panel_version, LEGACY_PANEL_VERSION),
                ).fetchall()
                nw = int(np.median([r[0] for r in rows])) if rows else 0
                n_eff_method = ""
                series_coverage = None
                legacy_weekly_ic_count = 0
                requires_reevaluation = False
                try:
                    mult = ledger.multiplicity_summary(
                        family=fam, horizon=h, panel_version=panel_version
                    )
                    n_eff = float(mult.get("n_eff") or 0.0)
                    n_eff_method = str(mult.get("method") or "")
                    series_coverage = float(mult.get("series_coverage", 0.0))
                    legacy_weekly_ic_count = int(
                        mult.get("legacy_weekly_ic_count", 0) or 0
                    )
                    requires_reevaluation = bool(
                        mult.get("requires_reevaluation", False)
                    )
                except (AttributeError, TypeError):
                    n_eff = float(
                        ledger.effective_n(
                            family=fam, horizon=h, panel_version=panel_version
                        ) or 0.0
                    )
                    n_eff_method = "effective_n_fallback"
                if weekly_of is None:
                    hist = ledger.icir_history(
                        limit=2000, family=fam, horizon=h,
                        panel_version=panel_version,
                    )
                    history_transform = "reported_icir_legacy"
                    sr_std = _sr_std_from_signed_history(hist, nw)
                    sr_std_reason = ""
                else:
                    try:
                        hist = ledger.icir_history(
                            limit=2000, family=fam, horizon=h,
                            panel_version=panel_version,
                            transform="weekly_raw_sharpe",
                        )
                    except TypeError:
                        # 旧/替身账本不支持显式变换时，严禁回退旧 reported ICIR。
                        hist = []
                    history_transform = "weekly_raw_sharpe"
                    if len(hist) < 2:
                        sr_std = float("nan")
                        sr_std_reason = "insufficient_comparable_history"
                    else:
                        sr_std = _sr_std_from_signed_history(hist, nw)
                        sr_std_reason = ""
                group_stats[key] = {
                    "n_weeks": nw,
                    "n_eff": n_eff,
                    "sr_std": sr_std,
                    "history_n": len(hist),
                    "history_transform": history_transform,
                    "sr_std_reason": sr_std_reason,
                    "n_eff_method": n_eff_method,
                    "series_coverage": series_coverage,
                    "legacy_weekly_ic_count": legacy_weekly_ic_count,
                    "requires_reevaluation": requires_reevaluation,
                    "statistics_mode": (
                        "empirical" if weekly_of is not None else "assumed_gaussian"
                    ),
                }
            gs = group_stats[key]
            nw = int(gs["n_weeks"])
            n_eff = float(gs["n_eff"])
            sr_std = float(gs["sr_std"])
            dv = np.nan
            stats_mode = "assumed_gaussian" if weekly_of is None else "empirical"
            dsr_reason = ""
            skew_val = 0.0 if weekly_of is None else None
            kurt_val = 3.0 if weekly_of is None else None
            n_obs_val = nw
            sr_weekly_val = (
                round(abs(float(icir)), 4)
                if icir is not None and np.isfinite(icir) else None
            )
            sharpe_transform = "reported_icir_legacy"
            annualized = None
            if weekly_of is None:
                if nw >= 2 and n_eff > 0 and icir is not None and np.isfinite(icir):
                    dv = _dsr_from_weekly_icir(
                        abs(float(icir)), n_eff, sr_std, nw
                    )
            else:
                from qlworks.mining.overfit import deflated_sharpe_from_series

                series = weekly_of.get(fp)
                if series is None:
                    dsr_reason = "missing_weekly_series"
                elif icir is None or not np.isfinite(icir):
                    dsr_reason = "invalid_icir"
                elif int(gs["history_n"]) < 2 or not np.isfinite(sr_std):
                    dsr_reason = "insufficient_comparable_history"
                else:
                    dsr_res = deflated_sharpe_from_series(
                        series,
                        n_trials=max(int(round(float(n_eff))), 1),
                        sr_std=sr_std,
                        min_obs=20,
                        direction=1 if float(icir) >= 0.0 else -1,
                    )
                    stats_mode = str(dsr_res.get("statistics_mode") or "empirical")
                    dsr_reason = str(dsr_res.get("reason") or "")
                    skew_val = dsr_res.get("skew")
                    kurt_val = dsr_res.get("kurt")
                    n_obs_val = int(dsr_res.get("n_obs") or 0)
                    sr_weekly_val = dsr_res.get("sr_weekly")
                    sharpe_transform = str(
                        dsr_res.get("sharpe_transform") or "weekly_raw"
                    )
                    annualized = bool(dsr_res.get("annualized", False))
                    if dsr_res.get("valid"):
                        dv = float(dsr_res["dsr"])
            row = {
                "fp": fp,
                "family": fam,
                "horizon": h,
                "sr_weekly": (
                    round(float(sr_weekly_val), 4)
                    if sr_weekly_val is not None and np.isfinite(float(sr_weekly_val))
                    else None
                ),
                "n_eff": round(n_eff, 1),
                "sr_std": round(sr_std, 4) if np.isfinite(sr_std) else None,
                "n_obs": n_obs_val,
                "dsr": round(float(dv), 4) if np.isfinite(dv) else None,
                "skew": round(float(skew_val), 6) if skew_val is not None else None,
                "kurt": round(float(kurt_val), 6) if kurt_val is not None else None,
                "statistics_mode": stats_mode,
                "sharpe_transform": sharpe_transform,
                "annualized": annualized,
                "history_transform": gs["history_transform"],
                "history_n": int(gs["history_n"]),
                "reason": dsr_reason,
            }
            dsr_rows.append(row)
            if np.isfinite(dv) and float(dv) >= float(min_dsr):
                dsr_kept.append(item)
            else:
                dsr_fails.append((item, row, float(dv)))

        grouped_report = {
            f"{fam}_{h}d": {
                "n_eff": round(float(v["n_eff"]), 1),
                "sr_std": (
                    round(float(v["sr_std"]), 4)
                    if np.isfinite(float(v["sr_std"])) else None
                ),
                "n_obs": int(v["n_weeks"]),
                "history_n": int(v["history_n"]),
                "history_transform": v["history_transform"],
                "sr_std_reason": v["sr_std_reason"],
                "n_eff_method": v["n_eff_method"],
                "series_coverage": v["series_coverage"],
                "legacy_weekly_ic_count": int(v["legacy_weekly_ic_count"]),
                "requires_reevaluation": bool(v["requires_reevaluation"]),
                "statistics_mode": v["statistics_mode"],
            }
            for (fam, h), v in sorted(group_stats.items())
        }
        overfit["dsr"] = {"groups": grouped_report, "items": dsr_rows}
        if len(group_stats) == 1:
            only = next(iter(group_stats.values()))
            overfit["dsr"].update({
                "n_eff": round(float(only["n_eff"]), 1),
                "sr_std": (
                    round(float(only["sr_std"]), 4)
                    if np.isfinite(float(only["sr_std"])) else None
                ),
                "n_obs": int(only["n_weeks"]),
                "history_transform": only["history_transform"],
            })

        mark_errors: Dict[str, str] = {}
        for item, row, raw_dv in dsr_fails:
            rejected["overfit"] += 1
            reason = (
                row.get("reason")
                or ("dsr_below_min" if np.isfinite(raw_dv) else "dsr_not_estimable")
            )
            err = _safe_mark(
                item[0],
                {
                    "reason": reason,
                    "dsr": row["dsr"],
                    "min_dsr": float(min_dsr),
                    "family": row["family"],
                    "horizon": row["horizon"],
                },
            )
            if err:
                mark_errors[item[0]] = err

        # PBO 以 (family, horizon) 为单位；证据不足或 PBO 不可估计时同样冻结，
        # 不把“算不出来”伪装成“没有过拟合”。
        pbo_groups: Dict[str, dict] = {}
        frozen_groups = set()
        kept_groups = sorted({
            (
                fam_of_fp.get(item[0]) or "other",
                int(h_of_fp.get(item[0]) or _horizon_for_family(
                    fam_of_fp.get(item[0]) or "other"
                )),
            )
            for item in dsr_kept
        })
        for fam, h in kept_groups:
            series = _load_pbo_series(
                ledger, family=fam, horizon=h,
                panel_version=panel_version, limit=60,
            )
            key = f"{fam}_{h}d"
            if len(series) >= 3:
                m = min(len(s) for s in series)
                step = _overlap_resample_step(h)
                mat = np.array(
                    [s[-m:][::step] for s in series], dtype=float
                ).T
                res = _pbo_fn(mat)
                raw_pbo = res.get("pbo")
                valid_pbo = raw_pbo is not None and np.isfinite(raw_pbo)
                res["frozen"] = bool(
                    (valid_pbo and float(raw_pbo) > float(max_pbo))
                    or not valid_pbo
                )
                res["reason"] = (
                    "pbo_above_max" if valid_pbo and float(raw_pbo) > float(max_pbo)
                    else ("pbo_not_estimable" if not valid_pbo else "ok")
                )
                res["family"] = fam
                res["horizon"] = h
                res["panel_version"] = panel_version
                res["resample_step"] = step
                pbo_groups[key] = res
            else:
                pbo_groups[key] = {
                    "pbo": None,
                    "family": fam,
                    "horizon": h,
                    "n_factors": len(series),
                    "frozen": True,
                    "reason": "pbo_insufficient_series",
                    "note": f"可用序列仅 {len(series)} 条（需 ≥3）",
                }
            if pbo_groups[key].get("frozen"):
                frozen_groups.add((fam, h))

        overfit["pbo_by_group"] = pbo_groups
        valid_pbo = [
            v for v in pbo_groups.values()
            if v.get("pbo") is not None and np.isfinite(v.get("pbo"))
        ]
        if valid_pbo:
            overfit["pbo"] = dict(
                max(valid_pbo, key=lambda x: int(x.get("n_factors", 0)))
            )
            overfit["pbo"]["note"] = "按家族与 horizon 分组计算；展示样本量最大的分组"
        else:
            overfit["pbo"] = {
                "pbo": None,
                "note": "各家族/周期均缺少可估计 PBO，已按 fail-closed 处理",
            }

        final: List[Tuple[str, float, float]] = []
        rejected_pbo = 0
        for item in dsr_kept:
            fp = item[0]
            fam = fam_of_fp.get(fp) or "other"
            h = int(h_of_fp.get(fp) or _horizon_for_family(fam))
            if (fam, h) in frozen_groups:
                rejected["overfit"] += 1
                rejected_pbo += 1
                err = _safe_mark(
                    fp,
                    {
                        "reason": pbo_groups.get(f"{fam}_{h}d", {}).get(
                            "reason", "pbo_family_frozen"
                        ),
                        "family": fam,
                        "horizon": h,
                        "max_pbo": float(max_pbo),
                    },
                )
                if err:
                    mark_errors[fp] = err
            else:
                final.append(item)

        overfit["rejected_dsr"] = len(dsr_fails)
        overfit["rejected_pbo"] = rejected_pbo
        if mark_errors:
            overfit["mark_errors"] = mark_errors
        p = overfit.get("pbo") or {}
        print(
            f"  [过拟合硬门] DSR 分组={len(group_stats)} "
            f"门槛={min_dsr:.2f} 拦下 {len(dsr_fails)} 条 | "
            f"PBO 冻结分组="
            f"{sorted(f'{f}_{h}d' for f, h in frozen_groups) if frozen_groups else '无'}"
            f"（{p.get('pbo') if p.get('pbo') is not None else 'NA'}）"
        )
        return risk_items + final, overfit
    except Exception as exc:  # noqa: BLE001
        # fail-closed：计算异常时拦截全部候选，但账本回写失败不得二次崩溃。
        overfit["error"] = str(exc)
        mark_errors = {}
        for fp, _ic, _icir in passing:
            rejected["overfit"] += 1
            err = _safe_mark(
                fp,
                {"reason": "overfit_gate_error", "error": str(exc)},
            )
            if err:
                mark_errors[fp] = err
        if mark_errors:
            overfit["mark_errors"] = mark_errors
        print(f"  [过拟合硬门] 计算失败（{exc}），按 fail-closed 全部拦截")
        return [], overfit


def _available_memory_mb() -> Optional[float]:
    """返回当前可用物理内存（MB）；无法获取时返回 None。"""
    try:
        if os.name == "nt":
            import ctypes

            class _MemoryStatusEx(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            status = _MemoryStatusEx()
            status.dwLength = ctypes.sizeof(_MemoryStatusEx)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return float(status.ullAvailPhys) / 1024.0 / 1024.0
            return None
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("MemAvailable:"):
                return float(line.split()[1]) / 1024.0
    except Exception:
        return None
    return None


def _memory_worker_cap(lite: LiteEval) -> int:
    """基于可用内存估计自动 worker 上限，避免 spawn 并发把内存打满。"""
    avail_mb = _available_memory_mb()
    if not avail_mb or avail_mb <= 0:
        return 8
    panel_mb = 0.0
    for p in (lite._panel_mmap_path(), lite._panel_fast_path()):
        if p.exists():
            panel_mb = p.stat().st_size / 1024.0 / 1024.0
            break
    per_worker_mb = max(256.0, panel_mb * 0.5 + 128.0)
    budget_mb = max(avail_mb * 0.65, 512.0)
    return max(1, int(budget_mb // per_worker_mb))


_OP_RE = re.compile(r"([A-Za-z]+)\(")


def _balanced_pick(nodes: Sequence[G.Node], budget: int) -> List[G.Node]:
    """按家族均衡挑选候选，使五大家族样本量相当。

    [为什么需要]
        随机语法树里叶子的抽样概率与字段数量成正比：财务字段 12 个、量价字段 8 个，
        实测 100 条批次里 quality 占 75%、momentum_price 仅 10%。
        家族内分位对小族等于失效（1~5 条无法排序），量价/情绪家族长期挖不动。
    [算法]
        先每族取 floor(budget/族数)，再把各族溢出的候选按原顺序补满剩余额度。
        不改变总预算，也不改变单条候选的质量（族内仍是随机样本）。
    """
    buckets: Dict[str, List[G.Node]] = {}
    order: List[str] = []
    for n in nodes:
        fam = bridge.infer_family(n)
        if fam not in buckets:
            buckets[fam] = []
            order.append(fam)
        buckets[fam].append(n)
    if len(order) <= 1:
        return list(nodes[:budget])
    target = max(1, budget // len(order))
    picked: List[G.Node] = []
    rest: List[G.Node] = []
    for fam in order:
        picked.extend(buckets[fam][:target])
        rest.extend(buckets[fam][target:])
    if len(picked) < budget:
        picked.extend(rest[:budget - len(picked)])
    return picked[:budget]


def _expr_stats(exprs: Sequence[str]) -> Tuple[Dict[str, int], Dict[int, int]]:
    """统计一批表达式的算子出现次数与节点数分布。

    [目的] 语法空间扩张后，必须能验证"新算子真的被采样到了"——
    历史上 Rank 进过白名单但生成器漏采，600 条批次里出现 0 次，属静默失效。
    """
    op_cnt: Dict[str, int] = {}
    node_cnt: Dict[int, int] = {}
    for e in exprs:
        for op in _OP_RE.findall(e):
            op_cnt[op] = op_cnt.get(op, 0) + 1
        # 节点数 ≈ 字段数 + 常量数 + 算子数，足以反映结构复杂度分布
        n = len(re.findall(r"\$[a-z_]+", e)) + len(re.findall(r"\b\d+\b", e)) + len(_OP_RE.findall(e))
        node_cnt[n] = node_cnt.get(n, 0) + 1
    return op_cnt, node_cnt


def _worker_init(n_instruments: int, start: str, end: str, seed: int) -> None:
    """子进程初始化：只建一次面板，之后所有分片复用。"""
    global _WORKER
    _WORKER = LiteEval(n_instruments=n_instruments, start=start, end=end, seed=seed)
    _WORKER.prepare()


def _eval_payload(payload):
    """在单个进程内对一段候选求值 + 快筛指标。

    入参:
        payload = (items, batch_size, horizon)
        items: [(fingerprint, expr_qlib_str), ...]
        horizon: 标签周期（5 或 20）；worker 内按需切换，切换只重建标签宽表
    出参:
        (records, weekly_index)
        records: [{fp, error, ic, icir, ic_std, win_rate, n_weeks, coverage,
                   nunique, weekly, seconds, size_r2, ls_net_*, turnover,
                   price_r2, px_corr, resid_*, indmv_*}, ...]
        注意: 这里必须是显式白名单——漏掉任何一个指标键，下游对应的门就会
            静默失效（P0-4 的价格门曾因此空转数轮而不自知）。
    """
    items, batch_size, horizon = payload[:3]
    # 第 4 位（可选）= 需要行业+市值正交 IC 的家族集合；缺省 None 表示全部计算（兼容旧调用）
    neut_fams = set(payload[3]) if len(payload) > 3 and payload[3] is not None else None
    ev = _WORKER
    if ev is None:
        raise RuntimeError("评测器未初始化：请先调用 _worker_init 或注入全局 _WORKER")
    if int(horizon) != int(getattr(ev, "_active_horizon", 5)):
        ev.use_horizon(int(horizon))
    records = []
    widx = None
    wdates: List[str] = []
    for i in range(0, len(items), max(batch_size, 1)):
        chunk = items[i:i + max(batch_size, 1)]
        nodes: List[Tuple[str, G.Node]] = []
        for fp, expr in chunk:
            try:
                nodes.append((fp, G.parse(expr)))
            except Exception:
                records.append({"fp": fp, "error": True})
        if not nodes:
            continue
        t0 = time.time()
        # 只有质检口径需要正交 IC 的家族才算 indmv_*；其余家族传空列表跳过，
        # 省掉 orthogonalize + 残差 Spearman IC（实测约占单条求值耗时的 34%）
        _indmv = None if neut_fams is None else [
            fp for fp, nd in nodes if bridge.infer_family(nd) in neut_fams]
        metrics, weekly = ev.evaluate_batch(nodes, indmv_names=_indmv)
        dt = time.time() - t0
        if widx is None and not weekly.empty:
            widx = weekly.index
            wdates = [pd.Timestamp(ts).date().isoformat() for ts in weekly.index]
        for fp, _node in nodes:
            if fp not in metrics.index:
                records.append({"fp": fp, "error": True})
                continue
            m = metrics.loc[fp]

            def _f(key: str):
                """从指标行取浮点：键缺失或 NaN 一律返回 None。

                用 None 而不是 NaN，是为了让下游 .get() 能区分
                "没有这项指标"和"有指标但值为空"，两条路径的处理不同。
                """
                if key not in m.index:
                    return None
                v = m[key]
                return float(v) if v == v else None

            def _b(key: str):
                """读取布尔门状态；缺列或缺失值返回 None。"""
                if key not in m.index:
                    return None
                v = m[key]
                return None if pd.isna(v) else bool(v)

            records.append({
                "fp": fp, "error": False,
                "ic": _f("ic"), "icir": _f("icir"),
                "ic_std": _f("ic_std"), "win_rate": _f("win_rate"),
                "n_weeks": int(m["n_weeks"]) if "n_weeks" in m.index and pd.notna(m["n_weeks"]) else 0,
                "coverage": float(m["coverage"]),
                "nunique": int(m["nunique"]),
                # L0/L2 代理指标：市值解释力 + 多空净收益 + 换手（仅记录与结构性淘汰，
                # 实测它们不提升排序质量——与深评档位的秩相关反而下降——所以不进综合分）
                "size_r2": _f("size_r2"),
                "ls_net_annual": _f("ls_net_annual"),
                "ls_net_oos": _f("ls_net_oos"),
                "turnover": _f("turnover"),
                # [2026-12-16 修复] 暴露类指标此前漏在白名单外，导致 P0-4 的价格门
                # （price_r2 / resid_keep）从上线起就一直拿到 None、恒不触发，
                # 批次里"价格伪装 0 条"是假象。indmv_* 是本轮 quality/value 的判定口径。
                "price_r2": _f("price_r2"),
                "px_corr": _f("px_corr"),
                "resid_keep": _f("resid_keep"),
                "resid_ic": _f("resid_ic"),
                "resid_icir": _f("resid_icir"),
                "indmv_ic": _f("indmv_ic"),
                "indmv_icir": _f("indmv_icir"),
                "trade_ok": _b("trade_ok"),
                "exposure_ok": _b("exposure_ok"),
                "weekly": weekly[fp].to_numpy() if fp in weekly.columns else None,
                "weekly_dates": list(wdates) if (fp in weekly.columns and len(wdates) == len(weekly[fp])) else [],
                "seconds": dt / max(len(nodes), 1),
            })
    return records, widx


def amp_ok(corr: float, threshold: float) -> bool:
    """冗余判定：|corr| 是否已超过阈值（NaN 一律视为不冗余）。"""
    return bool(np.isfinite(corr) and abs(corr) >= threshold)


def _weekly_corr(a, b) -> float:
    """两条周频 IC 序列的相关系数（成对剔除缺失，样本不足返回 NaN）。"""
    if a is None or b is None:
        return float("nan")
    x = np.asarray(a, dtype="float64")
    y = np.asarray(b, dtype="float64")
    n = min(len(x), len(y))
    if n < 30:
        return float("nan")
    x, y = x[:n], y[:n]
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 30:
        return float("nan")
    return float(np.corrcoef(x[m], y[m])[0, 1])


def _panel_consistency(ev_aux, items, split_date, ic_keep, ic_main, neut_fps=None) -> dict:
    """辅助抽样面板 + 分时段一致性复核（只对快筛候选，不做全量）。

    设计取舍：对全量候选跑多面板会让求值成本直接翻倍，而快筛的主闸是
    家族内分位配额（每批只放行个位数），真正需要证据的只有这些候选。
    因此主面板全量判定后，对候选再跑一次辅助面板，成本是
    "全量 1 倍 + 若干条"，而不是"N 倍"。

    入参:
        ev_aux:     辅助面板 LiteEval 实例（调用方负责 prepare 与 use_horizon）
        items:      [(fp, node), ...] 待复核候选
        split_date: 时段切分日，前段 <= split_date < 后段
        ic_keep:    辅助面板 |IC| 相对主面板的最低保留比例
        ic_main:    {fp: 主面板 IC}（与判定口径一致，quality/value 传的是正交 IC）
        neut_fps:   需要行业+市值正交的因子集合（与主面板口径一致）。
                    不传会导致"主面板比正交 IC、复核面板比裸 IC"的错位，
                    强度保留判据随之失效。

    出参:
        {fp: {"aux_ic", "aux_icir", "front_ic", "back_ic", "ok", "why"}}

    判据（三条同时满足才 ok）:
        1) 辅助面板 IC 与主面板同号——方向翻转说明是单面板的抽样偶然；
        2) |aux_ic| >= ic_keep*|main_ic|——强度不能崩塌；
        3) 前段与后段 IC 同号——防"只在某一段历史里成立"的伪因子。
    求值失败或有效日不足时 ok=False，由调用方降级而不是静默放行。
    """
    out: dict = {}
    if not items:
        return out
    wides: dict = {}
    for fp, node in items:
        try:
            wides[fp] = G.evaluate(node, ev_aux.panel)
        except Exception as exc:                    # noqa: BLE001
            out[fp] = {"ok": False, "why": f"求值失败:{type(exc).__name__}"}
    if not wides:
        return out
    if neut_fps:
        _sub = {fp: w for fp, w in wides.items() if fp in neut_fps}
        _neu = ev_aux.orthogonalize(_sub) if _sub else {}
        if _neu:
            wides = dict(wides)
            wides.update(_neu)      # 正交版替换裸版，与主面板判定口径对齐
    try:
        daily = ev_aux._daily_ic_wide(wides)
    except Exception as exc:                        # noqa: BLE001
        for fp in wides:
            out[fp] = {"ok": False, "why": f"IC计算失败:{type(exc).__name__}"}
        return out

    split = pd.Timestamp(split_date)
    for fp in wides:
        if fp not in daily.columns:
            out[fp] = {"ok": False, "why": "无可用IC序列"}
            continue
        s = daily[fp].dropna()
        if s.size < 60:                             # 有效日太少，一致性无从判断
            out[fp] = {"ok": False, "why": f"有效日不足({s.size})"}
            continue
        aux_ic = float(s.mean())
        sd = float(s.std(ddof=1))
        aux_icir = aux_ic / sd * np.sqrt(252.0) if sd > 1e-12 else float("nan")
        front_seg = s[s.index <= split]
        back_seg = s[s.index > split]
        front = float(front_seg.mean()) if front_seg.size else float("nan")
        back = float(back_seg.mean()) if back_seg.size else float("nan")

        why = []
        m = ic_main.get(fp)
        if m is not None and np.isfinite(m) and m != 0:
            if aux_ic * m <= 0:
                why.append("方向反转")
            elif abs(aux_ic) < ic_keep * abs(m):
                why.append(f"强度衰减(保留{abs(aux_ic) / abs(m):.0%})")
        if np.isfinite(front) and np.isfinite(back) and front * back <= 0:
            why.append("跨时段反向")
        out[fp] = {
            "aux_ic": round(aux_ic, 5),
            "aux_icir": round(aux_icir, 4) if np.isfinite(aux_icir) else None,
            "front_ic": round(front, 5) if np.isfinite(front) else None,
            "back_ic": round(back, 5) if np.isfinite(back) else None,
            "ok": not why, "why": ";".join(why),
        }
    return out


def load_ref_names() -> List[str]:
    """冗余对照池：factor_data/warehouse 下全部已物化因子（每个目录一个 data.parquet）。

    [2026-12-17 P1-1] 原先只读 registry.json（仅 36 条 factors），而 warehouse 已有
    444 个物化因子，大量已入库因子不在冗余对照池内，重复因子可绕过快筛冗余门。
    现改为直接枚举 warehouse 目录：registry 中存在的排前面（保持稳定顺序），
    其余按名称排序追加；ref 周频 IC 结果按名单哈希缓存，名单变化自动重建。
    """
    wh = ROOT / "factor_data" / "warehouse"
    wh_names = sorted(p.name for p in wh.iterdir() if (p / "data.parquet").exists()) \
        if wh.exists() else []
    reg_names: List[str] = []
    try:
        reg = json.loads((ROOT / "factor_data" / "registry" / "registry.json")
                         .read_text(encoding="utf-8"))
        items = reg.get("factors") or []
        if isinstance(items, dict):
            items = [dict(v, name=k) for k, v in items.items()]
        reg_names = [str(it.get("name")) for it in items
                     if isinstance(it, dict) and it.get("name")]
    except Exception:
        reg_names = []
    seen = set()
    out: List[str] = []
    for n in reg_names + wh_names:
        if n not in seen and (wh / n / "data.parquet").exists():
            seen.add(n)
            out.append(n)
    return out


def _load_warehouse_expression_fps(
    warehouse_dir: Optional[Path] = None,
) -> Tuple[set[str], Dict[str, int]]:
    """扫描 warehouse 的 expression.qlib 并生成 grammar 规范指纹。

    入参:
        warehouse_dir: warehouse 根目录；None 时使用 factor_data/warehouse。
    出参:
        (规范指纹集合, 扫描统计)。仅纳入能解析且通过现行 grammar 校验的表达式；
        统计字段用于批次摘要和排查。
    边界:
        目录不存在时返回空集合；单个 meta.json 损坏、缺少 expression.qlib
        或表达式不合规时跳过，不阻断本批挖掘。
    异常:
        文件级异常在函数内消化，避免一条坏元数据拖垮整批生成。
    注意:
        grammar 指纹会规范化交换律顺序，因此等价写法可以命中同一指纹。
    """
    wh = Path(warehouse_dir) if warehouse_dir is not None else (
        ROOT / "factor_data" / "warehouse"
    )
    stats = {
        "meta_files": 0,
        "with_qlib": 0,
        "parsed": 0,
        "valid_expressions": 0,
        "unusable": 0,
    }
    fps: set[str] = set()
    if not wh.exists():
        return fps, stats

    for meta_path in sorted(wh.glob("*/meta.json")):
        stats["meta_files"] += 1
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            stats["unusable"] += 1
            continue
        expression = meta.get("expression") if isinstance(meta, dict) else None
        expr = expression.get("qlib") if isinstance(expression, dict) else None
        if not isinstance(expr, str) or not expr.strip():
            continue
        stats["with_qlib"] += 1
        try:
            node = G.parse(expr.strip())
            stats["parsed"] += 1
        except Exception:
            stats["unusable"] += 1
            continue
        if G.validate(node):
            stats["unusable"] += 1
            continue
        fps.add(G.fingerprint(node))
        stats["valid_expressions"] += 1
    return fps, stats


def main() -> None:
    ap = argparse.ArgumentParser(description="因子自动挖掘（生成 + 快筛 + 落地）")
    ap.add_argument("--budget", type=int, default=300, help="本批试次预算")
    ap.add_argument("--label-horizon", type=int, default=None,
                    help="覆盖家族默认标签周期（如 20）；不传则按 FAMILY_DEFAULT_HORIZON")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--panel-seed", type=int, default=7,
                    help="股票抽样/面板缓存的种子（与生成种子分开：固定它才能跨批次复用同一面板）")
    ap.add_argument("--family", default="auto",
                    help="家族标签；auto=按表达式形态逐条推断（推荐），也可强制指定以覆盖推断")
    ap.add_argument("--expected-direction", default="auto",
                    choices=["auto", "positive", "negative"],
                    help="评估前方向假设：auto=按形态家族先验，positive/negative=整批显式覆写；"
                         "严禁由 ICIR/评估结果推断")
    ap.add_argument("--dedup-corr", type=float, default=0.80,
                    help="批内去重阈值：与已保留者周频 IC 相关超过此值视为同一信号（0 关闭）")
    ap.add_argument("--engine", default="random", choices=["template", "random"],
                    help="template=按深度枚举（有家族配额，覆盖偏前段）；random=随机语法树采样（分布更均匀）")
    ap.add_argument("--quota", type=int, default=10,
                    help="放行至全量计算的条数上限（alpha 家族）；默认与日批深评吞吐匹配")
    ap.add_argument("--min-dsr", type=float, default=0.95,
                    help="过拟合硬门：Deflated Sharpe Ratio 最低准入概率（默认 0.95）")
    ap.add_argument("--max-pbo", type=float, default=0.5,
                    help="过拟合硬门：家族 PBO 超过该值即冻结该家族（默认 0.5）")
    ap.add_argument("--risk-quota", type=int, default=2,
                    help="risk 家族单独的放行名额，不占用 --quota。"
                         "risk 在准入阶段转投风控备选池，与 alpha 名额无关；0 表示不放行 risk")
    ap.add_argument("--enable-cross-section", action="store_true",
                    help="把截面算子（CSRank/CSZScore/CSGroupRank/CSGroupDemean）纳入采样。"
                         "开启后本批试次记录到独立 search_space_version，"
                         "多重检验基数仍按累计口径计算（不会因为换空间而放宽门槛）")
    ap.add_argument("--n-instruments", type=int, default=800,
                    help="快筛抽样股票数：实测与深评档位的秩相关随样本量单调上升"
                         "（120→0.45 / 400→0.56 / 800→0.67），故默认取 800")
    ap.add_argument("--start", default=MINING_START_DATE)
    ap.add_argument("--end", default=MINING_END_DATE)
    ap.add_argument("--batch-size", type=int, default=10)
    ap.add_argument("--min-ic", type=float, default=0.005,
                    help="快筛 |IC| 硬地板（绝对下限，低于此值必淘汰）")
    ap.add_argument("--min-icir", type=float, default=0.14,
                    help="快筛 |ICIR| 硬地板（绝对下限）。[A2] 0.10→0.13：程序按账本算出的"
                         "Bonferroni 等效门槛约 0.131（N_eff≈50、t_crit=3.29 折算），"
                         "原 0.10 低于等效值，每次运行都会打印'低于等效值'提示，等于虚设地板。"
                         "注意：配了家族门的族（quality/value/momentum_price/sentiment）"
                         "用的是更严的家族门槛，本参数只兜无家族门的族（risk/other）")
    ap.add_argument("--keep-pct", type=float, default=0.05,
                    help="分位配额：|IC| 与 |ICIR| 需同时进入本批前 keep_pct 才算通过（0 关闭分位门槛）")
    ap.add_argument("--multiplicity-gate", choices=["none", "bonferroni", "bhy"], default="none",
                    help="显式多重检验准入门（在 DSR/PBO 前执行）：none=仅报告阈值（默认，向后兼容）/"
                         "bonferroni=按 correction_level t_crit 硬拦截/bhy=按 BH-BY FDR 硬拦截")
    ap.add_argument("--multiplicity-alpha", type=float, default=0.05,
                    help="--multiplicity-gate 非 none 时使用的显著性水平（默认 0.05）")
    ap.add_argument("--min-coverage", type=float, default=0.85)
    ap.add_argument("--max-size-r2", type=float, default=0.45,
                    help="L0 结构门：因子与 log(市值) 横截面 R² 的中位数上限。"
                         "超过说明因子主要是市值的伪装（实测 17 条真值里，被判 reject 的"
                         "市值表达式 R²=0.51，其余最高 0.33），0 表示关闭")
    ap.add_argument("--max-price-r2", type=float, default=0.30,
                    help="L0 价格暴露门：因子与 log(收盘价) 横截面 R² 中位数上限，0 关闭。"
                         "市值门抓不到的'低价股伪装'由这道门负责：实测 M_1F34B8C3"
                         "（毛利率/股价）与价格相关 -0.515、剔价后 ICIR 从 8.41 塌到 0.74，"
                         "而剔市值后 IC 反升至 0.0229——只查市值等于给它发通行证。"
                         "标定（149 条真值实测）：price_r2 呈强双峰——p50=0.006、p75=0.023、"
                         "p90=0.341、p95=0.515，中间 0.10~0.30 区间几乎为空。"
                         "即因子要么与价格完全无关、要么就是价格换皮。"
                         "把阈值放在 0.20/0.30/0.40 拦截率都是 10.7%%/10.7%%/10.1%%（几乎等价），"
                         "0.30 位于空隙中段，故维持不动（勿再'优化'此值）")
    ap.add_argument("--min-resid-keep", type=float, default=0.5,
                    help="剔除价格后 Pearson IC 的最低保留比例，0 关闭。低于该值说明信号"
                         "主要来自价格水平而非表达式想表达的经济含义（标定：伪装组 0.437/0.484，"
                         "干净组 0.94~6.06）；残差符号反转（keep<0）一律拒")
    # ── [P1-3a] L2 可交易性兜底（默认只拦极端值，不做筛选门）──
    # 专家建议的 turnover<=0.60 / ls_net_oos>0 经 17 条真值实测不可用，详见判定链注释。
    ap.add_argument("--l2-turnover-max", type=float, default=0.0,
                    help="[A4] L2 换手门，默认关闭（0）。原默认 0.95 实测三批 p90 仅 0.27~0.61，"
                         "从未触发，是'安慰门'；且 turnover 与深评 deep_icir 秩相关 +0.650，"
                         "方向与'高换手更差'相反——动量类因子天然高换手却更强。"
                         "换手成本应在组合层用成本模型约束，快筛层面无区分度。"
                         "需要时显式传入数值开启")
    ap.add_argument("--l2-net-oos-min", type=float, default=-0.5,
                    help="L2 极端负收益兜底：OOS 年化净收益 ≤ 该值判不可交易（0 关闭，"
                         "负数才生效）。实测 17 条真值全为正（抽样面板净收益约放大 10 倍），"
                         "故不设 >0 门槛")
    # ── [P1-3b] 多子样本面板轮换 + 分时段一致性 ──
    ap.add_argument("--verify-panels", default="13,29,43,71,97,131",
                    help="[D1] 辅助抽样面板 seed 列表（逗号分隔），空字符串关闭。"
                         "2→6 个：原 13/29 两个面板样本重叠度高，多样性不足；"
                         "面板缓存按 seed 复用，首跑多建 4 个约多 4 分钟，之后零成本。"
                         "只对快筛候选复算，不对全量做，避免求值成本翻倍")
    ap.add_argument("--verify-ic-keep", type=float, default=0.5,
                    help="辅助面板 |IC| 相对主面板的最低保留比例")
    ap.add_argument("--verify-cache-scope", choices=["window", "strict"], default="window",
                    help="[P0-1] 辅助面板的缓存签名作用域：window=只认窗口内交易日与"
                         "标签管线源码摘要，qlib 数据追加刷新后仍命中缓存（默认）；"
                         "strict=数据源任一文 mtime 变化即失效（与主面板一致）。"
                         "复核面板不进入实验身份，故允许窗口级口径")
    ap.add_argument("--verify-split", default="2016-12-31",
                    help="分时段一致性切分日：前段 ≤ 该日 < 后段")
    ap.add_argument("--neut-ic-families", default="quality,value",
                    help="这些家族的 |IC| 判定与族内分位排序改用"
                         "行业+市值双正交后的 indmv_ic（裸 IC 会系统性虚高）；"
                         "空串表示所有家族都用裸 IC")
    ap.add_argument("--max-corr", type=float, default=0.75,
                    help="与库内已有因子周频 IC 序列相关上限，超过判为冗余（0 表示关闭）")
    ap.add_argument("--family-balance", type=float, default=1.0,
                    help="家族均衡强度：>0 时先生成 budget×3 候选再按家族等量挑选，"
                         "避免财务字段多导致 quality 吃掉 75%% 样本、小族族内分位失效；"
                         "0 表示关闭（纯随机，用于对照）")
    ap.add_argument("--workers", type=int, default=0,
                    help="并行进程数（0=自动：CPU 核数一半且不超过 8）")
    ap.add_argument("--global-dedup", action="store_true", default=False,
                    help="[P1-5] 账本全局去重：候选指纹在任意 panel_version 的历史试次里出现过"
                         "即跳过（默认关，保持现行按 panel_version 语义；"
                         "本批跳过条数写入快照 global_dedup）")
    ap.add_argument("--revive-deferred", type=int, default=0,
                    help="[P2-1] 从账本 verdict in ('deferred','risk_deferred') 的旧条目里"
                         "按家族均衡抽取 N 条，"
                         "按现行门链重评并回写原行（不占 --budget 名额；现行 grammar 不合法的跳过）。"
                         "旧口径 deferred 没有可复用的 gate_json，只能整条重过；0 关闭")
    ap.add_argument("--revive-family", default="",
                    help="配合 --revive-deferred 使用：只从这些家族抽取（逗号分隔，"
                         "如 momentum_price）；空串=各家族均衡轮转。"
                         "用于避开 risk 家族的设计性堆积（见 docs/deferred审计_20261225.md）")
    ap.add_argument("--no-bridge", action="store_true", help="只记账本，不写 YAML/名单")
    ap.add_argument("--force-rebuild", action="store_true", help="忽略面板缓存")
    args = ap.parse_args()
    if args.label_horizon is not None:
        if int(args.label_horizon) <= 0:
            raise SystemExit("--label-horizon 必须为正整数")
        global _HORIZON_OVERRIDE
        _HORIZON_OVERRIDE = int(args.label_horizon)
        print(f"[周期覆盖] 全家族统一标签周期 = {args.label_horizon}")

    t_start = time.time()
    ledger = Ledger()
    # [B2] 定向模式：生成前锁死该家族的叶子字段池，而不是事后强标家族。
    # 事后强标会把 Max(Rank($close,60),10) 写成 quality，家族语义与门槛全部错配。
    _dir_fields = None
    if args.family != "auto":
        _ff = bridge.family_fields(args.family)
        if _ff is not None:
            _avail = set(G.numeric_fields())
            _use = sorted(_ff & _avail)
            if not _use:
                print(f"  [定向] 家族 {args.family} 在注册表里没有可用字段"
                      f"（需要先物化对应字段，见 field_registry.yaml），已中止")
                return 1
            _dir_fields = _use
            print(f"  [定向] 家族 {args.family} 锁定字段池 {_dir_fields}"
                  f"（{len(_dir_fields)} 个）")
    # 定向 risk：要求表达式含 Std/Corr 之一，否则纯价格形态会被 infer_family
    # 判回 momentum_price 并在定向过滤里丢弃（实测 200 条丢 102 条，约一半预算）
    _req_ops = ("Std", "Corr") if args.family == "risk" else None
    gen = Generator(fields=_dir_fields, require_ops=_req_ops,
                    enable_cross_section=bool(args.enable_cross_section))
    # 假设空间身份：本批试次一律按实际采样空间记账，避免"新增算子后仍挂旧空间"
    space_version = G.search_space_version(
        windows=gen.windows, max_depth=gen.max_depth, max_nodes=gen.max_nodes,
        enable_cross_section=gen.enable_cross_section,
        fields=list(gen.fields or []), require_ops=tuple(gen.require_ops or ()),
    )
    if args.enable_cross_section:
        print(f"  [截面] 已开启截面算子采样；本批搜索空间 = {space_version}"
              f"（多重检验基数仍按累计口径，准入门槛不因换空间而降低）")
    lite = LiteEval(n_instruments=args.n_instruments, start=args.start, end=args.end,
                    seed=args.panel_seed)
    sample_cfg = (f"n={args.n_instruments},start={args.start},end={args.end},"
                  f"panel_seed={args.panel_seed},sample_version={lite._sample_sig()}")
    panel_version = hashlib.sha1(sample_cfg.encode("utf-8")).hexdigest()[:12]
    _manifest = collect_runtime_manifest(data_cutoff=args.end)
    _identity_context = _build_identity_context(
        args, lite, panel_version, _manifest
    )

    print("=" * 70)
    print(f"因子自动挖掘   预算={args.budget}  引擎={args.engine}  家族={args.family}")
    print("=" * 70)

    # ── 1. 生成候选（账本与 warehouse 已有表达式均在求值前跳过）──
    ledger_fps = ledger.fingerprints_by_context(
        panel_version=panel_version,
        grammar_version=G.GRAMMAR_VERSION,
        cost_model_version=COST_MODEL_VERSION,
    )
    warehouse_fps, warehouse_stats = _load_warehouse_expression_fps()
    existing = ledger_fps | warehouse_fps
    # [P1-5] 全局去重（默认关）：把"其它 panel_version 口径下已试过"的指纹也纳入跳过集合。
    # 单独记一份差集，用于在生成后统计被丢弃条数（生成器内部跳过是静默的）。
    global_extra: set = set()
    if getattr(args, "global_dedup", False):
        global_extra = set(ledger.fingerprints()) - existing
    print(f"  账本已有试次: {len(ledger_fps):,}")
    if getattr(args, "global_dedup", False):
        print(f"  全局去重: 额外跳过跨口径历史指纹 {len(global_extra):,} 条")
    print(f"  warehouse 表达式指纹: {len(warehouse_fps):,}"
          f"（有效表达式 {warehouse_stats['valid_expressions']}，"
          f"不合规/损坏跳过 {warehouse_stats['unusable']}）")
    if args.engine == "template":
        universe = gen.enumerate_universe(max_exprs=args.budget + len(existing))
        nodes = [n for n in universe if G.fingerprint(n) not in existing][:args.budget]
    else:
        # 家族均衡：随机树按字段数量隐式加权，财务字段多会吞掉大半样本，
        # 故先生成 3 倍候选再按家族等量挑选（生成本身是毫秒级，不构成瓶颈）
        gen_budget = args.budget * 3 if args.family_balance > 0 else args.budget
        raw_nodes = gen.sample(gen_budget, seed=args.seed, existing=existing)
        if args.family_balance > 0 and len(raw_nodes) > args.budget:
            nodes = _balanced_pick(raw_nodes, args.budget)
            print(f"  家族均衡: 从 {len(raw_nodes)} 条候选中按家族等量挑出 {len(nodes)} 条")
        else:
            nodes = raw_nodes[:args.budget]
    # [P1-5] 生成后按全局差集再过滤一遍，并记录实际丢弃条数（供快照审计）
    global_dedup_skipped = 0
    if global_extra:
        kept = [n for n in nodes if G.fingerprint(n) not in global_extra]
        global_dedup_skipped = len(nodes) - len(kept)
        nodes = kept
        if global_dedup_skipped:
            print(f"  全局去重: 本批丢弃 {global_dedup_skipped} 条跨口径已试候选")
    # [P2-1] 复活 deferred：旧口径被压下的条目没有可复用的 gate_json，
    # 只能解析后混入本批一起重过现行门链；不占 --budget 名额。
    # risk_deferred 与 deferred 同池取用：risk 走独立门与独立配额，名册分开是为了统计口径，
    # 不是禁止复活；--revive-family 可把抽取收窄到指定家族（默认仍按家族均衡轮转）。
    revive_fps: set = set()
    revive_probe: Dict[str, int] = {}
    _cur_fps = {G.fingerprint(n) for n in nodes}
    _fam_filter = {s.strip() for s in str(args.revive_family).split(",") if s.strip()}
    if args.revive_family and args.revive_deferred <= 0:
        print("  [复活] --revive-family 需配合 --revive-deferred N 使用，已忽略家族过滤")
        _fam_filter = set()
    if args.revive_deferred > 0:
        _drows = [dict(r) for r in ledger.conn.execute(
            "SELECT fingerprint, expr_qlib, family FROM trials"
            " WHERE verdict IN ('deferred', 'risk_deferred')")]
        _rng = np.random.default_rng(args.seed + 7919)
        _by_fam: Dict[str, List[dict]] = {}
        for _r in _drows:
            _by_fam.setdefault(_r["family"] or "other", []).append(_r)
        _fams = sorted(_by_fam)
        if _fam_filter:
            _fams = [f for f in _fams if f in _fam_filter]
            if not _fams:
                print(f"  [复活] 指定家族 {sorted(_fam_filter)} 在 deferred 池中没有条目，"
                      f"本批不复活")
        for _f in _fams:
            _rng.shuffle(_by_fam[_f])
        _picked: List[dict] = []
        _idx = {f: 0 for f in _fams}
        while len(_picked) < args.revive_deferred and _fams:
            _progress = False
            for _f in _fams:
                if len(_picked) >= args.revive_deferred:
                    break
                i = _idx[_f]
                if i < len(_by_fam[_f]):
                    _picked.append(_by_fam[_f][i])
                    _idx[_f] = i + 1
                    _progress = True
            if not _progress:
                break
        _rev_nodes, _rev_bad = [], 0
        for _r in _picked:
            try:
                _n = G.parse(str(_r["expr_qlib"]))
            except Exception:                        # noqa: BLE001
                _rev_bad += 1
                continue
            if G.validate(_n):                       # 现行 grammar 已不合法的旧条目不再复活
                _rev_bad += 1
                continue
            _fp = G.fingerprint(_n)
            if _fp in _cur_fps or _fp in revive_fps or _fp in warehouse_fps:
                continue
            revive_fps.add(_fp)
            _rev_nodes.append(_n)
        nodes = list(nodes) + _rev_nodes
        _scope = f"家族过滤 {sorted(_fam_filter)}" if _fam_filter else "按家族均衡"
        print(f"  [复活] 抽取 deferred/risk_deferred {len(_picked)} 条（{_scope}，seed={args.seed}）"
              f"→ 合规可复评 {len(_rev_nodes)} 条，旧语法不合法/解析失败跳过 {_rev_bad} 条")
    node_map: Dict[str, G.Node] = {G.fingerprint(n): n for n in nodes}
    # [B2] 字段池锁定后仍可能被算子组合判到别的家族（如 size 字段 + Corr → risk），
    # 这里按 infer_family 真实形态过滤，而不是把不匹配的表达式强标成目标家族。
    # 复活条目走账本原名家族，不受定向过滤影响。
    if args.family != "auto" and node_map:
        _mis = [fp for fp, n in node_map.items()
                if fp not in revive_fps and bridge.infer_family(n) != args.family]
        if _mis:
            for fp in _mis:
                node_map.pop(fp, None)
            print(f"  [定向] {len(_mis)} 条形态不属于 {args.family}，已丢弃（不强标家族）")
        nodes = list(node_map.values())
    print(f"  本批候选: {len(nodes):,}（去重后）")
    if nodes:
        op_cnt, node_cnt = _expr_stats([G.to_qlib(n) for n in nodes])
        top_ops = " / ".join(f"{k}:{v}" for k, v in
                             sorted(op_cnt.items(), key=lambda x: -x[1])[:10])
        print(f"  算子覆盖: {top_ops}")
        print(f"  节点数分布: " + " / ".join(f"{k}节点:{v}"
                                            for k, v in sorted(node_cnt.items())))
    if not nodes:
        print("  [结束] 没有新候选，语法空间可能已见底，建议扩字段")
        ledger.close()
        return

    t_prep = time.time()
    lite.prepare(force=args.force_rebuild)
    print(f"  面板: {len(lite.instruments)} 只 × {len(lite._dates)} 日 × {len(lite.panel)} 字段"
          f"（准备 {time.time() - t_prep:.1f}s）")

    # ── 2. 快筛求值（多进程并行；指标走 lite_eval 的向量化逐日 IC）──
    fps = list(node_map.keys())
    t_gen = time.time() - t_start
    # 家族决定标签周期：慢变量（quality/value）走 20 日，其余走 5 日。
    # 分组求值保证同一分片内周期一致，避免 worker 反复重建标签宽表。
    fam_of_fp: Dict[str, str] = {}
    h_of_fp: Dict[str, int] = {}
    for fp in fps:
        # [B2] 一律按表达式形态推断家族。定向模式已在生成阶段锁死字段池，
        # 这里若再按 args.family 强标，等于绕过校验（曾把纯价格因子写成 quality）。
        fam = bridge.infer_family(node_map[fp])
        fam_of_fp[fp] = fam
        h_of_fp[fp] = _horizon_for_family(fam)
    expected_dir_of_fp = _candidate_directions(args, fam_of_fp)
    _dir_stat = {
        direction: sum(1 for value in expected_dir_of_fp.values() if value == direction)
        for direction in ("positive", "negative")
    }
    print(
        "  方向假设: "
        + " / ".join(f"{key} {value} 条" for key, value in _dir_stat.items())
    )
    by_h: Dict[int, List[Tuple[str, str]]] = {}
    for fp in fps:
        by_h.setdefault(h_of_fp[fp], []).append((fp, G.to_qlib(node_map[fp])))
    h_stat = {h: len(v) for h, v in by_h.items()}
    print(f"  标签周期分组: " + " / ".join(f"{h}日 {n} 条" for h, n in sorted(h_stat.items())))
    # 主进程先展开并落盘标签 memmap，worker 以只读内存映射共享，避免各自重复
    # unstack（甚至并发构建缺失的多周期标签）造成内存峰值与算力浪费。
    for _h in sorted({5, *by_h.keys()}):
        lite.use_horizon(_h)

    n_workers = args.workers if args.workers > 0 else min(8, max(1, (os.cpu_count() or 4) // 2))
    if args.workers <= 0:
        mem_cap = _memory_worker_cap(lite)
        if n_workers > mem_cap:
            print(f"  [内存保护] 自动并行 {n_workers} → {mem_cap}（可用内存估算）")
            n_workers = mem_cap
    n_workers = max(1, min(n_workers, len(fps)))
    print(f"  并行进程: {n_workers}")
    # 分片：每组按 2×进程数切片，组内按 batch_size 再切
    # 需要行业+市值正交 IC 的家族（与后面判定口径的 _neut_fams 同一份配置）
    _neut_fams = {s.strip() for s in str(args.neut_ic_families).split(",") if s.strip()}
    payloads = []
    widx_by_h: Dict[int, Optional[pd.Index]] = {h: None for h in by_h}
    for h, items_h in sorted(by_h.items()):
        n_chunk = min(len(items_h), n_workers * 2)
        size = max(1, -(-len(items_h) // max(n_chunk, 1)))
        for i in range(0, len(items_h), size):
            payloads.append((items_h[i:i + size], args.batch_size, h, tuple(sorted(_neut_fams))))

    rows: List[dict] = []
    t_eval = 0.0
    t0 = time.time()
    if n_workers == 1:
        global _WORKER
        _WORKER = lite
        done = 0
        for payload in payloads:
            recs, wi = _eval_payload(payload)
            h = payload[2]
            if widx_by_h[h] is None:
                widx_by_h[h] = wi
            for r in recs:
                r["h"] = h
                r["fam"] = fam_of_fp.get(r.get("fp"), "n/a")
            rows.extend(recs)
            done += len(payload[0])
            print(f"  [{done:>5}/{len(fps)}] 求值完成，累计 {time.time() - t0:.0f}s")
    else:
        with ProcessPoolExecutor(
            max_workers=n_workers,
            initializer=_worker_init,
            initargs=(args.n_instruments, args.start, args.end, args.panel_seed),
        ) as ex:
            done = 0
            for payload, (recs, wi) in zip(payloads, ex.map(_eval_payload, payloads)):
                h = payload[2]
                if widx_by_h[h] is None:
                    widx_by_h[h] = wi
                for r in recs:
                    r["h"] = h
                    r["fam"] = fam_of_fp.get(r.get("fp"), "n/a")
                rows.extend(recs)
                done += len(recs)
                print(f"  [{done:>5}/{len(fps)}] 求值完成，累计 {time.time() - t0:.0f}s")
    t_eval = time.time() - t0
    n_ok = sum(1 for r in rows if not r["error"])
    if n_ok:
        t_eval_per = t_eval / n_ok
        print(f"  求值耗时 {t_eval:.1f}s（{n_ok} 条，{t_eval_per * 1000:.0f} ms/条，"
              f"{3600 / t_eval_per:.0f} 条/小时/批次口径）")

    # ── 3. 判定：覆盖率/唯一值 → 硬地板 + 分位配额 → 冗余 ──
    # [2026-12-16] 把"覆盖率不足"与"取值过少(nunique)"拆成两个计数。原先合并计入
    # coverage，导致日志把"序列近乎恒定"误报成"数据缺失"，掩盖真实损耗来源。
    rejected = {"coverage": 0, "constant": 0, "ic": 0, "icir": 0, "quantile": 0,
                "redundant": 0, "error": 0, "size": 0, "price": 0, "l2": 0,
                "panel": 0, "neut": 0, "gate": 0, "overfit": 0}
    passing: List[Tuple[str, float, float]] = []

    ref_weekly_by_h: Dict[int, Optional[pd.DataFrame]] = {}
    if args.max_corr > 0:
        t_ref = time.time()
        ref_names = load_ref_names()
        for h in sorted(by_h.keys()):
            lite.use_horizon(h)
            ref_weekly_by_h[h] = lite.reference_weekly_ic(ref_names)
        n_ref = len(ref_weekly_by_h[sorted(by_h.keys())[0]].columns) \
            if ref_weekly_by_h.get(sorted(by_h.keys())[0]) is not None else 0
        print(f"  冗余对照因子: {n_ref} 个（阈值 |corr| >= {args.max_corr}，"
              f"按周期各备一套，准备 {time.time() - t_ref:.1f}s）")

    # ── 家族判定口径：quality/value 用行业+市值双正交后的 IC ──
    # [为什么] 实测 34 条已入库因子：quality 族做"行业内去均值 + 剔除 log(流通市值)"
    #     后 IC 保留率中位数仅 0.448（9 条里 7 条低于 0.5，netprofit_margin
    #     0.0164→0.0058），而 momentum_price 族中位数 0.973（正交后反而更强）。
    #     财务因子天然带行业属性（银行 ROA 低、白酒毛利高），抽样面板行业分布
    #     不均时就伪装成 alpha；而 quality 的家族门槛 ic_min=0.015 是按裸 IC 标定的，
    #     等于用"含行业押注的尺子"去量"要求纯 alpha 的门槛"，系统性放行。
    # [口径] IC 换成 indmv_ic（同为 Spearman，可直接比门槛）；
    #     ICIR 仍用裸 icir——它衡量信号稳定性而非 alpha 强度，换口径会让
    #     0.10 的硬地板失去意义（正交后 ICIR 因剥离行业轮动噪声普遍涨 5~10 倍）。
    # _neut_fams 已在求值分片前定义（同时用于 payload 传入与下面的判定口径）
    for r in rows:
        fam_r = r.get("fam", "n/a")
        if fam_r not in _neut_fams:
            r["ic_gate"], r["neut_used"] = r.get("ic"), "raw"
            continue
        v = r.get("indmv_ic")
        if v is None or not np.isfinite(v):
            # 正交值缺失（面板无 $sw_l1 或因子全 NaN）：不能退回裸 IC 了事，
            # 否则等于"数据缺了就免检"，正是本轮要堵的漏洞。
            r["ic_gate"], r["neut_used"] = None, "missing"
            continue
        r["ic_gate"], r["neut_used"] = float(v), "indmv"
    _n_neut = sum(1 for r in rows if r.get("neut_used") == "indmv")
    _n_miss = sum(1 for r in rows if r.get("neut_used") == "missing")
    if _neut_fams:
        print(f"  [判定口径] {sorted(_neut_fams)} 用行业+市值正交 IC 判定"
              f"（生效 {_n_neut} 条，正交值缺失 {_n_miss} 条将判拒）")

    # 结构合格池：过覆盖率/唯一值/市值门/价格门/残差门，且 IC/ICIR 有限。
    # 分位配额只在这个池里做族内比较，避免把已被结构性否决的候选取进来占额度。
    eligible = [
        r for r in rows
        if not r["error"] and r["coverage"] >= args.min_coverage and r["nunique"] >= 50
        and r.get("fam") != "risk"
        and r.get("trade_ok") is True and r.get("exposure_ok") is True
        and not (args.max_size_r2 > 0 and r.get("size_r2") is not None
                 and r["size_r2"] > args.max_size_r2)
        # [P0-4] 价格伪装不得占用分位配额，否则会把干净因子挤出放行名单
        and not (args.max_price_r2 > 0 and r.get("price_r2") is not None
                 and np.isfinite(r["price_r2"]) and r["price_r2"] > args.max_price_r2)
        and not (args.min_resid_keep > 0 and r.get("resid_keep") is not None
                 and np.isfinite(r["resid_keep"])
                 and (0 < r["resid_keep"] < args.min_resid_keep or r["resid_keep"] <= 0))
        # 判定口径：quality/value 这里放的是 indmv_ic，其余家族等于原始 ic
        and r.get("ic_gate") is not None and r["icir"] is not None
        and np.isfinite(r["ic_gate"]) and np.isfinite(r["icir"])
    ]

    # 家族内分位配额：|IC| 与 |ICIR| 的分位排名均值，只在同一家族内部比。
    # 不分组会失真：20 日标签的 |IC| 量级整体高于 5 日标签，混排等于把
    # quality/value 全送进深评、把量价家族全部剔掉，是通过率失控或全灭的根源。
    # [2026-12-17 P1-2] 参照池从"仅本批"改为"账本同族历史 + 本批合格候选"：
    #   批内每族常只有 3~15 条，达不到 _MIN_FAMILY_QUANTILE_N，分位配额形同虚设
    #   只能退化为绝对门；账本里已有同族数千~上万条历史试次，并入参照池后
    #   "族内前 keep_pct" 变成稳定分位门槛：候选的 |ic|、|icir| 分别相对累计池
    #   求 ECDF 分位，均值 >= 1 - keep_pct 才算过线（不再有"每批至少 1 条"名额保底）。
    #   历史不足 _MIN_FAMILY_QUANTILE_N 的家族仍走原逻辑：批内分位（本批>=20）
    #   或家族绝对门逐条判（_FAMILY_FLOOR）。
    comb: Dict[str, float] = {}
    kept_fps = set()
    fam_gate_log: Dict[str, Tuple[int, int, float]] = {}
    fam_gate_mode: Dict[str, str] = {}
    quantile_on = False
    if args.keep_pct > 0:
        by_fam: Dict[str, List[dict]] = {}
        for r in eligible:
            by_fam.setdefault(r.get("fam", "n/a"), []).append(r)
        _thr_pct = 1.0 - float(args.keep_pct)
        for fam, rs in by_fam.items():
            try:
                hist = ledger.family_pool(
                    neut_families=_neut_fams,
                    horizon=_horizon_for_family(fam),
                    panel_version=panel_version,
                ).get(fam)
            except Exception as exc:  # noqa: BLE001
                print(f"  [警告] 读取账本家族参照池失败，回退批内分位: {exc}")
                hist = None
            if hist is not None and len(hist[0]) >= _MIN_FAMILY_QUANTILE_N:
                cur_ic = np.abs([r["ic_gate"] for r in rs]).astype("float64")
                cur_icir = np.abs([r["icir"] for r in rs]).astype("float64")
                ref_ic = np.sort(np.concatenate([hist[0], cur_ic]))
                ref_icir = np.sort(np.concatenate([hist[1], cur_icir]))
                pct_ic = np.searchsorted(ref_ic, cur_ic, side="right") / float(len(ref_ic))
                pct_icir = np.searchsorted(ref_icir, cur_icir, side="right") / float(len(ref_icir))
                score = (pct_ic + pct_icir) / 2.0
                n_ok = 0
                for r, s in zip(rs, score):
                    comb[r["fp"]] = float(s)
                    if float(s) >= _thr_pct - 1e-12:
                        kept_fps.add(r["fp"])
                        n_ok += 1
                fam_gate_log[fam] = (len(rs), n_ok, float(_thr_pct))
                # 账本池规模另存日志（仅展示用，不进台账字段）
                fam_gate_mode[fam] = f"账本池{len(hist[0])}"
                quantile_on = True
                continue
            n = len(rs)
            if n < _MIN_FAMILY_QUANTILE_N:
                # [A1] 1~2 条：族内排序无意义，但门槛不能跟着消失。
                # 改用家族绝对门槛而不是全局地板——小族若走全局 0.005/0.10，
                # 等于 quality 这类"常年只有 1~2 条候选"的家族永久免检。
                # 未配家族门槛（risk 的 ic_min=None）时回落全局地板，保持原行为。
                f_ic, f_icir = _FAMILY_FLOOR.get(fam, (0.0, 0.0))
                f_ic = max(float(f_ic), float(args.min_ic))
                f_icir = max(float(f_icir), float(args.min_icir))
                n_ok = 0
                for r in rs:
                    # 综合分给中性值 0.5，而不是 1.0——否则小族会恒排在大族 top 之前，
                    # 把配额从"族内最强"挤成"样本最少的族"。
                    comb[r["fp"]] = 0.5
                    if abs(r["ic_gate"]) >= f_ic and abs(r["icir"]) >= f_icir:
                        kept_fps.add(r["fp"])
                        n_ok += 1
                fam_gate_log[fam] = (n, n_ok, float("nan"))
                fam_gate_mode[fam] = "绝对门"
                quantile_on = True
                continue
            ic_pct = pd.Series(np.abs([r["ic_gate"] for r in rs])).rank(pct=True).to_numpy()
            icir_pct = pd.Series(np.abs([r["icir"] for r in rs])).rank(pct=True).to_numpy()
            score = (ic_pct + icir_pct) / 2.0
            k = max(1, int(np.ceil(n * args.keep_pct)))
            order = np.argsort(-score, kind="stable")[:k]
            thr = float(score[order[-1]])
            for r, s in zip(rs, score):
                comb[r["fp"]] = float(s)
            for i in order:
                kept_fps.add(rs[i]["fp"])
            fam_gate_log[fam] = (n, k, thr)
            fam_gate_mode[fam] = "批内分位"
            quantile_on = True
        if fam_gate_log:
            desc = " / ".join(
                f"{fam} {n}→{k}({fam_gate_mode.get(fam, '')})"
                for fam, (n, k, thr) in sorted(fam_gate_log.items()))
            print(f"  家族内分位: {desc}（族内取前 {args.keep_pct:.1%}；账本池模式=账本同族累计+本批，"
                  f"共 {len(kept_fps)}/{len(eligible)} 条过线；"
                  f"无账本池且<{_MIN_FAMILY_QUANTILE_N} 条者按家族绝对门逐条判）")
    if not quantile_on:
        print(f"  分位门槛: 未启用（合格样本 {len(eligible)} 条），仅用全局地板 "
              f"{args.min_ic:.3f}/{args.min_icir:.2f}")

    expr_of = {fp: expr for items_h in by_h.values() for fp, expr in items_h}
    for r in rows:
        fp = r["fp"]
        expr = expr_of[fp]
        if r["error"]:
            rejected["error"] += 1
            _h_err = int(r.get("h") or 5)
            _identity_err = build_experiment_identity(
                fp, horizon=_h_err, label_version=f"LABEL_{_h_err}D",
                **_identity_context,
            )
            ledger.record(TrialRecord(fingerprint=fp, expr_qlib=expr, engine=args.engine,
                                      family=fam_of_fp.get(fp, args.family), seed=args.seed,
                                      sample_cfg=sample_cfg, verdict="error",
                                      horizon=_h_err,
                                      label_version=f"LABEL_{_h_err}D",
                                      panel_version=panel_version,
                                      search_space_version=space_version,
                                      cost_seconds=0.0,
                                      extra={
                                          "expected_direction": expected_dir_of_fp[fp],
                                          "direction_source": "pre_evaluation_hypothesis",
                                      },
                                      experiment_id=_identity_err.experiment_id,
                                      experiment_identity=_identity_err.to_dict()),
                          commit=False)
            continue

        cov, ic, icir = r["coverage"], r["ic"], r["icir"]
        ic_g = r.get("ic_gate")
        fam_i = fam_of_fp.get(fp, args.family)
        # risk 走独立门 + 独立配额（--risk-quota），未放行条目单独记 risk_deferred：
        # 否则 alpha 候选名册会被 risk 的设计性堆积淹没（实测占 deferred 73.9%）。
        verdict = "risk_deferred" if fam_i == "risk" else "deferred"
        if fam_i == "risk":
            if not _risk_fast_gate(r, args.min_coverage):
                if cov < args.min_coverage:
                    verdict, rejected["coverage"] = "fast_reject", rejected["coverage"] + 1
                else:
                    verdict, rejected["constant"] = "fast_reject", rejected["constant"] + 1
            else:
                comb[fp] = 0.5
        elif cov < args.min_coverage:
            verdict, rejected["coverage"] = "fast_reject", rejected["coverage"] + 1
        elif r["nunique"] < 50:
            # 横截面取值不足 → 因子在大多数交易日只有极少数档位（恒定/二值/三值），
            # 无法分层回测，也无法承载配额排序。与"覆盖率低"是两回事。
            verdict, rejected["constant"] = "fast_reject", rejected["constant"] + 1
        elif r.get("trade_ok") is not True:
            verdict, rejected["gate"] = "fast_reject", rejected["gate"] + 1
        elif r.get("exposure_ok") is not True:
            verdict, rejected["gate"] = "fast_reject", rejected["gate"] + 1
        elif G.is_size_only(node_map[fp]):
            # L0 结构门（语法层）：整条表达式只有市值字段 → 规模暴露的变装，非新信息
            verdict, rejected["size"] = "fast_reject", rejected["size"] + 1
        elif (args.max_size_r2 > 0 and r.get("size_r2") is not None
              and r["size_r2"] > args.max_size_r2):
            # L0 结构门：因子几乎是市值的单调变换，不是新信息
            verdict, rejected["size"] = "fast_reject", rejected["size"] + 1
        elif args.max_price_r2 > 0 and r.get("price_r2") is not None and np.isfinite(r["price_r2"]) \
                and r["price_r2"] > args.max_price_r2:
            # [P0-4] L0 价格暴露门：与 log(收盘价) 高度相关 → 低价股效应伪装。
            # 与市值门是两个独立的轴：A 股低价股里混着大量小盘与问题股，市值门抓不到。
            verdict, rejected["price"] = "fast_reject", rejected["price"] + 1
        elif args.min_resid_keep > 0 and r.get("resid_keep") is not None \
                and np.isfinite(r["resid_keep"]) and (
                    0 < r["resid_keep"] < args.min_resid_keep or r["resid_keep"] <= 0):
            # [P0-4] 残差保留门：剔除价格后 IC 保留不足一半，或符号反转
            # （符号反转说明原信号方向其实由价格决定，表达式自身没有独立方向）
            verdict, rejected["price"] = "fast_reject", rejected["price"] + 1
        elif args.l2_turnover_max > 0 and r.get("turnover") is not None \
                and r["turnover"] >= args.l2_turnover_max:
            # [P1-3a] L2 极端换手兜底：两端组每次调仓几乎全换血，实盘无法承载成本。
            # 只兜极端值而非筛选门——依据 l2_validation.csv(17 条真值)：
            # turnover 与深评 deep_icir 秩相关 +0.650(p=0.005)，换手高的深评反而更好，
            # 按常见阈值 0.60 执行会误杀已 admitted 的 d9d1045c(0.652)、
            # 却放行两条 reject（turnover 仅 0.046/0.056，均为市值伪装类）。
            verdict, rejected["l2"] = "fast_reject", rejected["l2"] + 1
        elif args.l2_net_oos_min < 0 and r.get("ls_net_oos") is not None \
                and r["ls_net_oos"] <= args.l2_net_oos_min:
            # [P1-3a] L2 极端负收益兜底：扣双边成本后年化净亏已确定。
            # 同样不设 >0 门槛——实测 17 条真值 ls_net_oos 全部为正
            # （抽样面板净收益被系统性放大，摘要口径约 10 倍），>0 门区分度为零。
            verdict, rejected["l2"] = "fast_reject", rejected["l2"] + 1
        elif r.get("neut_used") == "missing":
            # 家族要求正交口径，但面板拿不到正交值（无 $sw_l1 或因子全 NaN）。
            # 不退回裸 IC：宁可这一批不出该族因子，也不放行虚高 IC。
            verdict, rejected["neut"] = "fast_reject", rejected["neut"] + 1
        elif ic_g is None or abs(ic_g) < args.min_ic:
            verdict, rejected["ic"] = "fast_reject", rejected["ic"] + 1
        elif icir is None or abs(icir) < args.min_icir:
            verdict, rejected["icir"] = "fast_reject", rejected["icir"] + 1
        elif quantile_on and fp not in kept_fps:
            # 家族内分位未过线：同族里有更好且同周期的候选
            verdict, rejected["quantile"] = "fast_reject", rejected["quantile"] + 1

        # 冗余判定：与库内已有因子的周频 IC 序列高度相关 → 没有新增信息。
        # 对照池按标签周期取：20 日候选只能与 20 日口径的对照因子比，
        # 5 日与 20 日的周频 IC 序列本身不同频，混比会制造虚假的低相关。
        max_corr, max_corr_name = float("nan"), ""
        ref_weekly = ref_weekly_by_h.get(r["h"])
        widx_h = widx_by_h.get(r["h"])
        if (verdict in ("deferred", "risk_deferred") and ref_weekly is not None
                and not ref_weekly.empty and widx_h is not None):
            # 周频索引按批切分：本批丢过没信号的周时，行数会少于首片（实测 501 vs 512），
            # 优先用候选自带的 weekly_dates 对齐，避免拿别的批次的索引硬拼导致长度不符。
            widx_use = widx_h
            if r.get("weekly") is not None and r.get("weekly_dates") \
                    and len(r["weekly_dates"]) == len(r["weekly"]):
                widx_use = pd.DatetimeIndex(pd.to_datetime(r["weekly_dates"]))
            max_corr, max_corr_name = lite.max_corr_with_refs(r["weekly"], widx_use, ref_weekly)
            if amp_ok(max_corr, args.max_corr):
                verdict, rejected["redundant"] = "redundant", rejected["redundant"] + 1

        # 把 L0/L2 代理指标落到 gate_json，便于后续校准阈值（不进排序分）
        extra = {}
        for k in ("size_r2", "ls_net_annual", "ls_net_oos", "turnover",
                  "price_r2", "px_corr", "resid_keep", "resid_ic", "resid_icir",
                  "indmv_ic", "indmv_icir"):
            v = r.get(k)
            if v is not None:
                extra[k] = round(float(v), 6)
        # 判定口径必须落账：quality/value 的 |IC| 门用的是 indmv_ic 而不是 ic，
        # 后续校准门槛时要能分清"这条是拿哪把尺子量过的"
        extra["ic_gate"] = round(float(ic_g), 6) if ic_g is not None and np.isfinite(ic_g) else None
        extra["neut_used"] = r.get("neut_used")
        extra["trade_ok"] = r.get("trade_ok")
        extra["exposure_ok"] = r.get("exposure_ok")
        # 方向假设必须在评估前固定并随试次落账，晋级/准入/归档只读该元数据。
        extra["expected_direction"] = expected_dir_of_fp[fp]
        extra["direction_source"] = "pre_evaluation_hypothesis"
        # 标签周期必须落账：深评/FactorStore 要按同样的周期复算，
        # 否则 20 日标签选出的因子会在 5 日标签上被误判。
        extra["horizon"] = int(r["h"])
        _identity = build_experiment_identity(
            fp, horizon=int(r["h"]), label_version=f"LABEL_{int(r['h'])}D",
            **_identity_context,
        )
        _rec = TrialRecord(
            fingerprint=fp, expr_qlib=expr, engine=args.engine, family=fam_i,
            seed=args.seed, sample_cfg=sample_cfg, horizon=int(r["h"]),
            label_version=f"LABEL_{int(r['h'])}D", panel_version=panel_version,
            search_space_version=space_version,
            coverage=cov,
            ic_mean=ic, ic_std=r["ic_std"],
            icir=icir, icir_nw=icir, win_rate=r["win_rate"],
            n_weeks=r["n_weeks"], ic_weekly=r["weekly"],
            ic_weekly_dates=r.get("weekly_dates") or None,
            weekly_ic_version=WEEKLY_IC_VERSION,
            max_corr_inlib=max_corr if np.isfinite(max_corr) else None,
            max_corr_name=max_corr_name,
            verdict=verdict,
            gen_params=f"engine={args.engine},seed={args.seed}",
            cost_seconds=r["seconds"],
            extra=extra,
            experiment_id=_identity.experiment_id,
            experiment_identity=_identity.to_dict(),
        )
        if fp in revive_fps:
            ledger.refresh(_rec, commit=False)   # [P2-1] 复活：覆盖旧行指标与状态
            revive_probe[verdict] = revive_probe.get(verdict, 0) + 1
        else:
            inserted = ledger.record(_rec, commit=False)
            if not inserted:
                prev = ledger.seen(fp)
                if (
                    prev is not None
                    and (
                        str(prev.get("panel_version") or "") != str(panel_version)
                        or str(prev.get("experiment_id") or "")
                        != _identity.experiment_id
                    )
                ):
                    # 数据/协议/语法/成本版本变化时刷新 trials 最新快照；
                    # 旧实验仍保留在 trial_evaluations 历史中。
                    ledger.refresh(_rec, commit=False)
        if verdict in ("deferred", "risk_deferred"):
            # 记录与判定口径一致的 IC（quality/value 为 indmv_ic），
            # 供 3.5 步多面板复核比较，避免"正交 vs 裸"错配。
            # risk_deferred 同样入池：它要参与 risk 独立配额的截断。
            passing.append((fp, ic_g or 0.0, icir or 0.0))

    # ── 3.5 多子样本面板轮换 + 分时段一致性（仅对快筛候选）──
    if revive_fps:
        print(f"  [复活] 重评完成 {sum(revive_probe.values())} 条，门链初判分布: "
              + " / ".join(f"{k}:{v}" for k, v in sorted(revive_probe.items()))
              + "（仍为 deferred 说明按现行门链未过线；后续面板复核/去重/配额仍会改写）")
    # 单一 panel_seed=7 的 800 股面板跑上万次试次，会积累"抽样过拟合"：
    # 因子可能只是在这 800 只股票上碰巧有效。这里用额外的分层抽样面板复算，
    # 并要求"方向一致 + 强度不崩塌 + 前后段同号"才放行。
    # 只做候选不做全量：主闸是家族内分位配额，每批候选仅个位数，成本可忽略。
    panel_log: dict = {}
    _vseeds = [int(s) for s in str(args.verify_panels).split(",") if s.strip()]
    _verify_passing = [p for p in passing if fam_of_fp.get(p[0]) != "risk"]
    if _vseeds and _verify_passing:
        print(f"  [面板轮换] 候选 {len(_verify_passing)} 条做辅助面板复核"
              f"（seed={_vseeds}，切分 {args.verify_split}，保留线 {args.verify_ic_keep:.0%}，"
              f"缓存作用域 {args.verify_cache_scope}）...")
        ic_main_map = {p[0]: p[1] for p in _verify_passing}
        # 与主面板判定口径对齐：需要正交的因子在辅助面板上也要先正交再算 IC
        _neut_fp = {r["fp"] for r in rows if r.get("neut_used") == "indmv"}
        for _s in _vseeds:
            try:
                ev_aux = LiteEval(n_instruments=args.n_instruments, start=args.start,
                                  end=args.end, seed=_s,
                                  cache_scope=args.verify_cache_scope)
                ev_aux.prepare()
            except Exception as exc:                # noqa: BLE001
                print(f"    [警告] 辅助面板 seed={_s} 准备失败，跳过该面板: {exc}")
                continue
            for _h in sorted({h_of_fp.get(p[0], 5) for p in _verify_passing}):
                grp = [(p[0], node_map[p[0]]) for p in _verify_passing
                       if h_of_fp.get(p[0], 5) == _h and p[0] in node_map]
                if not grp:
                    continue
                ev_aux.use_horizon(_h)
                res = _panel_consistency(ev_aux, grp, args.verify_split,
                                         args.verify_ic_keep, ic_main_map,
                                         neut_fps=_neut_fp)
                for fp, info in res.items():
                    panel_log.setdefault(fp, {})[f"seed{_s}"] = info
        _bad = set()
        for p in _verify_passing:
            fp = p[0]
            infos = panel_log.get(fp, {})
            missing = [s for s in _vseeds if f"seed{s}" not in infos]
            bad_reasons = [
                f"{k}:{v.get('why')}" for k, v in infos.items() if not v.get("ok")
            ]
            if missing:
                bad_reasons.append(f"缺失辅助面板:{missing}")
            if bad_reasons:
                _bad.add(fp)
                why = "; ".join(bad_reasons)
                ledger.mark_verdict(fp, "fast_reject", commit=False, panel_verify=why)
                rejected["panel"] += 1
                print(f"    [复核淘汰] {fp}  {why}")
        if _bad:
            passing = [p for p in passing if p[0] not in _bad]
        _ok_n = len(passing)
        print(f"    复核结果: {_ok_n} 通过 / {len(_bad)} 淘汰（辅助面板全过才放行）")

    # ── 4. 批内去重：同一批里的近似表达式只留 |ICIR| 最强的一条 ──
    # 库内冗余闸只管仓库已有因子，管不到"本批自己生成的 18 个变体"，
    # 若不在这里收口，配额会把同族近似一起送进 8 分钟/条的深评。
    wk_of = {r["fp"]: r["weekly"] for r in rows if not r["error"]}
    kept, dups = _dedup_passing(
        passing, wk_of, h_of_fp, fam_of_fp, args.dedup_corr
    )
    for fp, hit in dups:
        ledger.mark_verdict(fp, "redundant", commit=False, batch_dup_with=hit)
    if dups:
        print(f"  批内去重: 剔除 {len(dups)} 条近似表达式（|corr| >= {args.dedup_corr}）")
    passing = kept

    # ── 5. 配额截断：按族内分位综合分降序放行 ──
    # 不能按原始 |ICIR| 排：20 日标签的 |ICIR| 天然高于 5 日（分母是 20 日收益的波动），
    # 混排会让慢变量家族吃光配额。族内分位已经是同族同周期的相对强弱，可直接比较。
    ledger.flush()   # 批量写入统一提交（逐行 commit 的 fsync 是主要耗时）
    # ── 4.5 过拟合硬门（DSR/PBO）必须在配额截断前生效，被拦下的名额回补给后续候选 ──
    precheck_report = precheck_overfit_gates(ledger, panel_version)
    _mult = {"method": args.multiplicity_gate, "dropped": 0}
    if args.multiplicity_gate != "none":
        _icir_map = {r["fp"]: r.get("icir") for r in rows if not r["error"]}
        _nw_map = {r["fp"]: r.get("n_weeks") for r in rows if not r["error"]}
        passing, _mult = _apply_multiplicity_gate(
            passing, ledger, fam_of_fp, h_of_fp, _icir_map, _nw_map,
            panel_version=panel_version, gate=args.multiplicity_gate,
            alpha=float(args.multiplicity_alpha), search_space_version=space_version,
        )
        rejected["gate"] = rejected.get("gate", 0) + int(_mult.get("dropped", 0))
        print(f"  [多重检验硬门] {_mult['method']} 拦截 {_mult['dropped']} 条，剩余 {len(passing)} 条")
    passing, _overfit = _apply_overfit_gate(
        passing, ledger, fam_of_fp, h_of_fp, panel_version,
        args.min_dsr, args.max_pbo, rejected,
        weekly_of={r["fp"]: r["weekly"] for r in rows if not r["error"]},
    )
    t_judge = time.time() - t0 - t_eval
    print(f"  判定+记账耗时 {t_judge:.1f}s")
    admitted = sorted(passing, key=lambda x: (comb.get(x[0], 0.0), abs(x[2])),
                       reverse=True)
    # risk 走独立配额：它在深评准入阶段会被转投风控备选池（P0-2），不占 alpha 名额。
    # 此前混在一个 quota 里，risk 因子白吃 alpha 配额——实测 100 条批次里
    # 放行 3 条有 2 条是 risk，等于 2/3 的有效配额被浪费。
    # 拆池与取配额的算法统一放在 qlworks.mining.quota_policy，避免与 run_daily 双口径。
    admitted, _quota_pool, _quota_stats = quota_policy.split_quota(
        admitted, args.quota, args.risk_quota,
        family_of=lambda x: fam_of_fp.get(x[0], ""),
    )
    if _quota_stats["risk_pool"]:
        print(f"  配额拆分: alpha {_quota_stats['alpha_pool']} 条争 {args.quota} 个名额 / "
              f"risk {_quota_stats['risk_pool']} 条争 {args.risk_quota} 个名额（不互相挤占）")
    for rank, (fp, _ic, _icir) in enumerate(admitted, start=1):
        ledger.mark_verdict(fp, "to_warehouse", commit=False, quota_rank=rank)
    ledger.flush()   # 必须提交：否则 to_warehouse 状态随连接关闭回滚，账本丢掉本批放行记录
    print(f"\n  快筛通过 {len(passing)} 条，按配额放行 {len(admitted)} 条 "
          f"（其余保留 deferred/risk_deferred，不重复消耗下游算力）")
    if admitted:
        fam_cnt = {}
        for fp, _ic, _icir in admitted:
            k = fam_of_fp.get(fp) or (bridge.infer_family(node_map[fp])
                                      if args.family == "auto" else args.family)
            fam_cnt[k] = fam_cnt.get(k, 0) + 1
        print(f"  放行家族分布: {fam_cnt}")
        print(f"  放行标签周期: " + " / ".join(
            f"{h}日 {sum(1 for fp, _i, _r in admitted if h_of_fp.get(fp) == h)} 条"
            for h in sorted(by_h.keys())))

    # 20 日标签放行的因子补算 5 日口径：深评与实盘都锚 5 日，
    # 这一步直接量化"换回实际调仓周期后还剩多少信号"，塌掉的优先不入深评。
    dual_5d: Dict[str, Tuple[Optional[float], Optional[float]]] = {}
    slow_ok = [(fp, ic, icir) for fp, ic, icir in admitted
               if h_of_fp.get(fp) == SLOW_LABEL_HORIZON]
    if slow_ok:
        try:
            lite.use_horizon(FAST_LABEL_HORIZON)
            m5, _w5 = lite.evaluate_batch([(fp, node_map[fp]) for fp, _i, _r in slow_ok])
            for fp in [x[0] for x in slow_ok]:
                if fp in m5.index:
                    r5 = m5.loc[fp]
                    dual_5d[fp] = (float(r5["ic"]) if r5["ic"] == r5["ic"] else None,
                                   float(r5["icir"]) if r5["icir"] == r5["icir"] else None)
                else:
                    dual_5d[fp] = (None, None)
            print("  20日→5日口径核验（深评锚 5 日，保留率过低建议先不退深评）:")
            for fp, ic20, _ir20 in slow_ok:
                ic5, _ir5 = dual_5d.get(fp, (None, None))
                keep = (abs(ic5) / abs(ic20)) if (ic5 is not None and ic20) else None
                print(f"    {fp}  |IC|20d={abs(ic20):.4f} → 5d="
                      f"{'NA' if ic5 is None else f'{abs(ic5):.4f}'}"
                      f"  保留 {'NA' if keep is None else f'{keep:.0%}'}")
        except Exception as exc:                     # noqa: BLE001
            print(f"  [警告] 5 日口径核验失败: {exc}")
    print(f"  淘汰分布: 覆盖不足 {rejected['coverage']} / 取值过少 {rejected['constant']} "
          f"/ 门控异常 {rejected['gate']} "
          f"/ 市值伪装 {rejected['size']} "
          f"/ 价格伪装 {rejected['price']} "
          f"/ 正交值缺失 {rejected['neut']} "
          f"/ |IC|不足 {rejected['ic']} "
          f"/ |ICIR|不足 {rejected['icir']} / 分位不足 {rejected['quantile']} "
          f"/ L2不可交易 {rejected['l2']} "
          f"/ 面板复核 {rejected['panel']} "
          f"/ 过拟合 {rejected['overfit']} "
          f"/ 冗余 {rejected['redundant']} / 异常 {rejected['error']}")

    # ── 5. 落地桥 ──
    yaml_path = list_path = ""
    if admitted and not args.no_bridge:
        from qlworks.evaluation.factor_stats import _factor_direction_metadata

        entries_src = []
        for fp, ic, icir in admitted:
            m = ledger.seen(fp) or {}
            try:
                _exp_identity = json.loads(m.get("identity_json") or "{}")
            except Exception:
                _exp_identity = {}
            try:
                _gate = json.loads(m.get("gate_json") or "{}")
            except Exception:
                _gate = {}
            _expected_direction = _factor_direction_metadata({
                "expected_direction": _gate.get("expected_direction"),
                "direction_source": _gate.get("direction_source"),
            }) or expected_dir_of_fp.get(fp)
            if _expected_direction not in ("positive", "negative"):
                print(f"  [方向门] {fp} 缺少预评估方向，跳过写队列")
                continue
            entries_src.append({
                "fingerprint": fp, "node": node_map[fp], "ic": ic, "icir": icir,
                "win_rate": m.get("win_rate"), "coverage": m.get("coverage"),
                "horizon": h_of_fp.get(fp, FAST_LABEL_HORIZON),
                "ic_5d": dual_5d.get(fp, (None, None))[0],
                "expected_direction": _expected_direction,
                "panel_version": m.get("panel_version"),
                "label_version": m.get("label_version"),
                "experiment_id": m.get("experiment_id"),
                "experiment_identity": _exp_identity,
            })
        entries = bridge.build_entries(
            entries_src, family=None if args.family == "auto" else args.family,
            engine=args.engine)
        yaml_path = bridge.write_pending(entries, note=f"{time.strftime('%Y-%m-%d %H:%M')} 批次")
        by_family: Dict[str, List[str]] = {}
        for e in entries:
            fam_e = str(e["category"]).rsplit("-", 1)[-1]
            by_family.setdefault(fam_e, []).append(e["name"])
        list_path = bridge.write_factor_list(by_family, extra={
            "budget": args.budget, "engine": args.engine, "seed": args.seed,
            "sample_cfg": sample_cfg,
            "floor_ic": args.min_ic, "floor_icir": args.min_icir,
            "comb_gate": None,  # 已弃用：分位改为家族内，逐族门槛见 family_quantile
            "family_quantile": {fam: {"n": n, "kept": k,
                                      "mode": fam_gate_mode.get(fam, "")}
                                for fam, (n, k, _thr) in fam_gate_log.items()},
            "keep_pct": args.keep_pct, "max_corr": args.max_corr,
            "slow_label_families": list(SLOW_LABEL_FAMILIES),
            "slow_label_horizon": SLOW_LABEL_HORIZON,
            "experiment_context": dict(_identity_context),
        })
        print(f"  YAML:  {yaml_path}")
        print(f"  名单:  {list_path}")

    # ── 6. 汇总 ──
    # family 只在是真实五大家族时才用于校正基数；"auto" 会把样本清空导致 N_eff=1
    _FAMILIES = ("value", "quality", "momentum_price", "sentiment", "risk")
    corr = ledger.correction_level(
        family=args.family if args.family in _FAMILIES else None,
        horizon=_horizon_for_family(args.family) if args.family in _FAMILIES else None,
        panel_version=panel_version,
    )
    total = ledger.count()
    elapsed = time.time() - t_start
    print("\n" + "-" * 70)
    print(f"  账本累计试次: {total:,}（本批新增 {len(fps):,}）")
    print(f"  有效独立试次 N_eff: {corr['n_eff']:.1f}")
    print(f"  Bonferroni 临界 |t|: {corr['t_crit']:.2f}（alpha={corr['alpha']}）"
          f"  ← 下游 t 门槛不应低于此值")
    print(f"  边际发现率(近{min(total, 1000)}条): {ledger.marginal_hit_rate(1000):.4%}")
    # [P0] Bonferroni 临界换算成等效 ICIR 门槛：|t| = |ICIR| × √n_weeks
    _nw_rows = ledger.conn.execute(
        "SELECT n_weeks FROM trials WHERE n_weeks IS NOT NULL AND n_weeks > 0 "
        "AND panel_version IN (?, ?, '') ORDER BY trial_id DESC LIMIT 200",
        (panel_version, LEGACY_PANEL_VERSION),
    ).fetchall()
    _nw_med = int(np.median([r[0] for r in _nw_rows])) if _nw_rows else 0
    t_equiv = (corr["t_crit"] / np.sqrt(_nw_med)) if _nw_med else None
    if t_equiv:
        print(f"  等效 ICIR 门槛: |ICIR| >= {t_equiv:.3f}（n_weeks={_nw_med}，与 Bonferroni 同强度）")
        if args.min_icir < t_equiv:
            print(f"  [提示] 快筛 --min-icir={args.min_icir} 低于该等效值，"
                  f"实际主闸是分位配额（前 {args.keep_pct:.0%}）")
    print(f"  样本外访问次数: {ledger.oos_access_count()}")
    print(f"  总耗时: {elapsed:.1f}s（求值 {t_eval:.1f}s）")

    # [P1-3a] L2 分布落盘：极端兜底的阈值要能随样本积累复核，
    # 只留当批 p10/p50/p90，避免以后靠翻历史 CSV 反推适用性。
    _l2_dist = {}
    for _k in ("turnover", "ls_net_oos"):
        _v = [r[_k] for r in rows if not r["error"] and r.get(_k) is not None]
        if _v:
            _a = np.asarray(_v, dtype="float64")
            _l2_dist[_k] = {"p10": round(float(np.percentile(_a, 10)), 4),
                            "p50": round(float(np.percentile(_a, 50)), 4),
                            "p90": round(float(np.percentile(_a, 90)), 4),
                            "min": round(float(_a.min()), 4),
                            "max": round(float(_a.max()), 4),
                            "n": int(_a.size)}
    if _l2_dist:
        _t = _l2_dist.get("turnover", {})
        _n = _l2_dist.get("ls_net_oos", {})
        print(f"  L2 分布: turnover {_t.get('p10')}/{_t.get('p50')}/{_t.get('p90')}"
              f"（p10/p50/p90，兜底线 {args.l2_turnover_max}）| "
              f"ls_net_oos {_n.get('p10')}/{_n.get('p50')}/{_n.get('p90')}"
              f"（兜底线 {args.l2_net_oos_min}），L2 拦截 {rejected['l2']} 条")

    # [2026-12-16] 判定口径落盘：quality/value 的 |IC| 门吃的是行业+市值正交 IC，
    # 记录"换尺子换掉了多少条"——_n_neut 是生效条数，_n_boost 是裸 IC 虚高的条数
    # （正交后掉了 30% 以上），用于以后复核这套口径的实际拦截力。
    _neut_fams_list = sorted(_neut_fams)
    _neut_stat = {}
    if _neut_fams:
        _grp = [r for r in rows if r.get("neut_used") == "indmv"
                and r.get("ic") is not None and np.isfinite(r["ic"])
                and abs(r["ic"]) > 1e-9 and r.get("indmv_ic") is not None]
        _keeps = [abs(r["indmv_ic"]) / abs(r["ic"]) for r in _grp]
        _neut_stat = {
            "families": _neut_fams_list,
            "n_replaced": int(_n_neut),
            "n_missing": int(_n_miss),
            "n_inflated_30pct": int(sum(1 for k in _keeps if k < 0.7)),
            "keep_median": round(float(np.median(_keeps)), 4) if _keeps else None,
        }
        if _keeps:
            print(f"  [正交口径] {_neut_fams_list}: 生效 {_n_neut} 条，"
                  f"IC 保留率中位 {np.median(_keeps):.3f}，"
                  f"裸 IC 虚高≥30% 的 {_neut_stat['n_inflated_30pct']} 条"
                  f"（缺失 {_n_miss} 条）")

    _catalog_run_id = ""
    try:
        from qlworks.asset_catalog import FactorAssetCatalog

        with FactorAssetCatalog(root=ROOT) as _catalog:
            _catalog.ensure_bootstrapped(ROOT)
            _catalog_run_id = _catalog.record_run(
                "mine_factors",
                manifest=_manifest,
                inputs={
                    "budget": args.budget,
                    "seed": args.seed,
                    "family": args.family,
                    "engine": args.engine,
                    "window": {"start": args.start, "end": args.end},
                    "instruments": args.n_instruments,
                    "panel_seed": args.panel_seed,
                    "experiment_context": dict(_identity_context),
                },
                outputs={
                    "n_candidates": len(fps),
                    "n_passing": len(passing),
                    "n_admitted": len(admitted),
                },
                panel_version=panel_version,
                trial_fingerprints=fps,
            )
    except Exception as _catalog_exc:
        print(f"  [资产目录] 挖掘运行血缘登记跳过（{_catalog_exc}）")
    summary_path = ROOT / "factor_data" / "mining" / f"mine_summary_{time.strftime('%Y%m%d_%H%M%S')}.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    bridge.atomic_write_text(summary_path, json.dumps({
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "manifest": _manifest,
        "catalog_run_id": _catalog_run_id,
        "budget": args.budget, "engine": args.engine, "family": args.family,
        "seed": args.seed, "sample_cfg": sample_cfg, "panel_version": panel_version,
        "search_space_version": space_version,
        "experiment_context": dict(_identity_context),
        "pre_dedup": {
            "ledger_fingerprints": len(ledger_fps),
            "warehouse_expression_fingerprints": len(warehouse_fps),
            "warehouse_scan": warehouse_stats,
        },
        "global_dedup": {
            "enabled": bool(getattr(args, "global_dedup", False)),
            "extra_fingerprints": len(global_extra),
            "skipped_candidates": int(global_dedup_skipped),
        },
        "n_candidates": len(fps), "n_passing": len(passing), "n_admitted": len(admitted),
        "rejected": rejected, "correction": corr,
        "overfit_precheck": precheck_report, "multiplicity_gate": _mult,
        "revive_deferred": {"requested": int(args.revive_deferred),
                            "family_filter": sorted(_fam_filter),
                            "score_after_gate_loop": revive_probe},
        "t_crit_equiv_icir": round(t_equiv, 4) if t_equiv else None,
        "n_weeks_median": _nw_med,
        "gates": {"floor_ic": args.min_ic, "floor_icir": args.min_icir,
                  "keep_pct": args.keep_pct,
                  "neutral_ic": _neut_stat,
                  "quantile_mode": "per_family",
                  "family_quantile": {fam: {"n": n, "kept": k,
                                            "mode": fam_gate_mode.get(fam, ""),
                                            "score_gate": (round(thr, 4)
                                                           if np.isfinite(thr) else None)}
                                      for fam, (n, k, thr) in fam_gate_log.items()},
                  "slow_label_families": list(SLOW_LABEL_FAMILIES),
                  "slow_label_horizon": SLOW_LABEL_HORIZON,
                  "label_horizon_counts": {str(h): c for h, c in sorted(h_stat.items())},
                  "max_corr": args.max_corr, "min_coverage": args.min_coverage,
                  "max_size_r2": args.max_size_r2,
                  "max_price_r2": args.max_price_r2,
                  "min_resid_keep": args.min_resid_keep,
                  "l2_guard": {"turnover_max": args.l2_turnover_max,
                               "net_oos_min": args.l2_net_oos_min,
                               "note": "极端兜底非筛选门：实测 turnover 与深评秩相关 +0.650、"
                                       "ls_net_oos 全为正，绝对值门不可用"},
                  "l2_dist": _l2_dist,
                  "panel_verify": {"seeds": _vseeds, "ic_keep": args.verify_ic_keep,
                                   "split": args.verify_split,
                                   "n_checked": len(panel_log),
                                   "detail": {fp: v for fp, v in panel_log.items()}},
                  "n_instruments": args.n_instruments},
        "workers": n_workers, "eval_seconds": round(t_eval, 1),
        "overfit": _overfit,
        "correction_by_horizon": {
            str(h): ledger.correction_level(
                horizon=h, panel_version=panel_version
            )
            for h in sorted(by_h.keys())
        },
        "ms_per_factor": round(t_eval / n_ok * 1000, 1) if n_ok else None,
        "ledger_total": total,
        "marginal_hit_rate_1000": ledger.marginal_hit_rate(1000),
        "elapsed_seconds": round(elapsed, 1),
        "yaml": yaml_path, "factor_list": list_path,
        "admitted": [{"fp": fp, "ic": ic, "icir": icir,
                      "family": fam_of_fp.get(fp), "horizon": h_of_fp.get(fp),
                      "ic_5d": dual_5d.get(fp, (None, None))[0],
                      "icir_5d": dual_5d.get(fp, (None, None))[1],
                      "expr": G.to_qlib(node_map[fp])}
                     for fp, ic, icir in admitted],
    }, ensure_ascii=False, indent=2))
    print(f"  批次汇总: {summary_path}")
    ledger.close()


if __name__ == "__main__":
    main()

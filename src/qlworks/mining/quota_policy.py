"""挖掘链路的配额策略（纯函数，供 mine_factors 与 run_daily 共用）。

集中两件此前分散在两处、口径容易漂移的事：
1. 日批深评条数 `resolve_promote_limit`：显式 > 自适应（按积压深度）> 默认；
2. 快筛放行配额 `derive_alpha_quota` / `split_quota`：alpha 与 risk 分池，
   且两池合计不超过当日深评吞吐（P0-2 落地的口径）。

设计约束：
- 全部为纯函数，不读盘、不读账本；需要积压深度时由调用方注入 `depths_provider`，
  这样库层可单测，脚本层继续用自己读账本的实现。
- 不允许静默下调显式传入的配额：只给出提示文案，由调用方决定是否告警。
"""
from __future__ import annotations

from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

DEFAULT_PROMOTE_LIMIT = 6
DEFAULT_RISK_QUOTA = 2


def resolve_promote_limit(
    explicit: Optional[int],
    *,
    adaptive: bool = False,
    depths: Optional[Dict[str, int]] = None,
    depths_provider: Optional[Callable[[], Dict[str, int]]] = None,
    base: int = DEFAULT_PROMOTE_LIMIT,
    deferred_threshold: int = 200,
    computed_threshold: int = 50,
    min_limit: int = 12,
    max_limit: int = 20,
) -> Tuple[int, str]:
    """确定本批深评条数（显式 > 自适应 > 默认）。

    入参:
        explicit: 显式传入的 --promote-limit；None 表示未指定。
        adaptive: 是否按积压深度自适应放大。
        depths: 已算好的积压深度 {deferred, computed}；None 时尝试用 depths_provider 取。
        depths_provider: 读取积压深度的回调（脚本层传入自己的账本查询）。
        base: 默认批量。
        deferred_threshold / computed_threshold: 触发放大的积压阈值。
        min_limit / max_limit: 放大区间。
    出参:
        (本批深评条数, 判定说明)；说明用于日志与 run_report 留痕。
    边界:
        未启用 adaptive 且未给 depths 时不做任何账本查询；
        severity<1 不放大，1 对应 min_limit，≥2 对应 max_limit，中间线性插值。
    异常:
        无；depths_provider 抛错时按"未达阈值"处理（保守，不放大）。
    """
    if explicit is not None:
        return int(explicit), f"显式 --promote-limit={explicit}"
    if not adaptive:
        return int(base), f"默认批量 {base}（未启用 --adaptive-promote）"
    if depths is None and depths_provider is not None:
        try:
            depths = depths_provider() or {}
        except Exception:  # noqa: BLE001 读账本失败不放大，保持默认节奏
            depths = {}
    depths = depths or {}
    deferred = int(depths.get("deferred") or 0)
    computed = int(depths.get("computed") or 0)
    severity = max(
        deferred / deferred_threshold if deferred_threshold > 0 else 0.0,
        computed / computed_threshold if computed_threshold > 0 else 0.0,
    )
    if severity < 1.0:
        return int(base), (
            f"积压未达阈值（deferred={deferred}/{deferred_threshold}, "
            f"computed={computed}/{computed_threshold}）→ 默认 {base}"
        )
    ratio = min((severity - 1.0) / 1.0, 1.0)
    limit = int(round(min_limit + (max_limit - min_limit) * ratio))
    limit = max(int(min_limit), min(int(max_limit), limit))
    return limit, (
        f"积压触发放大（severity={severity:.2f}，deferred={deferred}, "
        f"computed={computed}）→ 批量 {limit}"
    )


def derive_alpha_quota(
    promote_limit: int,
    *,
    quota: Optional[int] = None,
    risk_quota: int = DEFAULT_RISK_QUOTA,
) -> Tuple[int, int, str]:
    """按深评吞吐派生 alpha 配额，保证两池合计不超过当日深评条数。

    入参:
        promote_limit: 本批深评条数（resolve_promote_limit 的结果）。
        quota: 显式 alpha 配额；None 时派生为 max(1, promote_limit - risk_quota)。
        risk_quota: risk 池独立配额（不占 alpha 名额）。
    出参:
        (alpha 配额, risk 配额, 来源标记 explicit|derived_from_promote_limit)。
    边界:
        promote_limit 小于 risk_quota 时 alpha 仍保底 1（宁可少量放行，不让 alpha 断流）。
    异常:
        无；负值一律按 0 处理。
    """
    risk = max(0, int(risk_quota))
    if quota is not None:
        return max(0, int(quota)), risk, "explicit"
    return max(1, int(promote_limit) - risk), risk, "derived_from_promote_limit"


def quota_pressure_notice(alpha_quota: int, risk_quota: int, promote_limit: int) -> Optional[str]:
    """两池合计超过深评吞吐时给一行提示文案；不超则返回 None（不静默下调配额）。"""
    total = int(alpha_quota) + int(risk_quota)
    if total <= int(promote_limit):
        return None
    return (
        f"alpha {int(alpha_quota)} + risk {int(risk_quota)} 超过深评吞吐 "
        f"{int(promote_limit)}，积压会增长（显式传入的配额优先，不做静默下调）"
    )


def split_quota(
    items: Iterable,
    alpha_quota: int,
    risk_quota: int,
    *,
    family_of: Callable[[object], str],
    family: str = "risk",
) -> Tuple[List, List, Dict[str, int]]:
    """把候选按家族拆成 alpha / risk 两池并各取配额。

    入参:
        items: 候选序列（元素由调用方定义，通常为 (fp, ic, icir) 元组）。
        alpha_quota / risk_quota: 两池名额。
        family_of: 取某条候选家族的回调。
        family: 走独立配额的特殊家族名（默认 risk）。
    出参:
        (放行列表, 两池明细, 统计 {alpha_pool, risk_pool, alpha_take, risk_take})。
    边界:
        两池互不挤占；池内按调用方给定的顺序取前 N（不做内部排序，避免双口径排序）。
    异常:
        无。
    """
    alpha_pool = [x for x in items if family_of(x) != family]
    risk_pool = [x for x in items if family_of(x) == family]
    a_take = alpha_pool[: max(0, int(alpha_quota))]
    r_take = risk_pool[: max(0, int(risk_quota))]
    stats = {
        "alpha_pool": len(alpha_pool), "risk_pool": len(risk_pool),
        "alpha_take": len(a_take), "risk_take": len(r_take),
    }
    return a_take + r_take, {"alpha": a_take, "risk": r_take}, stats

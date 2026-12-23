"""参数邻域稳定性评估。

邻域在运行前预注册，报告只描述锚点与邻域分布（中位数、最差值、符号一致率），
禁止从邻域结果中重新挑最优参数。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping, Optional

import numpy as np
import pandas as pd

from qlworks.evaluation import factor_stats as fs
from qlworks.mining import grammar as G
from qlworks.mining import operator_spec as OS


@dataclass(frozen=True)
class NeighborhoodPlan:
    """预注册的参数邻域。

    入参:
        neighborhood_id: 邻域协议标识。
        direction: 锚点预期方向（+1/-1）。
        nodes: 预注册邻域节点集合，必须包含 anchor。
        anchor: 主参数节点；最终报告与后续使用均固定为它。
        min_cross: 单日截面 IC 最小样本数。
    异常:
        节点为空、方向非法或 anchor 不在邻域内时构造抛出 ValueError。
    """

    neighborhood_id: str
    direction: int
    nodes: tuple[G.Node, ...]
    anchor: G.Node
    min_cross: int = 20

    def __post_init__(self) -> None:
        """校验预注册邻域完整性，防止事后换锚点。"""
        if not self.neighborhood_id:
            raise ValueError("neighborhood_id 不能为空")
        if int(self.direction) not in (-1, 1):
            raise ValueError("direction 必须为 +1 或 -1")
        if not self.nodes:
            raise ValueError("预注册邻域不能为空")
        anchor_fp = G.fingerprint(self.anchor)
        if anchor_fp not in {G.fingerprint(node) for node in self.nodes}:
            raise ValueError("anchor 必须属于预注册邻域")
        if self.min_cross < 3:
            raise ValueError("min_cross 至少为 3")


def _window_of(node: G.Node) -> Optional[int]:
    """提取节点自身的窗口参数；无窗口返回 None。"""
    spec = OS.get_operator_spec(node.op) if node.op else None
    if spec is None or spec.window_arg is None:
        return None
    arg = node.args[spec.window_arg]
    if arg.const is None or not float(arg.const).is_integer():
        return None
    return int(arg.const)


def _score_node(
    node: G.Node,
    panel: Mapping[str, pd.DataFrame],
    label: pd.Series,
    *,
    direction: int,
    min_cross: int,
) -> dict:
    """计算单节点的方向对齐 ICIR，异常时返回非有效记录。"""
    try:
        factor_s = G.to_series(G.evaluate(node, dict(panel)))
        label_s = label.reindex(factor_s.index) if label.index.equals(factor_s.index) else label
        ic = fs.daily_ic_series(factor_s, label_s, min_cross=min_cross)
        if ic.empty:
            raise ValueError("IC 序列为空")
        mean_ic = float(ic.mean())
        std_ic = float(ic.std(ddof=1)) if len(ic) > 1 else 0.0
        icir = mean_ic / std_ic if std_ic > 1e-12 else 0.0
        if not np.isfinite(icir):
            raise ValueError("ICIR 非有限")
        aligned = float(direction) * icir
        return {
            "fingerprint": G.fingerprint(node),
            "expression": G.to_qlib(node),
            "window": _window_of(node),
            "ic_mean": round(mean_ic, 8),
            "icir": round(icir, 8),
            "aligned_icir": round(aligned, 8),
            "valid": True,
            "sign_consistent": bool(aligned > 0.0),
        }
    except Exception as exc:  # noqa: BLE001 - 记录失败成员并由整体 valid 拦截
        return {
            "fingerprint": G.fingerprint(node),
            "expression": G.to_qlib(node),
            "window": _window_of(node),
            "ic_mean": None,
            "icir": None,
            "aligned_icir": None,
            "valid": False,
            "sign_consistent": False,
            "error": str(exc),
        }


def evaluate_neighborhood_stability(
    panel: Mapping[str, pd.DataFrame],
    label: pd.Series | pd.DataFrame,
    plan: NeighborhoodPlan,
) -> dict:
    """评估预注册邻域并返回锚点/邻域统计，不重新选择参数。

    入参:
        panel: 字段名到宽表的映射。
        label: 对齐的标签 Series；若为宽 DataFrame 则先转 MultiIndex Series。
        plan: 预注册邻域计划。
    出参:
        valid、anchor/selected/fingerprint、median、worst、sign_consistency_rate
        与逐成员明细；selected_fingerprint 永远等于 anchor。
    边界:
        任一预注册成员求值失败时整体 valid=False；符号一致率以全部计划成员为分母，
        缺测成员按不一致计入，避免只报成功邻居。
    异常:
        标签为空或不可对齐时由下游抛出；不在此静默重选。
    """
    if isinstance(label, pd.DataFrame):
        label_s = G.to_series(label).rename("label")
    elif isinstance(label, pd.Series):
        label_s = label
    else:
        raise TypeError("label 必须为 Series 或 DataFrame")
    if label_s is None or label_s.empty:
        raise ValueError("邻域稳定性标签为空")

    members = [
        _score_node(
            node,
            panel,
            label_s,
            direction=plan.direction,
            min_cross=plan.min_cross,
        )
        for node in plan.nodes
    ]
    valid_scores = [
        float(item["aligned_icir"])
        for item in members
        if item["valid"] and item["aligned_icir"] is not None
    ]
    anchor_fp = G.fingerprint(plan.anchor)
    anchor_item = next(
        (item for item in members if item["fingerprint"] == anchor_fp),
        None,
    )
    all_valid = len(valid_scores) == len(members)
    sign_rate = (
        sum(1 for item in members if item["sign_consistent"]) / len(members)
        if members else 0.0
    )
    median = float(np.median(valid_scores)) if valid_scores else float("nan")
    worst = float(np.min(valid_scores)) if valid_scores else float("nan")
    return {
        "schema_version": "neighborhood_stability_v1",
        "neighborhood_id": plan.neighborhood_id,
        "direction": int(plan.direction),
        "valid": bool(all_valid and np.isfinite(median) and np.isfinite(worst)),
        "anchor_fingerprint": anchor_fp,
        "selected_fingerprint": anchor_fp,
        "selected_expression": G.to_qlib(plan.anchor),
        "primary_score": anchor_item["aligned_icir"] if anchor_item else None,
        "median": None if not math.isfinite(median) else round(median, 8),
        "worst": None if not math.isfinite(worst) else round(worst, 8),
        "sign_consistency_rate": round(float(sign_rate), 8),
        "member_count": len(members),
        "valid_member_count": len(valid_scores),
        "members": members,
        "selection_rule": "anchor_only_no_reselection",
        "reselected": False,
    }

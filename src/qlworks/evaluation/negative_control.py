"""合成面板阴性对照与已知信号召回统计。

该模块用确定性的小面板驱动现有 grammar 生成、selector 快筛、多重检验、
成本门与配额逻辑，量化零信号下的假准入率；它不是生产准入流水线，也不写
账本、候选池或生产因子库。
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from qlworks.evaluation import factor_stats as fs
from qlworks.evaluation.selector import screening_pipeline
from qlworks.mining import grammar as G
from qlworks.mining.generator import Generator
from qlworks.pipeline_config import TransactionCostModel


@dataclass(frozen=True)
class NegativeControlSpec:
    """预注册的阴性对照协议。

    入参:
        n_candidates/n_dates/n_stocks/seeds: 研究规模与可重复种子。
        top_k: 每轮配额上限。
        alpha: BH 多重检验显著性门槛。
        min_coverage/min_nunique/min_samples/min_ic/min_icir: 快筛硬门。
        min_net_return/cost_bps: 成本后净收益门槛与成本情景。
    出参:
        不可变规格；version() 返回协议摘要。
    注意:
        阈值必须在看结果前固定，不得根据阴性对照结果调大或调小。
    """

    n_candidates: int = 18
    n_dates: int = 70
    n_stocks: int = 36
    seeds: tuple[int, ...] = (7, 11, 19)
    top_k: int = 4
    alpha: float = 0.01
    min_coverage: float = 0.72
    min_nunique: int = 20
    min_samples: int = 200
    min_ic: float = 0.04
    min_icir: float = 0.35
    min_net_return: float = 0.0
    cost_bps: float = 25.0

    def __post_init__(self) -> None:
        """校验预注册规模，避免空面板或非法门槛。"""
        if self.n_candidates < 2 or self.n_dates < 8 or self.n_stocks < 8:
            raise ValueError("阴性对照规模过小")
        if not self.seeds:
            raise ValueError("seeds 不能为空")
        if self.top_k <= 0:
            raise ValueError("top_k 必须为正整数")
        if not (0.0 < self.alpha < 1.0):
            raise ValueError("alpha 必须在 (0,1) 内")
        if self.cost_bps < 0.0:
            raise ValueError("cost_bps 不得为负")

    def version(self) -> str:
        """返回预注册阈值与规模的稳定摘要。"""
        raw = json.dumps(
            asdict(self), ensure_ascii=False, sort_keys=True, separators=(",", ":")
        )
        return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]


def _eligible_mask(
    dates: pd.DatetimeIndex,
    stocks: list[str],
    rng: np.random.Generator,
) -> np.ndarray:
    """构造含晚上市、早退市与随机停牌的资格掩码。"""
    mask = np.ones((len(dates), len(stocks)), dtype=bool)
    n_stock = len(stocks)
    n_date = len(dates)
    late_end = max(1, n_stock // 10)
    delist_start = max(late_end + 1, n_stock - n_stock // 10)
    list_offset = max(1, n_date // 6)
    delist_cut = max(list_offset + 1, n_date - n_date // 5)
    mask[:list_offset, :late_end] = False
    mask[delist_cut:, delist_start:] = False
    mask &= rng.random((n_date, n_stock)) >= 0.06
    return mask


def _synthetic_frames(
    spec: NegativeControlSpec,
    seed: int,
    signal_strength: float,
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame, pd.Series, list[tuple[str, G.Node]]]:
    """生成带真实式缺失/资格结构的合成字段、标签与候选表达式。"""
    rng = np.random.default_rng(int(seed))
    dates = pd.bdate_range("2020-01-02", periods=spec.n_dates)
    stocks = [f"S{i:03d}" for i in range(spec.n_stocks)]
    mask = _eligible_mask(dates, stocks, rng)

    close = 10.0 * np.exp(np.cumsum(rng.normal(0.0, 0.006, (len(dates), len(stocks))), axis=0))
    volume = np.exp(rng.normal(15.0, 0.4, close.shape))
    amount = close * volume
    high = close * (1.0 + np.abs(rng.normal(0.0, 0.004, close.shape)))
    low = close * (1.0 - np.abs(rng.normal(0.0, 0.004, close.shape)))
    alpha = rng.normal(0.0, 1.0, close.shape)
    noise = rng.normal(0.0, 0.15, close.shape)
    label = 0.05 + float(signal_strength) * alpha + noise

    def wide(arr: np.ndarray) -> pd.DataFrame:
        return pd.DataFrame(np.where(mask, arr, np.nan), index=dates, columns=stocks)

    panel = {
        "$open": wide(close * (1.0 + rng.normal(0.0, 0.001, close.shape))),
        "$high": wide(high),
        "$low": wide(low),
        "$close": wide(close),
        "$volume": wide(volume),
        "$amount": wide(amount),
        "$synthetic_alpha": wide(alpha),
    }
    label_wide = wide(label)
    label_series = G.to_series(label_wide).rename("LABEL_1D")

    gen = Generator(
        fields=["$close", "$volume", "$amount"],
        windows=[5, 10, 20],
        max_depth=4,
        max_nodes=10,
    )
    nodes = gen.sample(max(spec.n_candidates - 1, 0), seed=int(seed) + 101)
    nodes = list(nodes) + [G.field_node("$synthetic_alpha")]
    candidates = [(G.fingerprint(node), node) for node in nodes]
    return panel, label_wide, label_series, candidates


def _evaluate_candidate_frame(
    panel: dict[str, pd.DataFrame],
    candidates: list[tuple[str, G.Node]],
) -> tuple[pd.DataFrame, dict[str, str]]:
    """用 grammar 求值候选表达式并堆叠为因子列。"""
    columns: dict[str, pd.Series] = {}
    expr_by_fp: dict[str, str] = {}
    for fp, node in candidates:
        try:
            width = G.evaluate(node, panel)
            columns[fp] = G.to_series(width)
            expr_by_fp[fp] = G.to_qlib(node)
        except Exception:
            continue
    if not columns:
        raise ValueError("合成面板未产生可用候选")
    return pd.DataFrame(columns), expr_by_fp


def _run_one_seed(
    spec: NegativeControlSpec,
    seed: int,
    signal_strength: float,
) -> dict:
    """执行单种子生成→快筛→成本门→配额选择。"""
    panel, _label_wide, label_s, candidates = _synthetic_frames(
        spec, seed, signal_strength
    )
    factor_frame, _ = _evaluate_candidate_frame(panel, candidates)
    label_s = label_s.reindex(factor_frame.index)
    signal_fp = G.fingerprint(G.field_node("$synthetic_alpha"))
    screening_cfg = {
        "min_coverage": spec.min_coverage,
        "min_nunique": spec.min_nunique,
        "min_samples": spec.min_samples,
        "icir_window": min(20, max(5, spec.n_dates // 3)),
        "icir_keep_ratio": 0.45,
        "icir_min_keep": 3,
        "redundancy_threshold": 0.92,
        "redundancy_method": "spearman",
        "correction_alpha": spec.alpha,
        "correction_method": "bh",
    }
    screened = screening_pipeline(
        factor_frame,
        label_s,
        config=screening_cfg,
        n_tested=spec.n_candidates,
    )
    card = screened["screen_card"]
    cost_model = TransactionCostModel.from_leg_round_trip_bps(spec.cost_bps)
    passing: list[dict] = []
    if not card.empty:
        rows = {str(row["factor_name"]): row for _, row in card.iterrows()}
        for name in screened["candidates"]:
            row = rows.get(str(name))
            if row is None:
                continue
            ic = float(row.get("ic", np.nan))
            icir = float(row.get("icir", np.nan))
            if (
                not np.isfinite(ic)
                or not np.isfinite(icir)
                or abs(ic) < spec.min_ic
                or abs(icir) < spec.min_icir
            ):
                continue
            gross, turnover = fs._long_short_gross_turnover(
                factor_frame[name], label_s, horizon=1, quantile=0.2
            )
            if not np.isfinite(gross) or not np.isfinite(turnover):
                continue
            net = float(gross - cost_model.long_short_cost_rate(turnover))
            if net <= spec.min_net_return:
                continue
            passing.append({
                "factor": str(name),
                "ic": ic,
                "icir": icir,
                "net_long_short": net,
            })
    passing.sort(key=lambda item: (-abs(item["icir"]), item["factor"]))
    admitted = passing[: spec.top_k]
    admitted_names = [item["factor"] for item in admitted]
    return {
        "seed": int(seed),
        "n_candidates": len(factor_frame.columns),
        "n_screened": int(len(screened["candidates"])),
        "n_passing": len(passing),
        "n_admitted": len(admitted),
        "admitted": admitted,
        "admitted_names": admitted_names,
        "signal_admitted": bool(signal_fp in admitted_names),
    }


def run_selection_study(
    spec: NegativeControlSpec,
    *,
    signal_strength: float = 0.0,
) -> dict:
    """运行重复种子的阴性对照或已知信号召回研究。

    入参:
        spec: 预注册协议。
        signal_strength: 0 表示零信号阴性对照；>0 表示注入已知合成信号。
    出参:
        包含每种子结果、假准入率、准入数量分布、预注册摘要与召回统计的字典。
    边界:
        选择器只从通过快筛/成本门的候选中取前 top_k，不足时不补位。
        signal_strength=0 时不得根据结果改动协议；正强度时报告已知信号召回。
    异常:
        signal_strength 非有限或为负，或单种子面板/筛选输入非法时抛出 ValueError。
    """
    if not np.isfinite(signal_strength) or signal_strength < 0.0:
        raise ValueError("signal_strength 必须是非负有限数")
    per_seed = [
        _run_one_seed(spec, int(seed), float(signal_strength))
        for seed in spec.seeds
    ]
    admitted_counts = [item["n_admitted"] for item in per_seed]
    total_candidates = sum(item["n_candidates"] for item in per_seed)
    total_admitted = sum(admitted_counts)
    signal_kind = "null" if signal_strength == 0.0 else "known_signal"

    if signal_kind == "known_signal":
        n_detected = sum(1 for item in per_seed if item["signal_admitted"])
        false_admitted = sum(
            item["n_admitted"] - (1 if item["signal_admitted"] else 0)
            for item in per_seed
        )
        false_denominator = max(total_candidates - len(per_seed), 1)
        recall = {
            "n_signal_candidates": len(per_seed),
            "n_detected": int(n_detected),
            "mean_recall": float(n_detected / len(per_seed)),
            "per_seed_recall": [1.0 if item["signal_admitted"] else 0.0 for item in per_seed],
        }
        false_rate = float(false_admitted / false_denominator)
    else:
        false_admitted = total_admitted
        recall = None
        false_rate = float(total_admitted / max(total_candidates, 1))

    counts = np.asarray(admitted_counts, dtype=float)
    distribution = {
        "admitted_counts": admitted_counts,
        "mean": float(counts.mean()) if counts.size else 0.0,
        "median": float(np.median(counts)) if counts.size else 0.0,
        "p90": float(np.percentile(counts, 90)) if counts.size else 0.0,
        "max": int(counts.max()) if counts.size else 0,
        "min": int(counts.min()) if counts.size else 0,
    }
    return {
        "schema_version": "negative_control_v1",
        "signal_kind": signal_kind,
        "signal_strength": float(signal_strength),
        "preregistration": {
            "version": spec.version(),
            "protocol": asdict(spec),
            "fixed_before_run": True,
        },
        "n_seeds": len(per_seed),
        "total_candidates": int(total_candidates),
        "total_admitted": int(total_admitted),
        "false_admitted": int(false_admitted),
        "false_admission_rate": false_rate,
        "admission_rate": float(total_admitted / max(total_candidates, 1)),
        "recall_statistics": recall,
        "distribution": distribution,
        "per_seed": per_seed,
        "evidence_status": "offline_synthetic_only",
    }

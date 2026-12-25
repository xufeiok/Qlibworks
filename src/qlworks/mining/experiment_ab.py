"""GP、随机与模板生成器的公平离线 A/B。

三种策略在相同面板、候选数、深评预算与种子集合下比较；输出只代表离线
合成/提供面板上的比较，未完成真实重复实验前禁止宣称 GP 更优。
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from dataclasses import asdict, dataclass
from typing import Callable, Mapping, Sequence

import numpy as np
import pandas as pd

from qlworks.evaluation import factor_stats as fs
from qlworks.evaluation.weekly_ic import (
    WEEKLY_IC_VERSION,
    aggregate_weekly_ic,
)
from qlworks.mining import grammar as G
from qlworks.mining import operator_spec as OS
from qlworks.mining.generator import Generator
from qlworks.mining.gp_search import (
    GPIndividual,
    _node_complexity_cost,
    crowding_distances,
    pareto_fronts,
    run_gp_search,
)
from qlworks.mining.overfit import deflated_sharpe_from_series, pbo
from qlworks.pipeline_config import TransactionCostModel


@dataclass(frozen=True)
class FairABSpec:
    """预注册的离线 A/B 协议，所有策略共享同一预算与门槛。"""

    n_candidates: int = 6
    deep_eval_budget: int = 3
    seeds: tuple[int, ...] = (7, 11)
    cost_bps: float = 25.0
    top_k: int = 3
    max_generations: int = 2
    population_size: int = 8
    min_coverage: float = 0.70
    min_ic: float = 0.02
    min_icir: float = 0.20
    min_net_marginal: float = 0.0
    min_dsr: float = 0.50
    # 准入策略：absolute=逐条过绝对阈值（旧口径）；quantile=按"最短板比率"取家族分位
    admission_mode: str = "absolute"
    admission_quantile: float = 0.10

    def __post_init__(self) -> None:
        """校验公平预算边界，防止一方获得额外搜索/评估资源。"""
        if self.n_candidates <= 0:
            raise ValueError("n_candidates 必须为正整数")
        if self.deep_eval_budget <= 0 or self.deep_eval_budget > self.n_candidates:
            raise ValueError("deep_eval_budget 必须在 [1, n_candidates] 内")
        if not self.seeds:
            raise ValueError("seeds 不能为空")
        if self.cost_bps < 0.0 or not math.isfinite(self.cost_bps):
            raise ValueError("cost_bps 必须为非负有限数")
        if self.population_size < 2 or self.max_generations < 1:
            raise ValueError("population_size 至少为 2，max_generations 至少为 1")
        if self.admission_mode not in ("absolute", "quantile"):
            raise ValueError("admission_mode 只支持 absolute / quantile")
        if not 0.0 < float(self.admission_quantile) <= 1.0:
            raise ValueError("admission_quantile 必须在 (0, 1] 内")


def _panel_digest(panel: Mapping[str, pd.DataFrame], fields: Sequence[str]) -> str:
    """生成面板内容摘要，用于证明三种策略使用同一数据。"""
    digest = hashlib.sha1()
    digest.update(",".join(sorted(fields)).encode("utf-8"))
    for field in sorted(fields):
        frame = panel[field]
        digest.update(str(tuple(frame.index)).encode("utf-8"))
        digest.update(str(tuple(frame.columns)).encode("utf-8"))
        digest.update(pd.util.hash_pandas_object(frame, index=True).to_numpy().tobytes())
    return digest.hexdigest()[:16]


def _normalise_panel(
    panel: Mapping[str, pd.DataFrame],
    label: pd.Series,
) -> tuple[dict[str, pd.DataFrame], pd.Series, list[str]]:
    """校验 A/B 面板字段、索引与标签，缺输入 fail-closed。"""
    if not isinstance(panel, Mapping) or not panel:
        raise ValueError("A/B 面板不能为空")
    registry = G.load_registry()
    fields = sorted(
        field for field in panel
        if field in registry and registry[field].available and not registry[field].is_categorical
    )
    if not fields:
        raise ValueError("面板没有可用于生成的已登记数值字段")
    first = panel[fields[0]]
    if first is None or first.empty:
        raise ValueError("A/B 面板为空")
    for field in fields:
        frame = panel[field]
        if not frame.index.equals(first.index) or not frame.columns.equals(first.columns):
            raise ValueError(f"字段 {field} 与其他字段索引/列不一致")
    if label is None or len(label) == 0:
        raise ValueError("A/B 标签不能为空")
    label_s = label.copy()
    label_s = pd.to_numeric(label_s, errors="coerce").rename("label")
    return dict(panel), label_s, fields


def _weekly_ic(ic: pd.Series) -> pd.Series:
    """把逐日 IC 聚合为日历 W-FRI 有效日均值，供 DSR/PBO 使用。"""
    if ic is None or ic.empty:
        return pd.Series(dtype=float)
    bundle = aggregate_weekly_ic(ic, min_valid_days=1)
    out = bundle.mean.dropna()
    out.attrs["weekly_ic_version"] = bundle.version
    out.attrs["weekly_ic_counts"] = (
        bundle.counts.reindex(out.index).astype(int).tolist()
    )
    out.attrs["weekly_ic_boundary_week_rule"] = bundle.boundary_week_rule
    out.attrs["weekly_ic_min_valid_days"] = bundle.min_valid_days
    return out


def _mean_abs_corr(left: pd.Series, rights: Sequence[pd.Series]) -> float:
    """计算候选周频 IC 与参照集合的平均绝对相关。"""
    if left is None or left.empty or not rights:
        return 0.0
    vals = []
    for right in rights:
        if right is None or right.empty:
            continue
        aligned = pd.concat({"a": left, "b": right}, axis=1).dropna()
        if len(aligned) < 3:
            continue
        if (
            float(aligned["a"].std(ddof=0)) <= 1e-12
            or float(aligned["b"].std(ddof=0)) <= 1e-12
        ):
            continue
        corr = aligned["a"].corr(aligned["b"])
        if np.isfinite(corr):
            vals.append(abs(float(corr)))
    return float(np.mean(vals)) if vals else 0.0


def _effective_n(matrix: np.ndarray) -> float:
    """与账本同口径的周频 IC 相关特征值有效试次数。"""
    if matrix.ndim != 2 or matrix.shape[1] == 0:
        return 0.0
    if matrix.shape[1] == 1:
        return 1.0
    mat = np.nan_to_num(matrix.T.astype(float), nan=0.0)
    std = mat.std(axis=1)
    keep = std > 1e-12
    if int(keep.sum()) < 2:
        return float(keep.sum())
    mat = (mat[keep] - mat[keep].mean(axis=1, keepdims=True)) / std[keep][:, None]
    gram = (mat.T @ mat) / float(mat.shape[1])
    eig = np.clip(np.linalg.eigvalsh(gram), 1e-12, None)
    return float((eig.sum() ** 2) / (eig ** 2).sum())


class _Evaluator:
    """统一候选求值与计数，保证 A/B 指标口径一致。"""

    def __init__(
        self,
        panel: Mapping[str, pd.DataFrame],
        label: pd.Series,
        spec: FairABSpec,
        min_cross: int,
        n_trials: int = 1,
    ) -> None:
        self.panel = panel
        self.label = label
        self.spec = spec
        self.min_cross = int(min_cross)
        self.n_trials = max(int(n_trials), 1)
        self.cache: dict[str, dict] = {}
        self.evaluations = 0
        self.dsr_evaluations = 0
        self.search_fps: set[str] = set()

    def raw(self, node: G.Node, *, role: str = "search") -> dict:
        """求值单节点，缓存结果并累计实际评估次数。"""
        fp = G.fingerprint(node)
        if role == "search":
            self.search_fps.add(fp)
        if fp in self.cache:
            return self.cache[fp]
        self.evaluations += 1
        try:
            factor_wide = G.evaluate(node, dict(self.panel))
            factor_s = G.to_series(factor_wide)
            label_s = self.label
            if not label_s.index.equals(factor_s.index):
                label_s = label_s.reindex(factor_s.index)
            coverage = float(np.isfinite(factor_s.to_numpy(dtype=float)).mean())
            daily = fs.daily_ic_series(factor_s, label_s, min_cross=self.min_cross)
            weekly = _weekly_ic(daily)
            ic_mean = float(daily.mean()) if len(daily) else float("nan")
            std = float(weekly.std(ddof=1)) if len(weekly) > 1 else 0.0
            icir = float(weekly.mean() / std) if std > 1e-12 else 0.0
            gross, turnover = fs._long_short_gross_turnover(
                factor_s, label_s, horizon=1, quantile=0.2
            )
            model = TransactionCostModel.from_leg_round_trip_bps(self.spec.cost_bps)
            net_marginal = (
                float(gross - model.long_short_cost_rate(turnover))
                if np.isfinite(gross) and np.isfinite(turnover)
                else float("nan")
            )
            self.dsr_evaluations += 1
            dsr_result = deflated_sharpe_from_series(
                weekly,
                n_trials=self.n_trials,
                sr_std=0.10,
                min_obs=8,
                direction=1 if icir >= 0.0 else -1,
            )
            out = {
                "fingerprint": fp,
                "expression": G.to_qlib(node),
                "coverage": coverage,
                "ic": ic_mean,
                "icir": icir,
                "weekly_ic": weekly,
                "net_marginal": net_marginal,
                "dsr": (
                    float(dsr_result["dsr"]) if dsr_result.get("valid") else None
                ),
                "dsr_valid": bool(dsr_result.get("valid")),
                "sharpe_transform": str(
                    dsr_result.get("sharpe_transform") or "weekly_raw"
                ),
                "annualized": bool(dsr_result.get("annualized", False)),
                "complexity": _node_complexity_cost(node),
                "error": "",
            }
        except Exception as exc:  # noqa: BLE001 - A/B 将失败候选显式记为 error
            self.dsr_evaluations += 1
            out = {
                "fingerprint": fp,
                "expression": G.to_qlib(node),
                "coverage": 0.0,
                "ic": float("nan"),
                "icir": 0.0,
                "weekly_ic": pd.Series(dtype=float),
                "net_marginal": float("nan"),
                "dsr": None,
                "dsr_valid": False,
                "sharpe_transform": "weekly_raw",
                "annualized": False,
                "complexity": _node_complexity_cost(node),
                "error": str(exc),
            }
        self.cache[fp] = out
        return out


def _fitness_factory(
    evaluator: _Evaluator,
    references: Sequence[pd.Series],
) -> Callable[[G.Node], dict[str, float]]:
    """构造 GP 适应度函数，复用统一评估器中的同口径 DSR 结果。"""
    def _fitness(node: G.Node) -> dict[str, float]:
        raw = evaluator.raw(node)
        weekly = raw["weekly_ic"]
        dsr_value = float(raw["dsr"]) if raw.get("dsr_valid") else 0.0
        net_value = float(raw["net_marginal"])
        if not math.isfinite(net_value):
            net_value = -1.0
        return {
            "icir": abs(float(raw["icir"])),
            "dsr": dsr_value,
            "net_marginal": net_value,
            "redundancy": _mean_abs_corr(weekly, references),
            "complexity": float(raw["complexity"]),
        }
    return _fitness


def _gate_short_board(raw: Mapping[str, object], spec: "FairABSpec") -> float:
    """计算"最短板比率"：|IC| / |ICIR| 相对准入门槛的倍数取最小值。

    入参:
        raw:  评估器原始结果（需含 ic / icir / dsr / dsr_valid），可来自缓存
        spec: 公平 A/B 规格，提供 min_ic / min_icir / min_dsr
    出参:
        float: 最短板比率，>1 表示统计门全部过线；不可评估或 DSR 未过底线时返回 -inf
    说明:
        准入是硬门，而 GP 的预注册五目标里只有 |ICIR| 与 DSR，没有 |IC|；
        若选种只按拥挤距离，会优先挑多样性个体而丢掉能过门的个体。
        这里用质量分直接对准准入瓶颈，不改变预注册目标集。
        DSR 只作硬底线、不进 min：其倍数上限为 2，会把质量分整体压平导致并列。
    """
    dsr = (
        float(raw["dsr"])
        if raw.get("dsr_valid") and raw.get("dsr") is not None
        else float("nan")
    )
    return _quality_score(
        ic=raw.get("ic"), icir=raw.get("icir"), dsr=dsr,
        error=raw.get("error"), spec=spec,
    )


def _select_gp_nodes(
    result: Mapping,
    budget: int,
    spec: "FairABSpec | None" = None,
    evaluator=None,
) -> list[G.Node]:
    """按 Pareto 层取固定数量候选：层内质量优先、拥挤距离仅作并列打破。

    入参:
        result:    run_gp_search 的输出（需 final_individuals）
        budget:    需要取出的候选数量
        spec:      可选的公平 A/B 规格；提供时启用质量优先排序
        evaluator: 可选的统一评估器；提供时用其缓存取 |IC|/|ICIR|/DSR 计算质量分
    出参:
        list[G.Node]: 去重后的候选表达式节点，长度至多 budget
    说明:
        不提供 spec/evaluator 时退化为旧的"拥挤距离优先"，保持向后兼容。
    """
    individuals: list[GPIndividual] = list(result["final_individuals"])
    metrics = [ind.metrics for ind in individuals]
    fronts = pareto_fronts(metrics)
    ordered: list[GPIndividual] = []
    for front in fronts:
        crowd = crowding_distances(metrics, front)
        if spec is not None and evaluator is not None:
            # 质量优先：同一 Pareto 层内先按准入门最短板排序，避免"多样性专挑"挤掉可准入个体。
            ranked = sorted(
                front,
                key=lambda idx: (
                    -_gate_short_board(evaluator.raw(individuals[idx].node), spec),
                    -crowd.get(idx, 0.0),
                    individuals[idx].fingerprint,
                ),
            )
        else:
            ranked = sorted(
                front,
                key=lambda idx: (-crowd.get(idx, 0.0), individuals[idx].fingerprint),
            )
        ordered.extend(individuals[idx] for idx in ranked)
    out: list[G.Node] = []
    seen: set[str] = set()
    for ind in ordered:
        if ind.fingerprint in seen:
            continue
        seen.add(ind.fingerprint)
        out.append(ind.node)
        if len(out) == budget:
            break
    return out


def _gp_search_budget(spec: FairABSpec) -> tuple[int, int, int]:
    """计算 GP 固定评价预算，使三策略拥有真实调用上限。"""
    population = max(int(spec.population_size), int(spec.n_candidates))
    elite = max(2, population // 4)
    elite = min(elite, population)
    evaluated = population + max(0, int(spec.max_generations) - 1) * (
        population - elite
    )
    return population, elite, int(evaluated)


def _select_fast_nodes(
    pairs: Sequence[tuple[G.Node, dict]],
    count: int,
    spec: FairABSpec,
) -> list[G.Node]:
    """从同预算搜索评价结果按预注册快筛排序选出固定候选数。"""
    def _key(item):
        raw = item[1]
        valid = bool(
            not raw.get("error")
            and float(raw.get("coverage", 0.0)) >= spec.min_coverage
            and math.isfinite(float(raw.get("icir", float("nan"))))
            and math.isfinite(float(raw.get("ic", float("nan"))))
        )
        return (
            0 if valid else 1,
            -abs(float(raw.get("icir", 0.0))),
            -abs(float(raw.get("ic", 0.0))),
            str(raw.get("fingerprint", "")),
        )

    out: list[G.Node] = []
    seen: set[str] = set()
    for node, raw in sorted(pairs, key=_key):
        fp = str(raw.get("fingerprint", ""))
        if fp in seen:
            continue
        seen.add(fp)
        out.append(node)
        if len(out) == count:
            break
    return out


def _generate_candidates(
    strategy: str,
    generator: Generator,
    panel: Mapping[str, pd.DataFrame],
    label: pd.Series,
    spec: FairABSpec,
    min_cross: int,
    clock: Callable[[], float],
    *,
    references: Sequence[pd.Series],
    search_budget: int,
    gp_population: int,
    gp_elite: int,
    n_trials: int,
    blocked: frozenset[str] | set[str] = frozenset(),
) -> tuple[dict[int, list[G.Node]], _Evaluator, float]:
    """为单一策略在固定真实评价预算内搜索并选出固定候选数。

    入参:
        blocked: 前序策略已评价过的指纹集合。random/template 会跳过这些指纹，
            避免三臂共享同一批表达式而污染比较；gp 受固定评价预算限制不做排除，
            仅在报告里给出三臂准入指纹重叠率供判读。
    出参:
        (每种子候选节点, 评价器, 耗时)。
    """
    start = clock()
    evaluator = _Evaluator(panel, label, spec, min_cross, n_trials=n_trials)
    nodes_by_seed: dict[int, list[G.Node]] = {}
    seen: set[str] = set()
    if strategy == "template":
        total = search_budget * len(spec.seeds)
        universe = generator.enumerate_universe(
            max_exprs=max(total * 3, 24)
        )
        if blocked:
            universe = [n for n in universe if G.fingerprint(n) not in blocked]
        if len(universe) < total:
            raise ValueError(
                f"模板搜索空间不足（已排除前序臂指纹）: {len(universe)}/{total}"
            )
        for idx, seed in enumerate(spec.seeds):
            search_nodes = universe[idx * search_budget:(idx + 1) * search_budget]
            pairs = [(node, evaluator.raw(node)) for node in search_nodes]
            selected = _select_fast_nodes(pairs, spec.n_candidates, spec)
            if len(selected) != spec.n_candidates:
                raise ValueError(
                    f"template 种子 {seed} 候选数不足: "
                    f"{len(selected)}/{spec.n_candidates}"
                )
            nodes_by_seed[int(seed)] = selected
            seen.update(G.fingerprint(node) for node in search_nodes)
    elif strategy == "random":
        for seed in spec.seeds:
            search_nodes = generator.sample(
                search_budget,
                seed=int(seed) + 17,
                existing=seen | set(blocked),
                max_attempts=max(search_budget * 40, 300),
            )
            if len(search_nodes) != search_budget:
                raise ValueError(
                    f"random 种子 {seed} 搜索评价不足: "
                    f"{len(search_nodes)}/{search_budget}"
                )
            seen.update(G.fingerprint(node) for node in search_nodes)
            pairs = [(node, evaluator.raw(node)) for node in search_nodes]
            selected = _select_fast_nodes(pairs, spec.n_candidates, spec)
            if len(selected) != spec.n_candidates:
                raise ValueError(
                    f"random 种子 {seed} 候选数不足: "
                    f"{len(selected)}/{spec.n_candidates}"
                )
            nodes_by_seed[int(seed)] = selected
    elif strategy == "gp":
        fitness = _fitness_factory(evaluator, references)
        for seed in spec.seeds:
            result = run_gp_search(
                generator=generator,
                population_size=gp_population,
                generations=spec.max_generations,
                elite_size=gp_elite,
                mutation_rate=0.75,
                crossover_rate=0.25,
                seed=int(seed),
                existing=set(seen),
                evaluation_budget=search_budget,
                fitness_fn=fitness,
            )
            nodes_by_seed[int(seed)] = _select_gp_nodes(
                result, spec.n_candidates, spec, evaluator
            )
            seen.update(result.get("evaluated_fingerprints") or ())
    else:
        raise ValueError(f"未知策略: {strategy}")
    for seed, nodes in nodes_by_seed.items():
        if len(nodes) != spec.n_candidates:
            raise ValueError(
                f"{strategy} 种子 {seed} 候选数不足: "
                f"{len(nodes)}/{spec.n_candidates}"
            )
    elapsed = max(0.0, float(clock() - start))
    return nodes_by_seed, evaluator, elapsed


def _median_of(records: Sequence[Mapping], getter) -> float | None:
    """对记录列表按 getter 取值后取中位数；无有限值时返回 None。

    入参:
        records: 原始评估结果列表
        getter:  单条记录到数值的映射函数
    出参:
        float | None: 中位数，或 None 表示样本为空/全非有限
    """
    values = []
    for rec in records:
        try:
            val = float(getter(rec))
        except (TypeError, ValueError):
            continue
        if math.isfinite(val):
            values.append(val)
    if not values:
        return None
    return float(np.median(values))


def _mark_deep_records(candidates: Sequence[Mapping], spec: "FairABSpec") -> list[dict]:
    """把深评候选转成带 dsr / gate_score / admitted 字段的记录（未判定准入）。

    入参:
        candidates: 评估器 raw 结果列表
        spec:       公平 A/B 规格，提供 min_ic / min_icir 作为质量分尺度
    出参:
        list[dict]: 每条含 dsr（不可估为 NaN）、gate_score（质量分）
    说明:
        gate_score 只取 |IC| 与 |ICIR| 两条门的倍数最小值，不把 DSR 放进 min：
        DSR 上限为 1、门槛 0.5，其倍数最多 2，会把质量分整体压到同一上限、
        造成三臂并列不可区分；DSR 改为硬底线（见 _apply_admission）。
    """
    out: list[dict] = []
    for raw in candidates:
        dsr_value = (
            float(raw["dsr"])
            if raw.get("dsr_valid") and raw.get("dsr") is not None
            else float("nan")
        )
        rec = {**raw, "dsr": dsr_value}
        rec["gate_score"] = _quality_score(
            ic=raw.get("ic"), icir=raw.get("icir"), dsr=dsr_value,
            error=raw.get("error"), spec=spec,
        )
        out.append(rec)
    return out


def _quality_score(*, ic, icir, dsr, spec: "FairABSpec", error=None) -> float:
    """质量分：|IC|、|ICIR| 相对门槛的倍数取最小（不含 DSR，避免被 2 上限压平）。

    入参:
        ic/icir/dsr: 原始统计量
        spec:        提供 min_ic / min_icir / min_dsr
        error:       评估错误标记，非空直接判最差
    出参:
        float: 未封顶的质量分；不可评估或 DSR 不可估时返回 -inf
    说明:
        DSR 不可估的个体无法通过统计门，因此直接判最差，避免"缺 DSR 反而占优"。
    """
    if error:
        return -math.inf
    try:
        ic_abs = abs(float(ic))
        icir_abs = abs(float(icir))
        dsr_val = float(dsr)
    except (TypeError, ValueError):
        return -math.inf
    if not (math.isfinite(ic_abs) and math.isfinite(icir_abs) and math.isfinite(dsr_val)):
        return -math.inf
    if float(spec.min_dsr) > 0 and dsr_val < float(spec.min_dsr):
        # 未过 DSR 硬底线的个体不进入质量排序（记为最差而不剔除，便于审计）
        return -math.inf
    ratios = []
    if float(spec.min_ic) > 0:
        ratios.append(ic_abs / float(spec.min_ic))
    if float(spec.min_icir) > 0:
        ratios.append(icir_abs / float(spec.min_icir))
    if not ratios:
        return -math.inf
    return float(min(ratios))


def _apply_admission(records: Sequence[dict], spec: FairABSpec) -> list[str]:
    """按协议裁决准入，返回准入指纹列表（就地写入 admitted 字段）。

    入参:
        records: _mark_deep_records 产出的记录（同一 arm 同一 seed 的一批）
        spec:    公平 A/B 规格，提供 admission_mode / admission_quantile 与绝对门槛
    出参:
        list[str]: 准入指纹，顺序与记录顺序一致
    说明:
        absolute：逐条过 |IC|/|ICIR|/DSR/净边际四条绝对阈值（旧口径，行为不变）。
        quantile：先过可交易与 DSR 硬底线，再按 gate_score 取前 ceil(q×n) 条；
                  用于避免"门几乎不筛人"，并保持分位内可比。
        边界：records 为空或分位取 0 条时返回空列表，不抛异常。
    """
    mode = str(spec.admission_mode)
    admitted_fps: list[str] = []
    if mode == "quantile":
        pool = [
            rec for rec in records
            if math.isfinite(float(rec["net_marginal"]))
            and float(rec["net_marginal"]) > spec.min_net_marginal
            and math.isfinite(rec["gate_score"])
        ]
        k = max(1, int(math.ceil(float(spec.admission_quantile) * len(records)))) if records else 0
        pool.sort(key=lambda rec: (
            -rec["gate_score"],
            -abs(float(rec.get("icir") or 0.0)),
            -abs(float(rec.get("ic") or 0.0)),
            rec["fingerprint"],
        ))
        keep = {rec["fingerprint"] for rec in pool[:k]}
        for rec in records:
            rec["admitted"] = rec["fingerprint"] in keep
            if rec["admitted"]:
                admitted_fps.append(rec["fingerprint"])
        return admitted_fps
    for rec in records:
        dsr_value = float(rec["dsr"])
        admitted = bool(
            abs(float(rec["ic"])) >= spec.min_ic
            and abs(float(rec["icir"])) >= spec.min_icir
            and math.isfinite(dsr_value)
            and dsr_value >= spec.min_dsr
            and math.isfinite(float(rec["net_marginal"]))
            and float(rec["net_marginal"]) > spec.min_net_marginal
        )
        rec["admitted"] = admitted
        if admitted:
            admitted_fps.append(rec["fingerprint"])
    return admitted_fps


def _strategy_metrics(
    strategy: str,
    nodes_by_seed: Mapping[int, list[G.Node]],
    evaluator: _Evaluator,
    spec: FairABSpec,
    elapsed: float,
) -> dict:
    """汇总单一策略的准入率、多样性、PBO、净边际与计算成本。"""
    all_unique: dict[str, dict] = {}
    per_seed: list[dict] = []
    n_deep_total = 0
    admitted_records: list[dict] = []
    gate_samples: list[dict] = []

    for seed in spec.seeds:
        nodes = list(nodes_by_seed.get(int(seed), []))
        raws = [evaluator.raw(node) for node in nodes]
        for raw in raws:
            if raw["fingerprint"] not in all_unique:
                all_unique[raw["fingerprint"]] = raw
        valid_fast = [
            raw for raw in raws
            if not raw["error"]
            and raw["coverage"] >= spec.min_coverage
            and math.isfinite(raw["icir"])
            and math.isfinite(raw["ic"])
        ]
        valid_fps = {raw["fingerprint"] for raw in valid_fast}
        deep_candidates = sorted(
            raws,
            key=lambda raw: (
                0 if raw["fingerprint"] in valid_fps else 1,
                -abs(float(raw.get("icir", 0.0))),
                -abs(float(raw.get("ic", 0.0))),
                raw["fingerprint"],
            ),
        )[: spec.deep_eval_budget]
        n_deep_total += len(deep_candidates)
        seed_records = _mark_deep_records(deep_candidates, spec)
        seed_admitted = _apply_admission(seed_records, spec)
        admitted_records.extend(
            rec for rec in seed_records if rec["admitted"]
        )
        gate_samples.extend(seed_records)
        per_seed.append({
            "seed": int(seed),
            "n_candidates": len(nodes),
            "n_valid_fast": len(valid_fast),
            "n_deep_evaluated": len(deep_candidates),
            "n_admitted": len(seed_admitted),
            "admitted_fingerprints": seed_admitted,
        })

    weekly_series = [
        raw["weekly_ic"] for raw in all_unique.values()
        if raw["weekly_ic"] is not None and not raw["weekly_ic"].empty
    ]
    pbo_result = {
        "pbo": float("nan"),
        "n_splits": 0,
        "n_factors": len(weekly_series),
        "n_obs": 0,
        "note": "有效周频序列不足",
    }
    matrix = None
    if len(weekly_series) >= 2:
        min_len = min(len(s) for s in weekly_series)
        if min_len >= 8:
            matrix = np.column_stack([
                s.iloc[-min_len:].to_numpy(dtype=float) for s in weekly_series
            ])
            pbo_result = pbo(matrix)
    effective_n = (
        _effective_n(matrix)
        if matrix is not None and matrix.shape[1] >= 2
        else float(len(all_unique))
    )
    n_candidates_total = sum(len(nodes_by_seed.get(int(s), [])) for s in spec.seeds)
    n_admitted = len(admitted_records)
    net_values = [
        float(raw["net_marginal"]) for raw in admitted_records
        if math.isfinite(raw["net_marginal"])
    ]
    pbo_value = pbo_result.get("pbo")
    # PBO 只在未触边、且因子间不高度共线时才有区分力；否则仅记录数值、不参与比较。
    pbo_discountable = bool(
        pbo_value is not None
        and np.isfinite(pbo_value)
        and not pbo_result.get("degenerate", False)
        and not pbo_result.get("saturated", False)
    )
    # 深评样本的门槛分布：用于判断"准入门是否过松"（若多数臂接近 100% 过线，说明门几乎不筛）。
    deep_gate_summary = {
        "n_samples": int(len(gate_samples)),
        "median_abs_ic": _median_of(gate_samples, lambda r: abs(float(r.get("ic", 0.0)) or 0.0)),
        "median_abs_icir": _median_of(gate_samples, lambda r: abs(float(r.get("icir", 0.0)) or 0.0)),
        "median_dsr": _median_of(gate_samples, lambda r: float(r.get("dsr", float("nan")) or float("nan"))),
        "median_net_marginal": _median_of(
            gate_samples, lambda r: float(r.get("net_marginal", float("nan")) or float("nan"))
        ),
    }
    return {
        "strategy": strategy,
        "n_candidates_per_seed": int(spec.n_candidates),
        "n_candidates_total": int(n_candidates_total),
        "n_search_candidates_per_seed": (
            float(len(evaluator.search_fps) / len(spec.seeds))
            if spec.seeds else 0.0
        ),
        "search_evaluations_total": int(len(evaluator.search_fps)),
        "deep_eval_budget_per_seed": int(spec.deep_eval_budget),
        "n_deep_evaluated_total": int(n_deep_total),
        "n_admitted_total": int(n_admitted),
        "valid_admission_rate": float(n_admitted / n_deep_total) if n_deep_total else 0.0,
        "candidate_admission_rate": (
            float(n_admitted / n_candidates_total) if n_candidates_total else 0.0
        ),
        "diversity": {
            "unique_fingerprints": int(len(all_unique)),
            "unique_ratio": (
                float(len(all_unique) / n_candidates_total) if n_candidates_total else 0.0
            ),
            "effective_n": float(effective_n),
        },
        "pbo": float(pbo_value) if pbo_value is not None and np.isfinite(pbo_value) else None,
        "pbo_detail": {
            key: (None if isinstance(val, float) and not np.isfinite(val) else val)
            for key, val in pbo_result.items()
        },
        "pbo_discountable": pbo_discountable,
        "deep_gate_summary": deep_gate_summary,
        "admission": {
            "mode": str(spec.admission_mode),
            "quantile": float(spec.admission_quantile),
            "min_ic": float(spec.min_ic),
            "min_icir": float(spec.min_icir),
            "min_dsr": float(spec.min_dsr),
            "min_net_marginal": float(spec.min_net_marginal),
            "admitted_median_gate_score": _median_of(
                admitted_records, lambda r: float(r.get("gate_score", float("nan")))
            ),
        },
        "portfolio_net_marginal": (
            float(np.mean(net_values)) if net_values else None
        ),
        "compute_cost": {
            "evaluations": int(evaluator.evaluations),
            "dsr_evaluations": int(evaluator.dsr_evaluations),
            "seconds": round(float(elapsed), 6),
        },
        "per_seed": per_seed,
    }


def run_fair_ab(
    panel: Mapping[str, pd.DataFrame],
    label: pd.Series,
    *,
    n_candidates: int = 6,
    deep_eval_budget: int = 3,
    seeds: tuple[int, ...] = (7, 11),
    cost_bps: float = 25.0,
    top_k: int = 3,
    max_generations: int = 2,
    population_size: int = 8,
    data_scope: str = "offline_synthetic_ab",
    admission_mode: str = "absolute",
    admission_quantile: float = 0.10,
    clock: Callable[[], float] = time.perf_counter,
) -> dict:
    """在相同面板/预算/种子上比较 GP、随机与模板生成器。

    入参:
        panel: 字段名到宽表的映射，字段必须是已登记数值字段。
        label: 对齐全样本的收益标签。
        n_candidates/deep_eval_budget: 每种子候选数与深评预算。
        seeds/cost_bps/top_k: 公共种子、成本和组合参数。
        max_generations/population_size: GP 搜索预算（不影响另两策略的候选数）。
        data_scope: 报告声明的证据口径；默认合成面板口径，读真实缓存面板时须显式改为
            "offline_real_panel_ab"，避免把真实数据对照标注成合成对照。
        admission_mode: 准入裁决口径，"absolute"（逐条过绝对阈值，默认）/ "quantile"
            （过可交易底线后按最短板比率取分位，用于避免准入门几乎不筛人）。
        admission_quantile: quantile 口径的分位比例，须在 (0, 1] 内。
        clock: 可注入单调计时器，便于确定性测试。
    出参:
        含公平性校验、三策略指标与 claims 的字典。
    边界:
        GP 搜索内 fitness/DSR 评价与随机/模板搜索评价统一计入固定预算；
        三策略真实评价数、候选数或深评次数不一致时结果标 invalid，并禁止
        输出公平性或 GP 优越性声明。
    异常:
        预算不一致、面板/标签非法或策略生成不足时 fail-closed。
    """
    spec = FairABSpec(
        n_candidates=int(n_candidates),
        deep_eval_budget=int(deep_eval_budget),
        seeds=tuple(int(s) for s in seeds),
        cost_bps=float(cost_bps),
        top_k=int(top_k),
        max_generations=int(max_generations),
        population_size=int(population_size),
        admission_mode=str(admission_mode),
        admission_quantile=float(admission_quantile),
    )
    panel_dict, label_s, fields = _normalise_panel(panel, label)
    n_stocks = int(panel_dict[fields[0]].shape[1])
    min_cross = max(3, min(10, n_stocks // 2))
    generator = Generator(
        fields=fields,
        windows=(5, 10, 20),
        max_depth=4,
        max_nodes=10,
    )
    digest = _panel_digest(panel_dict, fields)
    gp_population, gp_elite, search_budget = _gp_search_budget(spec)
    n_trials = max(search_budget * len(spec.seeds), 1)
    reference_nodes = generator.enumerate_universe(
        max_exprs=max(4, min(spec.n_candidates * 2, 12))
    )[:4]
    reference_evaluator = _Evaluator(
        panel_dict, label_s, spec, min_cross, n_trials=n_trials
    )
    references = [
        reference_evaluator.raw(node, role="reference")["weekly_ic"]
        for node in reference_nodes
    ]
    strategies: dict[str, dict] = {}
    blocked: set[str] = set()
    for strategy in ("gp", "random", "template"):
        nodes_by_seed, evaluator, elapsed = _generate_candidates(
            strategy,
            generator,
            panel_dict,
            label_s,
            spec,
            min_cross,
            clock,
            references=references,
            search_budget=search_budget,
            gp_population=gp_population,
            gp_elite=gp_elite,
            n_trials=n_trials,
            blocked=frozenset(blocked),
        )
        strategies[strategy] = _strategy_metrics(
            strategy, nodes_by_seed, evaluator, spec, elapsed
        )
        blocked |= set(evaluator.search_fps)

    names = ("gp", "random", "template")
    raw_counts = [strategies[name]["compute_cost"]["evaluations"] for name in names]
    dsr_counts = [
        strategies[name]["compute_cost"]["dsr_evaluations"] for name in names
    ]
    search_counts = [strategies[name]["search_evaluations_total"] for name in names]
    deep_counts = [strategies[name]["n_deep_evaluated_total"] for name in names]
    selected_counts = [strategies[name]["n_candidates_total"] for name in names]
    selected_per_seed = [
        strategies[name]["n_candidates_per_seed"] for name in names
    ]
    expected_search = search_budget * len(spec.seeds)
    expected_deep = spec.deep_eval_budget * len(spec.seeds)
    same_candidate = (
        len(set(selected_counts)) == 1
        and len(set(selected_per_seed)) == 1
        and selected_per_seed[0] == spec.n_candidates
    )
    same_search = (
        len(set(search_counts)) == 1 and search_counts[0] == expected_search
    )
    same_real = len(set(raw_counts)) == 1
    same_dsr = len(set(dsr_counts)) == 1
    same_deep = (
        len(set(deep_counts)) == 1 and deep_counts[0] == expected_deep
    )
    fairness_valid = bool(
        same_candidate and same_search and same_real and same_dsr and same_deep
    )
    fairness = {
        "valid": fairness_valid,
        "same_panel": True,
        "same_seeds": True,
        "same_candidate_budget": bool(same_candidate),
        "same_search_evaluations": bool(same_search),
        "same_real_evaluations": bool(same_real),
        "same_dsr_evaluations": bool(same_dsr),
        "same_deep_eval_budget": bool(same_deep),
        "evaluation_budget_per_seed": int(search_budget),
        "expected_search_evaluations_total": int(expected_search),
        "shared_reference_evaluations": int(reference_evaluator.evaluations),
        "panel_digest": digest,
        "fields": fields,
    }
    if not fairness_valid:
        fairness["reason"] = "三策略实际搜索/DSR/深评评价预算不一致，比较无效"
        claims = {
            "gp_superior": False,
            "superiority_claim_allowed": False,
            "scope": "invalid_unfair_comparison",
            "reason": fairness["reason"],
        }
        evidence_status = "invalid_unfair_comparison"
    else:
        claims = {
            "gp_superior": False,
            "superiority_claim_allowed": False,
            "scope": str(data_scope),
            "note": "仅为离线公平比较；未完成真实重复实验，不作 GP 优越性宣称",
        }
        evidence_status = (
            "offline_synthetic_only" if data_scope == "offline_synthetic_ab" else str(data_scope)
        )
    overlap = _arm_overlap(strategies)
    fairness["arm_overlap"] = overlap
    return {
        "schema_version": "fair_ab_v1",
        "valid": fairness_valid,
        "fairness_valid": fairness_valid,
        "weekly_ic_version": WEEKLY_IC_VERSION,
        "spec": asdict(spec),
        "fairness": fairness,
        "strategies": strategies,
        "claims": claims,
        "evidence_status": evidence_status,
    }


def _arm_overlap(strategies: Mapping[str, Mapping[str, object]]) -> dict:
    """统计三臂准入指纹的两两重叠，用于判读候选池是否独立。

    入参:
        strategies: 各策略指标字典（含 per_seed[i]["admitted_fingerprints"]）。
    出参:
        {"admitted_unique": 各臂去重数, "pairwise": {对: 交集数},
         "all_three": 三臂共有数, "max_overlap_ratio": 最大单选重叠比}。
    边界:
        某臂无准入记录时比值按 0 处理，不抛出。
    注意:
        重叠率 > 0.20 表示三臂仍在共享同一批表达式，结论需打折。
    """
    sets: dict[str, set[str]] = {}
    for name, payload in strategies.items():
        fps: set[str] = set()
        for seed_row in payload.get("per_seed", []) or []:  # type: ignore[union-attr]
            fps |= {str(fp) for fp in (seed_row.get("admitted_fingerprints") or [])}
        sets[str(name)] = fps
    names = list(sets)
    pairwise: dict[str, int] = {}
    ratio = 0.0
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            inter = len(sets[a] & sets[b])
            pairwise[f"{a}&{b}"] = inter
            denom = max(1, min(len(sets[a]), len(sets[b])))
            ratio = max(ratio, inter / denom)
    return {
        "admitted_unique": {k: len(v) for k, v in sets.items()},
        "pairwise": pairwise,
        "all_three": len(set.intersection(*sets.values())) if sets else 0,
        "max_overlap_ratio": round(float(ratio), 4),
    }

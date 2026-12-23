"""可选的最小多目标遗传搜索（GP）。

只在现有 Node/AST、Generator 与 Ledger 上扩展，不替换默认模板/随机生产路径。
每个个体必须通过 grammar 与深度、节点、窗口、字段约束，保留 parent_ids 谱系。
"""

from __future__ import annotations

import hashlib
import json
import math
import random
from dataclasses import dataclass
from typing import Callable, Iterable, Mapping, Optional, Sequence

from qlworks.mining import grammar as G
from qlworks.mining import operator_spec as OS
from qlworks.mining.generator import Generator


OBJECTIVE_DIRECTIONS: dict[str, str] = {
    "icir": "max",
    "dsr": "max",
    "net_marginal": "max",
    "redundancy": "min",
    "complexity": "min",
}
_REQUIRED_FITNESS = ("icir", "dsr", "net_marginal", "redundancy")


@dataclass(frozen=True)
class GPIndividual:
    """一个 GP 个体及其谱系与多目标指标。"""

    individual_id: str
    generation: int
    node: G.Node
    fingerprint: str
    parent_ids: tuple[str, ...]
    origin: str
    metrics: dict[str, float]


def _objective_vector(
    metrics: Mapping[str, float],
    directions: Mapping[str, str],
) -> tuple[float, ...]:
    """把多目标指标转换到统一最大化比较空间，缺失值视为最差。"""
    vec = []
    for key, direction in directions.items():
        try:
            value = float(metrics.get(key, float("nan")))
        except (TypeError, ValueError):
            value = float("nan")
        if direction == "max":
            vec.append(value if math.isfinite(value) else -float("inf"))
        else:
            vec.append(-value if math.isfinite(value) else -float("inf"))
    return tuple(vec)


def _dominates(a: tuple[float, ...], b: tuple[float, ...]) -> bool:
    """a 在所有目标上不劣于 b，且至少一个目标严格更优。"""
    ge = all(x >= y for x, y in zip(a, b))
    gt = any(x > y for x, y in zip(a, b))
    return ge and gt


def pareto_fronts(
    metrics_list: Sequence[Mapping[str, float]],
    directions: Optional[Mapping[str, str]] = None,
) -> list[list[int]]:
    """对指标列表做非支配分层。

    入参:
        metrics_list: 每个元素的指标字典。
        directions: 目标方向映射；缺省使用阶段 3 预注册的五目标方向。
    出参:
        分层列表；第 0 层为 Pareto 非支配前沿，索引保持升序。
    边界:
        缺失/非有限目标视为最差；完全相同的点互不支配，留在同一层。
    """
    dirs = dict(directions or OBJECTIVE_DIRECTIONS)
    vectors = [_objective_vector(item, dirs) for item in metrics_list]
    remaining = set(range(len(vectors)))
    fronts: list[list[int]] = []
    while remaining:
        front = []
        for idx in sorted(remaining):
            dominated = any(
                _dominates(vectors[other], vectors[idx])
                for other in remaining if other != idx
            )
            if not dominated:
                front.append(idx)
        if not front:
            front = sorted(remaining)
        fronts.append(front)
        remaining.difference_update(front)
    return fronts


def crowding_distances(
    metrics_list: Sequence[Mapping[str, float]],
    indices: Sequence[int],
    directions: Optional[Mapping[str, str]] = None,
) -> dict[int, float]:
    """计算同一 Pareto 层内的拥挤距离，用于确定性保留边界解。"""
    dirs = dict(directions or OBJECTIVE_DIRECTIONS)
    idxs = list(indices)
    dist = {idx: 0.0 for idx in idxs}
    if len(idxs) <= 2:
        return {idx: float("inf") for idx in idxs}
    vectors = {
        idx: _objective_vector(metrics_list[idx], dirs)
        for idx in idxs
    }
    for pos in range(len(dirs)):
        ordered = sorted(idxs, key=lambda idx: (vectors[idx][pos], idx))
        dist[ordered[0]] = float("inf")
        dist[ordered[-1]] = float("inf")
        low = vectors[ordered[0]][pos]
        high = vectors[ordered[-1]][pos]
        span = high - low
        if not math.isfinite(span) or span <= 1e-12:
            continue
        for j in range(1, len(ordered) - 1):
            if not math.isfinite(dist[ordered[j]]):
                continue
            gap = vectors[ordered[j + 1]][pos] - vectors[ordered[j - 1]][pos]
            dist[ordered[j]] += max(0.0, gap) / span
    return dist


def select_elites(
    individuals: Sequence[GPIndividual],
    elite_size: int,
    directions: Optional[Mapping[str, str]] = None,
) -> list[GPIndividual]:
    """按 Pareto 层与拥挤距离选择确定性精英，保持节点原样不变。"""
    if elite_size <= 0:
        return []
    metrics = [ind.metrics for ind in individuals]
    fronts = pareto_fronts(metrics, directions)
    ordered: list[GPIndividual] = []
    for front in fronts:
        crowd = crowding_distances(metrics, front, directions)
        ranked = sorted(
            front,
            key=lambda idx: (-crowd.get(idx, 0.0), individuals[idx].fingerprint,
                             individuals[idx].individual_id),
        )
        ordered.extend(individuals[idx] for idx in ranked)
        if len(ordered) >= elite_size:
            break
    return ordered[:elite_size]


def _walk_paths(node: G.Node, path: tuple[int, ...] = ()):
    """产出 (路径, 节点) 序列。"""
    yield path, node
    for i, child in enumerate(node.args):
        yield from _walk_paths(child, path + (i,))


def _replace_at(node: G.Node, path: tuple[int, ...], replacement: G.Node) -> G.Node:
    """按子节点路径替换 AST 子树。"""
    if not path:
        return replacement
    children = list(node.args)
    idx = path[0]
    children[idx] = _replace_at(children[idx], path[1:], replacement)
    return G.Node(op=node.op, args=tuple(children), field=node.field, const=node.const)


def _window_errors(node: G.Node, windows: Sequence[int]) -> list[str]:
    """检查全部已注册窗口参数是否落在生成器允许集合内。"""
    errors: list[str] = []
    allowed = set(int(w) for w in windows)
    for _, item in _walk_paths(node):
        if not item.op:
            continue
        spec = OS.get_operator_spec(item.op)
        if spec is None or spec.window_arg is None:
            continue
        arg = item.args[spec.window_arg]
        if arg.const is None or not float(arg.const).is_integer():
            errors.append(f"{item.op} 窗口不是整数常量")
        elif int(arg.const) not in allowed:
            errors.append(f"{item.op} 窗口 {int(arg.const)} 不在允许集合")
    return errors


def _constraints_errors(node: G.Node, generator: Generator) -> list[str]:
    """返回节点违反语法、结构、字段或窗口约束的全部原因。"""
    errors = list(G.validate(node))
    depth, nodes = G.complexity(node)
    if depth > generator.max_depth:
        errors.append(f"深度 {depth} 超过 {generator.max_depth}")
    if nodes > generator.max_nodes:
        errors.append(f"节点数 {nodes} 超过 {generator.max_nodes}")
    extra_fields = sorted(G.fields_of(node) - set(generator.fields))
    if extra_fields:
        errors.append(f"字段不在生成器约束内: {extra_fields}")
    errors.extend(_window_errors(node, generator.windows))
    return errors


def _mutate(
    node: G.Node,
    rng: random.Random,
    generator: Generator,
) -> Optional[G.Node]:
    """执行一次约束内变异；连续失败返回 None，由上层重试或换父代。"""
    paths = list(_walk_paths(node))
    leaf_paths = [path for path, item in paths if item.field]
    window_nodes = []
    for path, item in paths:
        spec = OS.get_operator_spec(item.op) if item.op else None
        if spec is not None and spec.window_arg is not None:
            window_nodes.append((path, item, spec))

    for _ in range(40):
        mode = rng.choice(("window", "field", "wrap", "subtree"))
        candidate: Optional[G.Node] = None
        if mode == "window" and window_nodes:
            path, item, spec = rng.choice(window_nodes)
            args = list(item.args)
            args[spec.window_arg] = G.const_node(rng.choice(generator.windows))
            candidate = _replace_at(
                node, path,
                G.Node(op=item.op, args=tuple(args), field=item.field, const=item.const),
            )
        elif mode == "field" and leaf_paths:
            path = rng.choice(leaf_paths)
            candidate = _replace_at(
                node, path, G.field_node(rng.choice(generator.fields))
            )
        elif mode == "wrap":
            unary = OS.generator_operators("unary")
            ts_ops = OS.generator_operators("ts1")
            if unary and rng.random() < 0.5:
                candidate = G.op_node(rng.choice(unary), node)
            elif ts_ops:
                candidate = G.op_node(
                    rng.choice(ts_ops), node, G.const_node(rng.choice(generator.windows))
                )
        else:
            path, _ = rng.choice(paths)
            replacement = generator._make(rng, 1)
            candidate = _replace_at(node, path, replacement)
        if candidate is not None and G.fingerprint(candidate) != G.fingerprint(node):
            if not _constraints_errors(candidate, generator):
                return candidate
    return None


def _crossover(
    left: G.Node,
    right: G.Node,
    rng: random.Random,
    generator: Generator,
) -> Optional[G.Node]:
    """在两个父代间交换合法子树；无合法后代返回 None。"""
    left_paths = list(_walk_paths(left))
    right_paths = [item for _, item in _walk_paths(right)]
    for _ in range(50):
        left_path, _ = rng.choice(left_paths)
        replacement = rng.choice(right_paths)
        child = _replace_at(left, left_path, replacement)
        if G.fingerprint(child) == G.fingerprint(left):
            continue
        if not _constraints_errors(child, generator):
            return child
    return None


def _node_complexity_cost(node: G.Node) -> float:
    """按 OperatorSpec 成本累加 AST 复杂度，叶子按 0.5 计。"""
    if not node.op:
        return 0.5
    spec = OS.get_operator_spec(node.op)
    own = float(spec.complexity_cost) if spec is not None else 1.0
    return own + sum(_node_complexity_cost(child) for child in node.args)


def _evaluate_fitness(
    node: G.Node,
    fitness_fn: Callable[[G.Node], Mapping[str, float]],
) -> dict[str, float]:
    """调用注入适应度并强制五目标完整、有限。"""
    raw = fitness_fn(node)
    if not isinstance(raw, Mapping):
        raise TypeError("fitness_fn 必须返回指标映射")
    metrics: dict[str, float] = {}
    for key in _REQUIRED_FITNESS:
        if key not in raw:
            raise ValueError(f"fitness_fn 缺少目标: {key}")
        value = float(raw[key])
        if not math.isfinite(value):
            raise ValueError(f"fitness_fn 目标非有限: {key}")
        metrics[key] = value
    complexity = raw.get("complexity", _node_complexity_cost(node))
    complexity = float(complexity)
    if not math.isfinite(complexity) or complexity <= 0.0:
        raise ValueError("complexity 目标必须为正有限数")
    metrics["complexity"] = complexity
    return metrics


def _initial_nodes(
    generator: Generator,
    count: int,
    seed: int,
    existing: set[str],
) -> list[G.Node]:
    """生成互不重复且满足约束的初始种群。"""
    seen = set(existing)
    out: list[G.Node] = []
    for attempt in range(40):
        batch = generator.sample(
            count * 3,
            seed=seed + attempt * 7919,
            existing=seen,
            max_attempts=max(count * 30, 300),
        )
        for node in batch:
            fp = G.fingerprint(node)
            if fp in seen:
                continue
            seen.add(fp)
            if _constraints_errors(node, generator):
                continue
            out.append(node)
            if len(out) == count:
                return out
    for node in generator.enumerate_universe(max_exprs=max(count * 200, 2000)):
        fp = G.fingerprint(node)
        if fp in seen:
            continue
        seen.add(fp)
        if _constraints_errors(node, generator):
            continue
        out.append(node)
        if len(out) == count:
            return out
    if len(out) < count:
        raise ValueError(f"搜索空间不足：仅得到 {len(out)}/{count} 个唯一初始个体")
    return out


def _choose_parent(
    population: Sequence[GPIndividual],
    ranks: Mapping[str, int],
    rng: random.Random,
) -> GPIndividual:
    """二元锦标赛：Pareto 层更靠前者胜出，同层随机。"""
    a, b = rng.sample(list(population), 2)
    if ranks.get(a.individual_id, 999) < ranks.get(b.individual_id, 999):
        return a
    if ranks.get(b.individual_id, 999) < ranks.get(a.individual_id, 999):
        return b
    return a if rng.random() < 0.5 else b


def _record_gp_ledger(
    ledger,
    history: Sequence[Mapping[str, object]],
    *,
    seed: int,
    family: str,
    horizon: Optional[int],
    panel_version: str,
    identity_context: Optional[Mapping[str, object]],
) -> dict[str, str]:
    """把全部代中实际评价过的唯一表达式写入现有账本并保留谱系。

    去重语义:
        同一 fingerprint 仅在首次实际 fitness 评价所在代记录一次；精英保留
        只复制指标、不重复消耗 fitness 预算，因此不重复记试次。
    """
    from qlworks.experiment_identity import build_experiment_identity
    from qlworks.mining.ledger import TrialRecord

    all_individuals = [
        ind
        for snapshot in history
        for ind in snapshot["individuals"]  # type: ignore[index]
    ]
    by_id = {ind.individual_id: ind for ind in all_individuals}
    evaluated: list[GPIndividual] = []
    seen_fps: set[str] = set()
    for snapshot in history:
        for ind in snapshot["individuals"]:  # type: ignore[index]
            if ind.fingerprint in seen_fps:
                continue
            seen_fps.add(ind.fingerprint)
            evaluated.append(ind)
    allowed_context = {
        "grammar_version", "research_protocol_version", "data_snapshot_id",
        "qlib_source_sig", "cost_model_version", "eligibility_version",
        "window_start", "window_end", "universe_version",
    }
    ctx = {
        key: value
        for key, value in dict(identity_context or {}).items()
        if key in allowed_context and value is not None
    }
    recorded: dict[str, str] = {}
    for ind in evaluated:
        parent_fps = [
            by_id[pid].fingerprint if pid in by_id else pid
            for pid in ind.parent_ids
        ]
        identity = build_experiment_identity(
            ind.fingerprint,
            engine="gp",
            searcher="gp",
            trial_kind="auto",
            panel_version=panel_version,
            label_version=f"LABEL_{int(horizon)}D" if horizon else "",
            horizon=horizon,
            **ctx,
        )
        rec = TrialRecord(
            fingerprint=ind.fingerprint,
            expr_qlib=G.to_qlib(ind.node),
            engine="gp",
            family=family,
            seed=int(seed),
            gen_params=json.dumps({
                "individual_id": ind.individual_id,
                "generation": ind.generation,
                "origin": ind.origin,
                "parent_individual_ids": list(ind.parent_ids),
                "metrics": ind.metrics,
            }, ensure_ascii=False, sort_keys=True),
            horizon=horizon,
            panel_version=panel_version,
            verdict="deferred",
            parent_ids=",".join(parent_fps),
            experiment_id=identity.experiment_id,
            experiment_identity=identity.to_dict(),
        )
        ledger.record(rec, commit=False)
        recorded[ind.fingerprint] = ind.individual_id
    ledger.flush()
    return recorded


def individual_to_dict(ind: GPIndividual) -> dict:
    """把 GP 个体转为 JSON 可序列化字典。"""
    return {
        "individual_id": ind.individual_id,
        "generation": int(ind.generation),
        "fingerprint": ind.fingerprint,
        "expression": G.to_qlib(ind.node),
        "parent_ids": list(ind.parent_ids),
        "origin": ind.origin,
        "metrics": dict(ind.metrics),
    }


def run_gp_search(
    *,
    generator: Generator,
    population_size: int,
    generations: int,
    elite_size: int,
    fitness_fn: Callable[[G.Node], Mapping[str, float]],
    seed: int = 7,
    mutation_rate: float = 0.7,
    crossover_rate: float = 0.3,
    existing: Optional[Iterable[str]] = None,
    ledger=None,
    record_ledger: bool = False,
    evaluation_budget: Optional[int] = None,
    family: str = "other",
    horizon: Optional[int] = None,
    panel_version: str = "",
    identity_context: Optional[Mapping[str, object]] = None,
) -> dict:
    """运行约束内最小多目标 GP。

    入参:
        generator: 现有 Generator，提供字段、窗口与深度/节点上限。
        population_size/generations/elite_size: 种群、代数和精英数。
        fitness_fn: 可注入适应度函数，返回至少 icir/dsr/net_marginal/redundancy；
            complexity 缺失时由 OperatorSpec 自动计算。
        seed/mutation_rate/crossover_rate: 随机种子与变异/交叉概率。
        existing: 已存在指纹集合，避免重复评估。
        ledger/record_ledger: 显式开启后写入现有 Trial Ledger。
        evaluation_budget: 可选唯一 fitness 评价上限；精英复制不消耗预算。
    出参:
        含 final_individuals、逐代 history、elites、规格指纹与账本写回摘要的字典。
    边界:
        每个后代必须通过 grammar.validate 与生成器全部约束；精英节点原样保留。
    异常:
        规模非法、适应度目标缺失/非有限、搜索空间不足或账本缺失时 fail-closed。
    """
    if population_size < 2 or generations < 1:
        raise ValueError("population_size 至少为 2，generations 至少为 1")
    if not (1 <= elite_size <= population_size):
        raise ValueError("elite_size 必须在 [1, population_size] 内")
    if not (0.0 <= mutation_rate <= 1.0) or not (0.0 <= crossover_rate <= 1.0):
        raise ValueError("mutation_rate/crossover_rate 必须在 [0,1] 内")
    if not callable(fitness_fn):
        raise TypeError("fitness_fn 必须可调用")
    if record_ledger and ledger is None:
        raise ValueError("record_ledger=True 时必须传入 Ledger")
    if evaluation_budget is not None and int(evaluation_budget) < population_size:
        raise ValueError("evaluation_budget 不能小于 population_size")

    existing_fps = {str(x) for x in (existing or ())}
    spec_payload = {
        "population_size": int(population_size),
        "generations": int(generations),
        "elite_size": int(elite_size),
        "mutation_rate": float(mutation_rate),
        "crossover_rate": float(crossover_rate),
        "seed": int(seed),
        "fields": list(generator.fields),
        "windows": list(generator.windows),
        "max_depth": int(generator.max_depth),
        "max_nodes": int(generator.max_nodes),
        "evaluation_budget": (
            int(evaluation_budget) if evaluation_budget is not None else None
        ),
        "objectives": OBJECTIVE_DIRECTIONS,
    }
    spec_fingerprint = hashlib.sha1(
        json.dumps(spec_payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
    ).hexdigest()[:16]

    init_nodes = _initial_nodes(
        generator, population_size, int(seed), existing_fps
    )
    population = [
        GPIndividual(
            individual_id=f"gp_s{int(seed)}_g0_{idx:03d}",
            generation=0,
            node=node,
            fingerprint=G.fingerprint(node),
            parent_ids=(),
            origin="init",
            metrics=_evaluate_fitness(node, fitness_fn),
        )
        for idx, node in enumerate(init_nodes)
    ]
    evaluated_fps = {ind.fingerprint for ind in population}
    fitness_evaluations = len(population)
    history: list[dict] = []

    for gen_idx in range(int(generations)):
        elites = select_elites(population, int(elite_size))
        history.append({
            "generation": gen_idx,
            "individuals": list(population),
            "elites": list(elites),
            "elite_fingerprints": [ind.fingerprint for ind in elites],
        })
        if gen_idx == int(generations) - 1:
            break

        rng = random.Random(int(seed) + (gen_idx + 1) * 100003)
        fronts = pareto_fronts([ind.metrics for ind in population])
        ranks = {
            population[idx].individual_id: rank
            for rank, front in enumerate(fronts)
            for idx in front
        }
        next_generation = gen_idx + 1
        # 去重必须同时覆盖外部已有指纹与本次搜索已评价指纹，避免跨种子重复计费。
        seen_fps = set(existing_fps) | set(evaluated_fps)
        next_population: list[GPIndividual] = []
        for idx, elite in enumerate(elites):
            clone = GPIndividual(
                individual_id=f"gp_s{int(seed)}_g{next_generation}_{idx:03d}",
                generation=next_generation,
                node=elite.node,
                fingerprint=elite.fingerprint,
                parent_ids=(elite.individual_id,),
                origin="elite",
                metrics=dict(elite.metrics),
            )
            next_population.append(clone)
            seen_fps.add(clone.fingerprint)

        attempts = 0
        max_attempts = (
            0 if float(mutation_rate) == 0.0 and float(crossover_rate) == 0.0
            else population_size * 120
        )
        while len(next_population) < population_size and attempts < max_attempts:
            attempts += 1
            if (
                evaluation_budget is not None
                and fitness_evaluations >= int(evaluation_budget)
            ):
                break
            parent1 = _choose_parent(population, ranks, rng)
            child_node = None
            parents = (parent1.individual_id,)
            origin = "mutation"
            use_crossover = (
                len(population) >= 2
                and rng.random() < float(crossover_rate)
            )
            use_mutation = rng.random() < float(mutation_rate)
            if use_crossover:
                parent2 = _choose_parent(
                    [ind for ind in population if ind.individual_id != parent1.individual_id],
                    ranks,
                    rng,
                )
                child_node = _crossover(parent1.node, parent2.node, rng, generator)
                if child_node is not None:
                    parents = (parent1.individual_id, parent2.individual_id)
                    origin = "crossover"
            if child_node is None and use_mutation:
                child_node = _mutate(parent1.node, rng, generator)
            if child_node is None:
                continue
            fp = G.fingerprint(child_node)
            if fp in seen_fps:
                continue
            seen_fps.add(fp)
            evaluated_fps.add(fp)
            fitness_evaluations += 1
            next_population.append(GPIndividual(
                individual_id=f"gp_s{int(seed)}_g{next_generation}_{len(next_population):03d}",
                generation=next_generation,
                node=child_node,
                fingerprint=fp,
                parent_ids=parents,
                origin=origin,
                metrics=_evaluate_fitness(child_node, fitness_fn),
            ))

        if len(next_population) < population_size:
            # 预算耗尽或变异/交叉概率为 0 时，用已评估精英补齐种群；
            # 精英复制不重复调用 fitness_fn，也不重复计入多重检验。
            carry_idx = 0
            while len(next_population) < population_size:
                elite = elites[carry_idx % len(elites)]
                carry_idx += 1
                next_population.append(GPIndividual(
                    individual_id=f"gp_s{int(seed)}_g{next_generation}_{len(next_population):03d}",
                    generation=next_generation,
                    node=elite.node,
                    fingerprint=elite.fingerprint,
                    parent_ids=(elite.individual_id,),
                    origin="elite_carry",
                    metrics=dict(elite.metrics),
                ))
        population = next_population

    ledger_recorded: dict[str, str] = {}
    if record_ledger:
        ledger_recorded = _record_gp_ledger(
            ledger,
            history,
            seed=seed,
            family=family,
            horizon=horizon,
            panel_version=panel_version,
            identity_context=identity_context,
        )
    final_snapshot = history[-1]
    return {
        "schema_version": "gp_search_v1",
        "spec_fingerprint": spec_fingerprint,
        "objectives": dict(OBJECTIVE_DIRECTIONS),
        "history": history,
        "final_individuals": list(final_snapshot["individuals"]),
        "final_elites": list(final_snapshot["elites"]),
        "ledger_recorded": ledger_recorded,
        "fitness_evaluations": int(fitness_evaluations),
        "evaluated_fingerprints": sorted(evaluated_fps),
    }

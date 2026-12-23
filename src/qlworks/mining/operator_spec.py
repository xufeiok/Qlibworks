"""轻量 OperatorSpec：校验、生成、本地求值与后端适配的单一事实源。

本模块不重写 AST/IR，只收敛算子元数据与自定义求值注册。grammar、generator
和适配器均从此读取算子集合，避免维护多份相互漂移的名单。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Iterable, Optional

DEFAULT_WINDOWS: tuple[int, ...] = (5, 10, 20, 60, 120, 250)


@dataclass(frozen=True)
class OperatorSpec:
    """一个算子的完整轻量契约。

    入参:
        name/arity/arg_types: 算子名、参数个数与参数类型序列。
        output_type: 输出类型（当前统一为 series）。
        window_arg/allowed_windows/min_window: 窗口参数位置与允许范围。
        nan_policy/warmup: NaN 与预热语义标签，供适配器和审计消费。
        complexity_cost: 相对复杂度成本，供搜索与 Pareto 复杂度目标复用。
        category/generator_group: 校验分类与生成器采样分组。
        qlib_supported/supported: 是否可由 Qlib 表达、当前是否启用。
        duckdb_support: translate / fallback_qlib / reject，禁止静默不同语义。
        commutative: 是否满足交换律，供规范化和指纹复用。
    出参:
        不可变规格对象。
    边界:
        窗口约束以调用方传入 DEFAULT_WINDOWS 为准；自定义算子可声明自己的集合。
    注意:
        新增算子必须在此注册一次；求值语义通过 evaluator 注入或复用既有分组。
    """

    name: str
    arity: int
    arg_types: tuple[str, ...]
    output_type: str = "series"
    window_arg: Optional[int] = None
    allowed_windows: Optional[tuple[int, ...]] = None
    min_window: Optional[int] = None
    nan_policy: str = "skip_missing"
    warmup: str = "min_periods_1"
    complexity_cost: float = 1.0
    category: str = "transform"
    generator_group: Optional[str] = None
    qlib_supported: bool = True
    duckdb_support: str = "fallback_qlib"
    supported: bool = True
    commutative: bool = False

    def __post_init__(self) -> None:
        """校验规格自身一致性，避免坏定义扩散到多个模块。"""
        if not self.name or self.arity <= 0:
            raise ValueError("OperatorSpec 名称与参数个数必须有效")
        if len(self.arg_types) != self.arity:
            raise ValueError(f"{self.name} arg_types 数量必须等于 arity")
        if self.window_arg is not None and not (
            0 <= self.window_arg < self.arity
        ):
            raise ValueError(f"{self.name} window_arg 越界")
        if self.duckdb_support not in {"translate", "fallback_qlib", "reject"}:
            raise ValueError(f"{self.name} duckdb_support 非法")
        if self.complexity_cost <= 0:
            raise ValueError(f"{self.name} complexity_cost 必须为正")


def _s(
    name: str,
    arity: int,
    arg_types: tuple[str, ...],
    *,
    category: str,
    generator_group: Optional[str] = None,
    window_arg: Optional[int] = None,
    allowed_windows: Optional[tuple[int, ...]] = None,
    min_window: Optional[int] = None,
    nan_policy: str = "skip_missing",
    warmup: str = "min_periods_1",
    complexity_cost: float = 1.0,
    qlib_supported: bool = True,
    duckdb_support: str = "fallback_qlib",
    supported: bool = True,
    commutative: bool = False,
) -> OperatorSpec:
    """构造规格的内部简写，避免重复字段噪声。"""
    return OperatorSpec(
        name=name,
        arity=arity,
        arg_types=arg_types,
        category=category,
        generator_group=generator_group,
        window_arg=window_arg,
        allowed_windows=allowed_windows,
        min_window=min_window,
        nan_policy=nan_policy,
        warmup=warmup,
        complexity_cost=complexity_cost,
        qlib_supported=qlib_supported,
        duckdb_support=duckdb_support,
        supported=supported,
        commutative=commutative,
    )


def _build_base_specs() -> tuple[OperatorSpec, ...]:
    """构造内置算子规格；顺序保持既有 grammar 常量语义。"""
    specs: list[OperatorSpec] = []
    roll_meta = {
        "Ref": ("preserve_missing", "shift_requires_min_periods", 1.0, "translate"),
        "Mean": ("skip_missing", "min_periods_1", 2.0, "translate"),
        "Std": ("skip_missing", "min_periods_1", 2.2, "translate"),
        "Sum": ("skip_missing", "min_periods_1", 2.0, "translate"),
        "Max": ("skip_missing", "min_periods_1", 2.0, "translate"),
        "Min": ("skip_missing", "min_periods_1", 2.0, "translate"),
        "Skew": ("skip_missing", "min_periods_1", 3.0, "fallback_qlib"),
        "Kurt": ("skip_missing", "min_periods_1", 3.0, "fallback_qlib"),
        "Rank": ("skip_missing", "min_periods_1", 2.5, "fallback_qlib"),
        "EMA": ("skip_missing", "min_periods_1", 2.2, "fallback_qlib"),
        "Delta": ("skip_missing", "min_periods_1", 1.5, "translate"),
        "WMA": ("skip_missing", "min_periods_1", 2.8, "fallback_qlib"),
        "Med": ("skip_missing", "min_periods_1", 2.5, "fallback_qlib"),
        "Resi": ("skip_missing", "min_valid_2", 3.5, "fallback_qlib"),
        "Rsquare": ("skip_missing", "min_valid_2", 3.5, "fallback_qlib"),
    }
    for name in (
        "Ref", "Mean", "Std", "Sum", "Max", "Min", "Skew", "Kurt", "Rank",
        "EMA", "Delta", "WMA", "Med", "Resi", "Rsquare",
    ):
        nan_policy, warmup, cost, duck = roll_meta[name]
        specs.append(_s(
            name, 2, ("series", "window"),
            category="ts_window", generator_group="ts1",
            window_arg=1, allowed_windows=DEFAULT_WINDOWS,
            min_window=1 if name == "Ref" else None,
            nan_policy=nan_policy, warmup=warmup, complexity_cost=cost,
            duckdb_support=duck,
        ))
    for name in ("IdxMax", "IdxMin"):
        specs.append(_s(
            name, 2, ("series", "window"),
            category="idx_window", generator_group="ts1",
            window_arg=1, allowed_windows=DEFAULT_WINDOWS,
            nan_policy="nan_participates_as_extreme",
            warmup="actual_window_short_ok", complexity_cost=2.5,
            duckdb_support="fallback_qlib",
        ))
    for name in ("Corr", "Cov"):
        specs.append(_s(
            name, 3, ("series", "series", "window"),
            category="pair_window", generator_group="pair",
            window_arg=2, allowed_windows=DEFAULT_WINDOWS,
            complexity_cost=3.0, duckdb_support="fallback_qlib",
        ))
    specs.append(_s(
        "Slope", 2, ("series", "window"),
        category="slope_window", generator_group="slope",
        window_arg=1, allowed_windows=DEFAULT_WINDOWS,
        warmup="min_valid_2", complexity_cost=3.2,
        duckdb_support="fallback_qlib",
    ))
    for name in ("Abs", "Log", "Sign"):
        specs.append(_s(
            name, 1, ("series",),
            category="unary", generator_group="unary",
            nan_policy="preserve_missing", warmup="none",
            complexity_cost=1.0,
            duckdb_support="translate" if name in ("Abs", "Sign") else "fallback_qlib",
        ))
    specs.append(_s(
        "Power", 2, ("series", "series"),
        category="power", generator_group="power",
        nan_policy="preserve_missing", warmup="none",
        complexity_cost=1.5, duckdb_support="fallback_qlib",
    ))
    for name in ("+", "-", "*", "/"):
        specs.append(_s(
            name, 2, ("series", "series"),
            category="arithmetic", generator_group="arith",
            nan_policy="preserve_missing", warmup="none",
            complexity_cost=1.0,
            duckdb_support="translate",
            commutative=name in {"+", "*"},
        ))
    logic_ops = (
        ("If", 3, ("series", "series", "series"), None, False, "cond_nan_true"),
        ("Greater", 2, ("series", "series"), "maxmin", True, "preserve_missing"),
        ("Less", 2, ("series", "series"), "maxmin", True, "preserve_missing"),
        ("Gt", 2, ("series", "series"), "compare", False, "false_on_nan"),
        ("Lt", 2, ("series", "series"), "compare", False, "false_on_nan"),
        ("Ge", 2, ("series", "series"), "compare", False, "false_on_nan"),
        ("Le", 2, ("series", "series"), "compare", False, "false_on_nan"),
        ("And", 2, ("series", "series"), None, True, "false_on_nan"),
        ("Or", 2, ("series", "series"), None, True, "false_on_nan"),
    )
    for name, arity, types_, gen_group, commutative, nan_policy in logic_ops:
        specs.append(_s(
            name, arity, types_,
            category="logic", generator_group=gen_group,
            nan_policy=nan_policy, warmup="none",
            complexity_cost=1.2,
            duckdb_support="fallback_qlib",
            commutative=commutative,
        ))
    specs.append(_s(
        "Eq", 2, ("series", "series"),
        category="compare", nan_policy="false_on_nan", warmup="none",
        qlib_supported=False, duckdb_support="reject", supported=False,
    ))
    specs.append(_s(
        "Quantile", 3, ("series", "window", "window"),
        category="unsupported", nan_policy="skip_missing",
        warmup="min_periods_1", complexity_cost=3.0,
        qlib_supported=False, duckdb_support="reject", supported=False,
    ))
    return tuple(specs)


_BASE_SPECS = _build_base_specs()
_REGISTRY: dict[str, OperatorSpec] = {spec.name: spec for spec in _BASE_SPECS}
_CUSTOM_EVALUATORS: dict[str, Callable[[Any, Any, Any], Any]] = {}


def get_operator_spec(name: str) -> Optional[OperatorSpec]:
    """按名称查询算子规格；未登记返回 None。"""
    return _REGISTRY.get(str(name))


def list_operator_specs() -> tuple[OperatorSpec, ...]:
    """返回当前全部算子规格（含已注册自定义算子）。"""
    return tuple(_REGISTRY.values())


def operator_names(category: Optional[str] = None) -> tuple[str, ...]:
    """按分类列出算子名称，顺序为注册顺序。"""
    specs: Iterable[OperatorSpec] = _REGISTRY.values()
    if category is not None:
        specs = (spec for spec in specs if spec.category == category)
    return tuple(spec.name for spec in specs)


def generator_operators(group: Optional[str] = None) -> tuple[str, ...]:
    """返回生成器可使用算子；按 generator_group 动态过滤。"""
    specs = (
        spec for spec in _REGISTRY.values()
        if spec.supported and spec.generator_group is not None
        and (group is None or spec.generator_group == group)
    )
    return tuple(spec.name for spec in specs)


def commutative_operators() -> tuple[str, ...]:
    """返回声明为交换律的算子名称。"""
    return tuple(spec.name for spec in _REGISTRY.values() if spec.commutative)


def register_operator(
    spec: OperatorSpec,
    *,
    evaluator: Optional[Callable[[Any, Any, Any], Any]] = None,
) -> None:
    """注册自定义算子规格及可选本地求值函数。

    入参:
        spec: 新算子规格；名称不得与内置或已注册算子冲突。
        evaluator: 本地求值函数，签名 (node, panel, memo) -> DataFrame。
    边界:
        注册是进程内状态，测试结束应按名称 unregister。
    异常:
        重复注册抛出 ValueError。
    """
    if not isinstance(spec, OperatorSpec):
        raise TypeError("spec 必须为 OperatorSpec")
    if spec.name in _REGISTRY:
        raise ValueError(f"算子已注册: {spec.name}")
    _REGISTRY[spec.name] = spec
    if evaluator is not None:
        _CUSTOM_EVALUATORS[spec.name] = evaluator


def unregister_operator(name: str) -> None:
    """移除自定义算子；内置算子不可移除。"""
    if name in {spec.name for spec in _BASE_SPECS}:
        raise ValueError(f"内置算子不可移除: {name}")
    _REGISTRY.pop(name, None)
    _CUSTOM_EVALUATORS.pop(name, None)


def get_custom_evaluator(name: str) -> Optional[Callable[[Any, Any, Any], Any]]:
    """取自定义求值器；内置算子返回 None。"""
    return _CUSTOM_EVALUATORS.get(str(name))


def field_spec(meta: Any) -> dict:
    """把 FieldMeta 转为稳定的字段规格字典，保留 PIT 与量纲信息。"""
    return {
        "name": str(getattr(meta, "name", "")),
        "source": str(getattr(meta, "source", "")),
        "freq": str(getattr(meta, "freq", "")),
        "pit_lag": int(getattr(meta, "pit_lag", 0) or 0),
        "dim": str(getattr(meta, "dim", "") or ""),
        "is_categorical": bool(getattr(meta, "is_categorical", False)),
        "available": bool(getattr(meta, "available", True)),
    }

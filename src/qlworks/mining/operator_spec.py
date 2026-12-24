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
        extra_fields: 表达式文本里看不到、但求值必须加载的隐式字段（如 CSNeutral 的 $circ_mv）。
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
    extra_fields: tuple[str, ...] = ()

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
    extra_fields: tuple[str, ...] = (),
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
        extra_fields=extra_fields,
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
            complexity_cost=3.0,
            # Cov 与 pandas rolling.cov(min_periods=1) 逐点一致，可直接编译为 COVAR_SAMP；
            # Corr 还必须复现 qlib"任一侧滚动 std≈0 → NaN"的掩码（atol=2e-5），
            # 那是两层滚动统计，单条 SELECT 表达不了，只能回退 Qlib。
            duckdb_support="translate" if name == "Cov" else "fallback_qlib",
        ))
    specs.append(_s(
        "Slope", 2, ("series", "window"),
        category="slope_window", generator_group="slope",
        window_arg=1, allowed_windows=DEFAULT_WINDOWS,
        warmup="min_valid_2", complexity_cost=3.2,
        duckdb_support="translate",
    ))
    # 通达信/聚宽递归 SMA：Y_t = (m*X_t + (n-m)*Y_{t-1}) / n，用于复现 GTJA 历史资产
    # （如 Alpha174）。递归 IIR 无单条滚动 SQL 等价物且 Qlib 无 SMA 算子，只在原生执行；
    # generator_group=None：仅做定义复现，不放进随机搜索采样池。
    specs.append(_s(
        "Sma", 3, ("series", "window", "window"),
        category="sma_window", generator_group=None,
        window_arg=1, allowed_windows=DEFAULT_WINDOWS, min_window=1,
        nan_policy="carry_last_on_nan", warmup="recursive_iir", complexity_cost=2.5,
        qlib_supported=False, duckdb_support="reject",
    ))
    for name in ("Abs", "Log", "Sign"):
        specs.append(_s(
            name, 1, ("series",),
            category="unary", generator_group="unary",
            nan_policy="preserve_missing", warmup="none",
            complexity_cost=1.0,
            duckdb_support="translate",
        ))
    specs.append(_s(
        "Power", 2, ("series", "series"),
        category="power", generator_group="power",
        nan_policy="preserve_missing", warmup="none",
        complexity_cost=1.5, duckdb_support="translate",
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
        # Greater/Less 是逐元素取大/取小，已按 NaN 传播语义编译为 CASE（见适配器），
        # 其余逻辑算子（If/比较/布尔）DuckDB 无等价标量语义，仍需回退 Qlib。
        duck = "translate" if name in ("Greater", "Less") else "fallback_qlib"
        specs.append(_s(
            name, arity, types_,
            category="logic", generator_group=gen_group,
            nan_policy=nan_policy, warmup="none",
            complexity_cost=1.2,
            duckdb_support=duck,
            commutative=commutative,
        ))
    # ── 安全除法：分母为 0/缺失时输出 NaN，而不是 inf 或 0 ──
    # 与 "/" 分开登记，避免污染 ARITH_OPS 的中缀式规范化与指纹口径。
    specs.append(_s(
        "SafeDiv", 2, ("series", "series"),
        category="arith_func", generator_group="arith_safe",
        nan_policy="denominator_nan", warmup="none",
        complexity_cost=1.2,
        qlib_supported=False, duckdb_support="translate",
    ))
    # ── 截面算子：只在原生后端执行，Qlib 表达式层无法表达（qlib_supported=False）──
    specs.append(_s(
        "CSRank", 1, ("series",),
        category="cross_section", generator_group="cross_section",
        nan_policy="skip_missing", warmup="none",
        complexity_cost=2.5,
        qlib_supported=False, duckdb_support="reject",
    ))
    specs.append(_s(
        "CSZScore", 1, ("series",),
        category="cross_section", generator_group="cross_section",
        nan_policy="skip_missing", warmup="none",
        complexity_cost=2.6,
        qlib_supported=False, duckdb_support="reject",
    ))
    for name, cost in (("CSGroupRank", 2.8), ("CSGroupDemean", 2.8)):
        specs.append(_s(
            name, 2, ("series", "group"),
            category="cross_section", generator_group="cross_section",
            nan_policy="skip_missing", warmup="none",
            complexity_cost=cost,
            qlib_supported=False, duckdb_support="reject",
        ))
    specs.append(_s(
        "Eq", 2, ("series", "series"),
        category="compare", nan_policy="false_on_nan", warmup="none",
        qlib_supported=False, duckdb_support="reject",
    ))
    # Quantile(x, w, q)：滚动分位数，语义与 qlib Quantile 完全一致
    # （rolling(w, min_periods=1).quantile(q)），因此可交给 Qlib 执行。
    specs.append(_s(
        "Quantile", 3, ("series", "window", "const"),
        category="ts_window", generator_group="ts1",
        window_arg=1, allowed_windows=DEFAULT_WINDOWS,
        nan_policy="skip_missing", warmup="min_periods_1", complexity_cost=3.0,
    ))
    # ── 第二批：Alpha101 / GTJA191 常用但此前缺失的算子 ──
    # 全部只在原生后端求值（qlib_supported=False, duckdb_support="reject"）：
    # Qlib 表达式层没有这些算子名，硬翻译会得到"未知算子"或语义漂移；
    # DuckDB 侧要么没有等价窗口函数，要么需要两层滚动统计，单条 SELECT 表达不了。
    # 采样池归属按"是否带来新的横截面排序信息"决定，单调变换与已有算子同序的只做
    # 定义复现、不进随机搜索（否则等于重复消耗算力并放大多重检验基数）。
    specs.append(_s(
        "Sqrt", 1, ("series",),
        category="unary", generator_group="unary",
        nan_policy="preserve_missing", warmup="none",
        complexity_cost=1.1,
        qlib_supported=False, duckdb_support="reject",
    ))
    # SignedPower：Alpha101 的 signed power，sign(x)*|x|^e。e<1 才是压缩尾部、改变排序的
    # 用法；生成器常量集只有 (2,3)，x*|x|^2 与 x 同序，故不入采样池。
    specs.append(_s(
        "SignedPower", 2, ("series", "series"),
        category="power", generator_group=None,
        nan_policy="preserve_missing", warmup="none",
        complexity_cost=1.6,
        qlib_supported=False, duckdb_support="reject",
    ))
    # Not：布尔取反。语义 false_on_nan（NaN 视为假，取反为 1），与 Gt/Lt 的 0/1 输出对齐。
    specs.append(_s(
        "Not", 1, ("series",),
        category="logic", generator_group=None,
        nan_policy="false_on_nan", warmup="none",
        complexity_cost=1.0,
        qlib_supported=False, duckdb_support="reject",
    ))
    # Neq：不等于。与 Eq 同为"仅做定义复现"的两档比较，必须被长窗累加才可入池，
    # 因此归到 compare 分组而不是直接生成。
    specs.append(_s(
        "Neq", 2, ("series", "series"),
        category="compare", generator_group="compare",
        nan_policy="false_on_nan", warmup="none",
        complexity_cost=1.0,
        qlib_supported=False, duckdb_support="reject",
    ))
    # PctChange：x/Ref(x,w)-1，分母缺失或为 0 → NaN。与 Delta 的区别是做了尺度归一，
    # 同一窗口在不同价位股票上可比，属于真正新增的排序信息，进 ts1 采样池。
    specs.append(_s(
        "PctChange", 2, ("series", "window"),
        category="ts_window", generator_group="ts1",
        window_arg=1, allowed_windows=DEFAULT_WINDOWS,
        nan_policy="denominator_nan", warmup="min_periods_1",
        complexity_cost=1.5,
        qlib_supported=False, duckdb_support="reject",
    ))
    # Var：= Std^2（样本方差，ddof=1）。与 Std 完全同序，只做定义复现，不入采样池。
    specs.append(_s(
        "Var", 2, ("series", "window"),
        category="ts_window", generator_group=None,
        window_arg=1, allowed_windows=DEFAULT_WINDOWS,
        nan_policy="skip_missing", warmup="min_periods_1",
        complexity_cost=2.2,
        qlib_supported=False, duckdb_support="reject",
    ))
    # DecayLinear：线性衰减加权均值，权重 (w-k) 归一到有效样本权重和。
    # 与 Mean 相比对近端更敏感，属于新增排序信息，进 ts1 采样池。
    specs.append(_s(
        "DecayLinear", 2, ("series", "window"),
        category="ts_window", generator_group="ts1",
        window_arg=1, allowed_windows=DEFAULT_WINDOWS,
        nan_policy="skip_missing", warmup="min_periods_1",
        complexity_cost=2.6,
        qlib_supported=False, duckdb_support="reject",
    ))
    # CountIf：窗口内满足非零条件的个数。第一个参数必须是比较算子（布尔序列），
    # 否则计数恒为窗口长度、毫无信息，由 grammar 校验层强制；不进随机采样池
    # （生成器无法保证第一个参数是布尔结构）。
    specs.append(_s(
        "CountIf", 2, ("series", "window"),
        category="ts_window", generator_group=None,
        window_arg=1, allowed_windows=DEFAULT_WINDOWS,
        nan_policy="skip_missing", warmup="min_periods_1",
        complexity_cost=1.8,
        qlib_supported=False, duckdb_support="reject",
    ))
    # Beta：Beta(x, y, w) = Cov(x, y, w) / Var(y, w)，衡量 x 对 y 的滚动暴露。
    # 与 Corr 的区别是不做尺度归一，量纲有意义，属于新增信息，进 pair 采样池。
    specs.append(_s(
        "Beta", 3, ("series", "series", "window"),
        category="pair_window", generator_group="pair",
        window_arg=2, allowed_windows=DEFAULT_WINDOWS,
        nan_policy="denominator_nan", warmup="min_valid_2",
        complexity_cost=3.2,
        qlib_supported=False, duckdb_support="reject",
    ))
    # CSDemean：截面去均值（不加分组），与 CSRank/CSZScore 同族。
    # 与 CSZScore 的区别是不做尺度归一，保留原始量纲的单位信息。
    specs.append(_s(
        "CSDemean", 1, ("series",),
        category="cross_section", generator_group="cross_section",
        nan_policy="skip_missing", warmup="none",
        complexity_cost=2.5,
        qlib_supported=False, duckdb_support="reject",
    ))
    # CSNeutral：行业中性 + 规模中性（等价 Barra/Axioma 的 factor neutralization）。
    # 语义：先按行业把 x 与 log(流通市值) 各自组内去均值，再对去均值后的市值做一次
    # 横截面回归取残差（FWL 两步），把"行业暴露 + 规模暴露"能解释的部分扣掉。
    # 隐式字段 $circ_mv 不在表达式文本里，靠 extra_fields 让数据加载与预热把它带上。
    specs.append(_s(
        "CSNeutral", 2, ("series", "group"),
        category="cross_section", generator_group="cross_section",
        nan_policy="skip_missing", warmup="none",
        complexity_cost=3.4,
        qlib_supported=False, duckdb_support="reject",
        extra_fields=("$circ_mv",),
    ))

    # ── 第三批：P0/P1 缺口补齐（2026-12-24）──
    # P0 六件套：Product / Mad / ZScore / TsScale / CSScale / CSGroupZScore / CSWinsorize
    # 采样池归属仍按"是否带来新的横截面排序信息"：
    #   进池：Product、Mad、TsScale、Quantile（新变换）
    #   不进池：ZScore、AvgDiff（等价于 x-Mean(x) 再除/减，现有算子已可达，进池只放大基数）
    #            CSWinsorize、CSGroupBackfill、TsBackfill（数据修复/预处理，不做信号）
    #            SumIf、Sequence、Hump、Eq（需布尔前置或交易层平滑，生成器无法保证结构）

    # Product：窗口内连乘。价格类连乘无经济含义，主要用途是比率序列的复合增长。
    specs.append(_s(
        "Product", 2, ("series", "window"),
        category="ts_window", generator_group="ts1",
        window_arg=1, allowed_windows=DEFAULT_WINDOWS,
        nan_policy="skip_missing", warmup="min_periods_1",
        complexity_cost=2.8,
        qlib_supported=False, duckdb_support="reject",
    ))
    # Mad：滚动平均绝对偏差 mean(|x - Mean(x,w)|)，与 qlib Mad 逐点一致（可交 Qlib）。
    # 与 Std 的差别是 L1 而非 L2 离散度，对极端值不敏感，属真正的新信息。
    specs.append(_s(
        "Mad", 2, ("series", "window"),
        category="ts_window", generator_group="ts1",
        window_arg=1, allowed_windows=DEFAULT_WINDOWS,
        nan_policy="skip_missing", warmup="min_periods_1",
        complexity_cost=2.6,
        duckdb_support="fallback_qlib",
    ))
    # ZScore：(x - Mean(x,w)) / Std(x,w)，ddof=1；Std=0 → NaN。
    specs.append(_s(
        "ZScore", 2, ("series", "window"),
        category="ts_window", generator_group=None,
        window_arg=1, allowed_windows=DEFAULT_WINDOWS,
        nan_policy="skip_missing", warmup="min_periods_1",
        complexity_cost=2.6,
        qlib_supported=False, duckdb_support="reject",
    ))
    # TsScale：窗口 min-max 归一 (x-Min)/(Max-Min) ∈ [0,1]，等价 WorldQuant ts_scale。
    # 位置型指标，与 Rank 的区别是保留窗口内的相对幅度。
    specs.append(_s(
        "TsScale", 2, ("series", "window"),
        category="ts_window", generator_group="ts1",
        window_arg=1, allowed_windows=DEFAULT_WINDOWS,
        nan_policy="skip_missing", warmup="min_periods_1",
        complexity_cost=2.4,
        qlib_supported=False, duckdb_support="reject",
    ))
    # Quantile 已在上面按 qlib 语义登记；此处补 AvgDiff（P1）。
    # AvgDiff：x - Mean(x,w)，偏离度。等价现有 Mean 与减法组合，只做定义复现。
    specs.append(_s(
        "AvgDiff", 2, ("series", "window"),
        category="ts_window", generator_group=None,
        window_arg=1, allowed_windows=DEFAULT_WINDOWS,
        nan_policy="skip_missing", warmup="min_periods_1",
        complexity_cost=1.8,
        qlib_supported=False, duckdb_support="reject",
    ))
    # SumIf(cond, x, w)：窗口内条件成立时对 x 求和。首参必须是比较/逻辑算子，
    # 否则与 Sum 完全等价（校验层强制）。
    specs.append(_s(
        "SumIf", 3, ("series", "series", "window"),
        category="ts_window", generator_group=None,
        window_arg=2, allowed_windows=DEFAULT_WINDOWS,
        nan_policy="skip_missing", warmup="min_periods_1",
        complexity_cost=2.2,
        qlib_supported=False, duckdb_support="reject",
    ))
    # Sequence(cond, w)：条件连续成立的天数（上限 w）。比 CountIf（累计天数）更
    # 能表达"信号是否持续"，首参同样必须是布尔结构。
    specs.append(_s(
        "Sequence", 2, ("series", "window"),
        category="ts_window", generator_group=None,
        window_arg=1, allowed_windows=DEFAULT_WINDOWS,
        nan_policy="skip_missing", warmup="min_periods_1",
        complexity_cost=2.0,
        qlib_supported=False, duckdb_support="reject",
    ))
    # TsBackfill：用窗口内最近一个有效值回填缺失（WQ ts_backfill 的受限版）。
    # 属数据修复，不产生新排序信息，不进采样池。
    specs.append(_s(
        "TsBackfill", 2, ("series", "window"),
        category="ts_window", generator_group=None,
        window_arg=1, allowed_windows=DEFAULT_WINDOWS,
        nan_policy="fill_with_previous", warmup="min_periods_1",
        complexity_cost=1.6,
        qlib_supported=False, duckdb_support="reject",
    ))
    # Hump(x, th)：变化幅度小于 th*|前值| 时沿用上一保留值，抑噪降换手。
    # 属交易层平滑，语义不是"截面排序信号"，不进采样池。
    specs.append(_s(
        "Hump", 2, ("series", "const"),
        category="transform", generator_group=None,
        nan_policy="preserve_missing", warmup="none",
        complexity_cost=1.5,
        qlib_supported=False, duckdb_support="reject",
    ))
    # CSScale：截面归一 x / sum|x|，等价 WQ scale。影响组合权重语义，进截面池。
    specs.append(_s(
        "CSScale", 1, ("series",),
        category="cross_section", generator_group="cross_section",
        nan_policy="skip_missing", warmup="none",
        complexity_cost=2.5,
        qlib_supported=False, duckdb_support="reject",
    ))
    # CSGroupZScore：行业组内 zscore（ddof=1）。与 CSGroupRank 的区别是保留幅度。
    specs.append(_s(
        "CSGroupZScore", 2, ("series", "group"),
        category="cross_section", generator_group="cross_section",
        nan_policy="skip_missing", warmup="none",
        complexity_cost=2.8,
        qlib_supported=False, duckdb_support="reject",
    ))
    # CSMedian：截面中位数中心化 x - Median(x)。抗极值优于 CSDemean（均值版）。
    specs.append(_s(
        "CSMedian", 1, ("series",),
        category="cross_section", generator_group="cross_section",
        nan_policy="skip_missing", warmup="none",
        complexity_cost=2.5,
        qlib_supported=False, duckdb_support="reject",
    ))
    # CSGroupBackfill：组内缺失用当日该组中位数回填，属覆盖率修复，不进池。
    specs.append(_s(
        "CSGroupBackfill", 2, ("series", "group"),
        category="cross_section", generator_group=None,
        nan_policy="fill_with_group_median", warmup="none",
        complexity_cost=2.6,
        qlib_supported=False, duckdb_support="reject",
    ))
    # CSWinsorize(x, n)：截面缩尾，clip 到 median ± n * 1.4826 * MAD（σ 一致口径）。
    # 预处理类算子，只在显式表达式里用，不进随机池。
    specs.append(_s(
        "CSWinsorize", 2, ("series", "const"),
        category="cross_section", generator_group=None,
        nan_policy="skip_missing", warmup="none",
        complexity_cost=2.4,
        qlib_supported=False, duckdb_support="reject",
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

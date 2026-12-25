"""grammar.py — 因子表达式语法层（AST / 白名单 / 校验 / 指纹 / 本地求值）。

[定位]
    自动化因子挖掘的第一道闸门。所有候选表达式必须依次通过：
    解析 → 校验 → 指纹去重 → 本地求值，才允许写入试次账本（ledger）。

[能力]
    parse(expr)             qlib 表达式子集 → AST
    validate(node)          → 违规项列表（空列表 = 通过）
    to_qlib(node)           → 规范化 qlib 字符串（派生产物，非权威定义）
    node_to_dict/from_dict  → AST 序列化（权威定义，写入资产 ast 字段）
    longest_back_rolling    → 最长回看交易日数（等价 qlib get_longest_back_rolling）
    fingerprint(node)       → 16 位十六进制规范指纹（账本唯一键）
    complexity(node)        → (深度, 节点数)
    evaluate(node, panel)   → 宽表 DataFrame（index=datetime, columns=instrument）

[边界与约定]
    1) 仅支持 OPS 白名单内的算子，表外算子一律判违规。
    2) Ref 偏移必须是非负整数常量。负偏移会读未来，只允许出现在标签表达式，
       因子体里出现即拒绝（这是自动挖掘最容易批量制造假 alpha 的地方）。
    3) 行业编码字段（is_categorical=True，如 $sw_l1）不得出现在算术/逻辑节点。
    4) 滚动算子口径与 qlib 一致：允许不完整窗口（min_periods=1，NaN 视为缺失跳过），
   Std 为样本标准差（ddof=1）；Greater/Less 在 qlib 中是取大/取小，布尔比较用 Gt/Lt/Ge/Le。
       Delta 为 feature - feature.shift(N)；
       WMA 按窗口权重 1..len(x) 归一化后取 np.nanmean(w * x)（不按有效值重归一化）；
       Med 为滚动中位数；Resi/Rsquare 对齐 qlib 的滚动回归残差/R²（R² 在滚动标准差≈0 时置 NaN）。
    5) 求值结束后统一把 inf 置为 NaN（除零、零取对数），避免污染 IC。
    6) P0 已覆盖 Rank/IdxMax/IdxMin/Delta/WMA/Med/Resi/Rsquare 等时序算子；
       Quantile 等后续批次算子在校验阶段标记为 unsupported，生成器不会选中。

[注意]
    qlib 的 Rank 是"时序滚动 rank"，不是截面 rank。截面变换有两条路：
    向量化后置处理（lite_eval 的 winsorize/rank/zscore），或本语言的截面算子
    （CSRank/CSZScore/CSGroupRank/CSGroupDemean）。后者只在原生后端执行，
    Qlib 表达式层没有对应语义，适配器会显式拒绝而不是悄悄降级。
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import OrderedDict
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from qlworks.mining import operator_spec as OS

# 表达式语言语义版本：算子集合或求值口径发生不兼容变化时必须递增版本，
# 试次账本据此生成新的实验身份，避免跨版本复用同名指纹的评估结论。
GRAMMAR_VERSION = "factor_dsl_v1"

# AST 序列化 schema 版本：Node → dict 的键名或层级变更时递增。
# 资产里的 ast 快照带该版本，读取方据此判断能否直接反序列化。
AST_SCHEMA_VERSION = "factor_ast_v1"

# ───────────────────────────── 算子白名单（单源自 OperatorSpec） ─────────────────────────────

# 以下公开常量保留既有导入兼容，实际内容全部由 operator_spec 生成，禁止再手写第二份名单。
TS_WINDOW_OPS = OS.operator_names("ts_window")
IDX_OPS = OS.operator_names("idx_window")
TS_PAIR_OPS = OS.operator_names("pair_window")
TS_SLOPE_OPS = OS.operator_names("slope_window")
UNARY_OPS = OS.operator_names("unary")
POWER_OPS = OS.operator_names("power")
LOGIC_ARITY = {
    spec.name: spec.arity
    for spec in OS.list_operator_specs()
    if spec.category == "logic"
}
ARITH_OPS = OS.operator_names("arithmetic")
# [取值过少修复 2026-12-16] 布尔比较算子：输出只有 {0,1} 两档，单调变换不会增加档位数。
# 实测本批 40 条中含比较算子的 12 条 12 条全被"取值过少(nunique<50)"拒掉（100% 死亡率），
# 占整批算力的 30%。唯一有价值的写法是被长窗累加连续化（如 Sum(Ge(...), 60) 得到 61 档）。
COMPARE_OPS = ("Gt", "Ge", "Lt", "Le", "Eq", "Neq")
# 截面算子：按"同一交易日、不同标的"聚合，只在原生后端求值。
# 不进 ARITH_OPS / 生成器默认分组，保证既有搜索空间与统计口径不被改写。
CROSS_SECTION_OPS = OS.operator_names("cross_section")
# 需要"分组字段"（行业编码）作为第二个参数的截面算子。
GROUP_OPS = tuple(
    spec.name for spec in OS.list_operator_specs()
    if spec.category == "cross_section" and "group" in spec.arg_types
)
# 安全除法：分母为 0 或缺失时返回 NaN，语义在原生与 SQL 后端一致。
SAFE_DIV = "SafeDiv"
# 能把布尔序列累加成连续值的算子；窗口需够长，否则档位数仍是窗口长度量级。
# CountIf 本质是"条件计数"，0~w 的连续档位与 Sum 等价，必须一起放行，
# 否则 CountIf(Gt(...), 60) 会被"取值过少"门直接误杀。
_ACCUMULATE_OPS = ("Sum", "Mean", "EMA", "CountIf", "SumIf", "Sequence")
# 布尔比较被累加所需的最短窗口：窗口 w 给出约 w+1 个档位。
_COMPARE_ACCUM_MIN_WINDOW = 60
# 已注册但未启用算子（仅 Quantile；Eq 保持历史未启用状态）。
UNSUPPORTED_OPS = tuple(
    spec.name for spec in OS.list_operator_specs()
    if not spec.supported and spec.category == "unsupported"
)

COMMUTATIVE_OPS = OS.commutative_operators()

# 结构上限（超过即判违规，防止表达式爆炸导致求值成本失控）
# MAX_DEPTH=5：取 4 时 `Std(收益率, 20)` 这类 5 层结构直接被挡，导致挖出来全是浅结构。
# 真正的爆炸护栏是 MAX_NODES=12（节点数比深度更能约束求值成本）。
MAX_DEPTH = 5
MAX_NODES = 12

# 默认窗口集（交易日）
DEFAULT_WINDOWS = OS.DEFAULT_WINDOWS

# 季频字段允许的最长时序窗口（交易日）。一个季度约 60 个交易日，
# 超过这个长度后窗口内有效财务观测仍不足 3 个，Std/Corr/Slope 测的是前向填充痕迹。
_QUARTERLY_MAX_WINDOW = 60

# [覆盖率修复 2026-12-16] 可为负的字段：财务报表与增长率类字段常态为负（亏损、负增长），
# 净流入类资金字段也是双向的。Log 作用其上会让整个负值段变成 NaN。
_SIGNED_FIELDS = frozenset({
    "$roe", "$roa", "$netprofit_margin", "$eps", "$ocfps",
    "$netprofit_yoy", "$dt_netprofit_yoy", "$basic_eps_yoy", "$tr_yoy",
    "$money_flow",
})

# [覆盖率修复 2026-12-16] Log 定义域要求严格正数，这些算子的输出可能取 0 或负值。
# 2026-12-24 追加第二批算子：Var/CountIf 恒非负且可取 0；PctChange/CSDemean/Beta/
# SignedPower 有符号，直接取对数会把负半段整段打成 NaN。
_LOG_DOMAIN_BAD_OPS = frozenset({
    "Slope", "Sign", "Rank", "Std", "Corr",
    "Var", "CountIf", "PctChange", "CSDemean", "CSNeutral", "CSRank", "CSZScore", "Beta",
    "SignedPower",
    # 第三批（2026-12-24）：输出可正可负或可取 0，Log 直接作用属定义域不成立。
    # Product/Mad 作用在恒正量纲上时取对数才有意义，但算子本身不保证符号。
    "Product", "Mad", "ZScore", "TsScale", "AvgDiff", "SumIf", "Sequence",
    "CSScale", "CSGroupZScore", "CSMedian", "CSWinsorize",
    # 2026-12-25：规模中性残差可正可负，且可取 0。
    "CSSizeNeutral",
})


# ───────────────────────────── 字段注册表 ─────────────────────────────

_DEFAULT_FIELDS = [
    # name, categorical, available, unit, desc, dim
    ("$open", False, True, "元", "复权开盘价", "price"),
    ("$high", False, True, "元", "复权最高价", "price"),
    ("$low", False, True, "元", "复权最低价", "price"),
    ("$close", False, True, "元", "复权收盘价", "price"),
    ("$volume", False, True, "股", "成交量", "volume"),
    ("$amount", False, True, "元", "成交额", "money"),
    ("$circ_mv", False, True, "元", "流通市值", "size"),
    ("$total_mv", False, True, "元", "总市值", "size"),
    ("$sw_l1", True, True, "编码", "申万一级行业编码（仅可分组）", ""),
    ("$sw_l2", True, True, "编码", "申万二级行业编码（仅可分组）", ""),
    ("$sw_l3", True, True, "编码", "申万三级行业编码（仅可分组）", ""),
    # ── 财务字段（2026-12-14 由 ClickHouse financial_indicators 按 ann_date
    #    PIT 物化为 qlib bin；仅 12 个在源表中真实存在的字段）──
    ("$roe", False, True, "%", "净资产收益率", "ratio"),
    ("$roa", False, True, "%", "总资产收益率", "ratio"),
    ("$grossprofit_margin", False, True, "%", "毛利率", "ratio"),
    ("$netprofit_margin", False, True, "%", "净利率", "ratio"),
    ("$debt_to_assets", False, True, "%", "资产负债率", "ratio"),
    ("$current_ratio", False, True, "倍", "流动比率", "ratio"),
    ("$eps", False, True, "元", "每股收益", "per_share"),
    ("$ocfps", False, True, "元", "每股经营现金流", "per_share"),
    ("$netprofit_yoy", False, True, "%", "净利润同比", "ratio"),
    ("$dt_netprofit_yoy", False, True, "%", "扣非净利润同比", "ratio"),
    ("$basic_eps_yoy", False, True, "%", "基本每股收益同比", "ratio"),
    ("$tr_yoy", False, True, "%", "营业收入同比", "ratio"),
]


@dataclass(frozen=True)
class FieldMeta:
    """字段元信息。categorical 字段只能进分组，不能进算术。

    dim 是"量纲维度"，用于拦截量纲混杂的垃圾表达式（如 价格 − 成交额）：
        price 元/股 · money 元（成交额）· size 元（市值）· volume 股
        count 户/股数 · per_share 元/股（EPS）· ratio 无量纲 · const 常量
    """

    name: str
    source: str = "qlib"
    is_categorical: bool = False
    available: bool = True
    freq: str = "d"
    pit_lag: int = 0
    unit: str = ""
    desc: str = ""
    dim: str = ""

    def to_dict(self) -> dict:
        """返回字段规格字典，保留 source/freq/pit_lag/dim 等 PIT 元信息。"""
        return OS.field_spec(self)


def default_registry() -> Dict[str, FieldMeta]:
    """内置注册表：仅当前已物化进 qlib features 的 11 个字段。"""
    reg: Dict[str, FieldMeta] = {}
    for name, cat, avail, unit, desc, dim in _DEFAULT_FIELDS:
        reg[name] = FieldMeta(name=name, is_categorical=cat, available=avail,
                              unit=unit, desc=desc, dim=dim)
    return reg


def load_registry(path: Optional[str] = None) -> Dict[str, FieldMeta]:
    """从 factor_data/field_registry.yaml 读取字段注册表。

    入参:
        path: YAML 路径；None 时按项目根定位。
    出参:
        {字段名: FieldMeta}。文件缺失或解析失败时回退内置 11 字段，
        保证 grammar 在没有注册表的情况下仍可工作（不阻断 P0 闭环）。

    说明:
        结果带 lru_cache（按路径缓存），枚举几十万条表达式时不会反复读盘。
    """
    if path is None:
        path = str(Path(__file__).resolve().parents[3] / "factor_data" / "field_registry.yaml")
    return dict(_load_registry_cached(str(path)))


@lru_cache(maxsize=4)
def _load_registry_cached(path_str: str) -> Dict[str, FieldMeta]:
    p = Path(path_str)
    if not p.exists():
        return default_registry()
    try:
        import yaml

        raw = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        reg: Dict[str, FieldMeta] = {}
        for item in raw.get("fields", []):
            name = str(item.get("name", "")).strip()
            if not name:
                continue
            if not name.startswith("$"):
                name = "$" + name
            reg[name] = FieldMeta(
                name=name,
                source=str(item.get("source", "qlib")),
                is_categorical=bool(item.get("is_categorical", False)),
                available=bool(item.get("available", True)),
                freq=str(item.get("freq", "d")),
                pit_lag=int(item.get("pit_lag", 0) or 0),
                unit=str(item.get("unit", "")),
                desc=str(item.get("desc", "")),
                dim=str(item.get("dim", "") or ""),
            )
        return reg or default_registry()
    except Exception:
        return default_registry()


def numeric_fields(registry: Optional[Dict[str, FieldMeta]] = None) -> List[str]:
    """可用且非类别的字段（生成器可选的算术原子）。"""
    reg = registry or load_registry()
    return sorted(n for n, m in reg.items() if m.available and not m.is_categorical)


# ───────────────────────────── AST ─────────────────────────────


@dataclass(frozen=True)
class Node:
    """表达式节点。

    三种形态互斥：
        字段节点   field 非空
        常量节点   const 非空
        运算节点   op 非空，args 为其子节点
    """

    op: str = ""
    args: Tuple["Node", ...] = ()
    field: str = ""
    const: Optional[float] = None

    # 便于生成器与调试的短表示
    def __str__(self) -> str:  # pragma: no cover - 仅调试用
        return to_qlib(self)


def const_node(v: float) -> Node:
    return Node(op="", args=(), field="", const=float(v))


def field_node(name: str) -> Node:
    return Node(op="", args=(), field=name, const=None)


def op_node(op: str, *args: Node) -> Node:
    return Node(op=op, args=tuple(args), field="", const=None)


# ───────────────────────────── AST 序列化（资产一等公民） ─────────────────────────────


def node_to_dict(node: Node) -> dict:
    """把 AST 节点序列化为可 JSON/YAML 存储的字典。

    入参:
        node: 任意 AST 节点。
    出参:
        字段节点 {"field": "$close"}；常量 {"const": 20.0}；
        运算 {"op": "Mean", "args": [...]}。
    边界:
        常量保留 float 原值（整数常量也写成 float），反序列化后逐位相等。
    注意:
        这是因子的权威定义格式；qlib 表达式文本只是可再生的派生产物。
    """
    if node.field:
        return {"field": node.field}
    if node.const is not None:
        return {"const": float(node.const)}
    return {"op": node.op, "args": [node_to_dict(a) for a in node.args]}


def node_from_dict(payload: Dict[str, object]) -> Node:
    """把 node_to_dict 的产物还原为 AST。

    入参:
        payload: 单节点字典（不支持顶层列表）。
    出参:
        Node。
    异常:
        ValueError：缺少 field/const/op 或 args 结构非法时抛出。
    注意:
        反序列化后必须能用同一 fingerprint 命中账本；调用方应做往返校验。
    """
    if not isinstance(payload, dict):
        raise ValueError("AST 节点必须是字典")
    if "field" in payload:
        return field_node(str(payload["field"]))
    if "const" in payload:
        return const_node(float(payload["const"]))
    op = str(payload.get("op") or "")
    args = payload.get("args")
    if not op or not isinstance(args, list):
        raise ValueError(f"AST 运算节点非法: {payload!r}")
    return op_node(op, *(node_from_dict(a) for a in args))


def ast_payload(node: Node, *, fingerprint_value: str = "") -> dict:
    """构造资产用的 AST 载荷：schema 版本 + 语言版本 + 节点 + 指纹。

    入参:
        node: 因子 AST。
        fingerprint_value: 已算好的指纹；留空则现算。
    出参:
        {"schema", "grammar_version", "ast", "fingerprint", "canonical"}。
    注意:
        canonical 与 fingerprint 一并存，便于迁移期校验"文本 ↔ AST"是否漂移；
        schema 版本变化时读取方应走迁移而不是直接覆盖。
    """
    return {
        "schema": AST_SCHEMA_VERSION,
        "grammar_version": GRAMMAR_VERSION,
        "ast": node_to_dict(node),
        "fingerprint": fingerprint_value or fingerprint(node),
        "canonical": _canon(node),
    }


def ast_from_payload(payload: Dict[str, object]) -> Node:
    """从 ast_payload 产物还原 AST，并校验 schema 版本。

    入参:
        payload: 含 schema / ast 的字典。
    出参:
        Node。
    异常:
        ValueError：schema 版本不匹配或结构与文本不一致时抛出。
    """
    if not isinstance(payload, dict):
        raise ValueError("AST 载荷必须是字典")
    schema = str(payload.get("schema") or "")
    if schema and schema != AST_SCHEMA_VERSION:
        raise ValueError(
            f"AST schema 版本不匹配: {schema} != {AST_SCHEMA_VERSION}"
        )
    node = node_from_dict(payload.get("ast") or {})
    expect = str(payload.get("canonical") or "")
    if expect and _canon(node) != expect:
        raise ValueError("AST 载荷与 canonical 不一致，拒绝静默使用")
    return node


def ast_from_json(raw) -> Node:
    """从 ast_json 文本或字典还原 AST，兼容包装载荷与历史裸节点两种格式。

    入参:
        raw: JSON 字符串或已解析的 dict。
    出参:
        还原后的 AST Node（走 ast_from_payload 时带 canonical 一致性校验）。
    异常:
        ValueError: 非 JSON 对象、缺少必要字段或 schema/canonical 校验失败。
    注意:
        仅做只读解析，供 factor_store / promote_pending / 迁移脚本统一调用。
    """
    payload = json.loads(raw) if isinstance(raw, str) else raw
    if not isinstance(payload, dict):
        raise ValueError("ast_json 必须是 JSON 对象")
    if isinstance(payload.get("ast"), dict):
        return ast_from_payload(payload)
    return node_from_dict(payload)


# ───────────────────────────── 解析器 ─────────────────────────────

_TOKEN_RE = re.compile(
    r"\s*(\$\w+|(?:\d+\.\d+|\d+)(?:[eE][+-]?\d+)?|>=|<=|>|<|[A-Za-z_]\w*|[(),+\-*/])"
)


class ParseError(ValueError):
    """表达式无法解析。"""


def _tokenize(expr: str) -> List[str]:
    tokens: List[str] = []
    pos = 0
    while pos < len(expr):
        m = _TOKEN_RE.match(expr, pos)
        if not m:
            if expr[pos:].strip() == "":
                break
            raise ParseError(f"无法识别的字符: {expr[pos:pos + 10]!r}")
        tokens.append(m.group(1))
        pos = m.end()
    return tokens


FUNC_ALIASES = {
    "Add": "+", "Sub": "-", "Mul": "*", "Div": "/",
    # 第二批算子的常见异名（Alpha101 / GTJA / 通达信写法差异）统一折叠到唯一算子名，
    # 保证指纹与资产反查不会因为别名不同被当成两个因子。
    "Variance": "Var", "PctChg": "PctChange", "Return": "PctChange",
    "Count": "CountIf", "DecayLinear": "DecayLinear",
    "SIGNEDPOWER": "SignedPower",
    # [2026-12-25] 行业中性 vs 行业+规模联合：WQ 的 indneutralize、GTJA 的
    # IndNeutralize 语义都是"纯行业中性"（组内去均值），此前折叠到 CSNeutral
    # （含规模回归）属静默异义，现统一折叠到 CSGroupDemean，数值逐点等价。
    "IndNeutral": "CSGroupDemean", "IndNeutralize": "CSGroupDemean",
    "CSIndNeutral": "CSGroupDemean", "CSGroupNeutral": "CSGroupDemean",
    "GroupNeutralize": "CSGroupDemean",
    # 规模中性折叠到显式口径算子 CSSizeNeutral（第二个参数自己写市值字段）。
    "SizeNeutral": "CSSizeNeutral", "SizeNeutralize": "CSSizeNeutral",
    "CSNeutralSize": "CSSizeNeutral",
    # [2026-12-26] 研报/通达信历史写法的时序算子异名：语义与权威算子逐点等价，
    # 只做名字折叠，不改任何计算口径。
    #   Ts_Max/Ts_Min/Ts_Rank = qlib 滚动 Max/Min/Rank（窗口内百分位名次）
    #   MA(X,N)               = 通达信算术均值，等价 Mean
    #   SMEAN(X,N,M)          = 递归 SMA，等价 Sma（GTJA Alpha22 等原式用法）
    # 刻意不收 HIGHDAY/LOWDAY（IdxMax/IdxMin 返回"距窗口起点位置+1"，
    # 而研报 HIGHDAY 是"距今天数"，两者差一个反向，直接折叠会静默改变语义）
    # 也不收 SUMAC/REGBETA（前者无累加算子、后者原式缺窗口参数）。
    "Ts_Max": "Max", "Ts_Min": "Min", "Ts_Rank": "Rank",
    "MA": "Mean", "SMEAN": "Sma",
    # 刻意不收 PROD：研报 PROD(X,N) 是"窗口内连乘"，与既有乘算族 Product 无窗口语义不同，
    # 折叠会让 arity 直接错位；需要时另立滚动乘积算子。
    # 刻意不再收录 "Neutralize"：行业/规模/联合三种语义都可能，静默选一个就是
    # 猜口径；留给校验层报"未登记算子"，让调用方写清 CSGroupDemean 或 CSSizeNeutral。
}


def _canonical_op_names() -> Dict[str, str]:
    """构造"小写名 → 权威算子名"的折叠表，供解析器做大小写无关归一。

    入参: 无。
    出参: 字典；键为规范名与别名的小写形式，值为 OperatorSpec 登记名或中缀运算符。
    说明: 只折叠到已登记算子，避免把拼错的算子名悄悄映射成别的算子。
          刻意不做缓存：register_operator/unregister_operator 会改变登记表，
          缓存会导致同一进程内别名解析结果不一致。
    """
    table: Dict[str, str] = {}
    for spec in OS.list_operator_specs():
        table.setdefault(spec.name.lower(), spec.name)
    for alias, target in FUNC_ALIASES.items():
        canonical = target if target in {"+", "-", "*", "/"} else table.get(target.lower(), target)
        table[alias.lower()] = canonical
    return table


def canonical_op_name(name: str) -> str:
    """把表达式里的算子名折叠到权威名（大小写不敏感，别名归一）。

    入参: name 为解析出的标识符。
    出参: 已登记算子名、中缀运算符，或原样返回（未登记时交由校验层报错）。
    """
    if name in FUNC_ALIASES:
        return FUNC_ALIASES[name]
    return _canonical_op_names().get(name.lower(), name)


class _Parser:
    def __init__(self, tokens: Sequence[str]):
        self.toks = list(tokens)
        self.i = 0

    def peek(self) -> str:
        return self.toks[self.i] if self.i < len(self.toks) else ""

    def take(self, expect: Optional[str] = None) -> str:
        tok = self.peek()
        if expect is not None and tok != expect:
            raise ParseError(f"期望 {expect!r}，实际 {tok!r}")
        self.i += 1
        return tok

    def parse(self) -> Node:
        node = self.expr()
        if self.i != len(self.toks):
            raise ParseError(f"多余内容: {self.toks[self.i:]!r}")
        return node

    def expr(self) -> Node:  # 比较层（优先级低于加减乘除，高于括号/逗号边界）
        node = self._add_sub()
        cmp_map = {">": "Gt", "<": "Lt", ">=": "Ge", "<=": "Le"}
        while self.peek() in cmp_map:
            op = cmp_map[self.take()]
            node = op_node(op, node, self._add_sub())
        return node

    def _add_sub(self) -> Node:  # 加减
        node = self.term()
        while self.peek() in ("+", "-"):
            op = self.take()
            node = op_node(op, node, self.term())
        return node

    def term(self) -> Node:  # 乘除
        node = self.unary()
        while self.peek() in ("*", "/"):
            op = self.take()
            node = op_node(op, node, self.unary())
        return node

    def unary(self) -> Node:
        if self.peek() == "-":
            self.take()
            inner = self.unary()
            # 负数字面量直接折叠为负常数，避免 Ref($close,-1) 变成窗口参数为 (-1*1) 的运算节点；
            # 非常量（如 -Mean(...)）仍展开为 (-1)*x 保持原语义。
            if inner.const is not None:
                return const_node(-float(inner.const))
            return op_node("*", const_node(-1.0), inner)
        if self.peek() == "+":
            self.take()
            return self.unary()
        return self.atom()

    def atom(self) -> Node:
        tok = self.peek()
        if tok == "(":
            self.take("(")
            node = self.expr()
            self.take(")")
            return node
        if tok.startswith("$"):
            self.take()
            return field_node(tok)
        if re.fullmatch(r"(?:\d+\.\d+|\d+)(?:[eE][+-]?\d+)?", tok or ""):
            self.take()
            return const_node(float(tok))
        if re.fullmatch(r"[A-Za-z_]\w*", tok or ""):
            name = self.take()
            if self.peek() != "(":
                raise ParseError(f"未知标识符: {name}")
            self.take("(")
            args: List[Node] = []
            if self.peek() != ")":
                args.append(self.expr())
                while self.peek() == ",":
                    self.take(",")
                    args.append(self.expr())
            self.take(")")
            # 算子别名/大小写归一化到权威名（Sub/Add/Mul/Div → -/+/ * //，
            # decaylinear/SIGNEDPOWER 等 → DecayLinear/SignedPower），
            # 防止解析出 OperatorSpec 未登记的 op 导致 validate 拒绝、native 求值抛错。
            name = canonical_op_name(name)
            return op_node(name, *args)
        raise ParseError(f"无法解析的记号: {tok!r}")


@lru_cache(maxsize=8192)
def parse(expr: str) -> Node:
    """把 qlib 表达式字符串解析为 AST。

    入参:
        expr: 例如 ``Corr($close, $volume, 20)``
    出参:
        Node
    异常:
        ParseError：语法错误时抛出。
    注意:
        结果带 lru_cache（Node 为 frozen dataclass，可安全共享）；
        枚举/复活路径会重复解析同一表达式，缓存后省掉重复分词。
    """
    if not expr or not expr.strip():
        raise ParseError("空表达式")
    return _Parser(_tokenize(expr)).parse()


# ───────────────────────────── 校验 ─────────────────────────────


def _is_int_const(node: Node) -> Optional[int]:
    if node.const is not None and float(node.const).is_integer():
        return int(node.const)
    return None


def _dim_mul(a: str, b: str) -> str:
    """乘法的量纲推导；返回 "" 表示量纲混杂（应拒绝）。"""
    if a == "const":
        return b
    if b == "const":
        return a
    if a in ("", "ratio"):
        return b
    if b in ("", "ratio"):
        return a
    pair = tuple(sorted((a, b)))
    if pair == ("price", "volume"):
        return "money"
    if pair == ("count", "price"):
        return "money"
    if pair == ("per_share", "price"):
        return "ratio"      # 价格 / 每股收益 → 估值倍数
    return ""               # 其余 level×level 一律视为量纲混杂


def _dim_div(a: str, b: str) -> str:
    """除法的量纲推导；返回 "" 表示无法解释（由校验层拒绝）。

    [变更 2026-12-15 P0-3] 此前末尾无条件 `return "ratio"`，等于给任意组合
    （如 毛利率/股价、负债率/成交额）都发通行证，是"量纲门形同虚设"的根源。
    现改为：只有明确登记的有意义比值才给出量纲，其余返回 "" 交给 _validate 拒绝。
    """
    if b == "const":
        return a
    if a == "const":
        return "ratio"
    if b in ("", "ratio"):
        return a
    if a == b:
        return "ratio"
    pair = (a, b)
    if pair == ("money", "volume"):
        return "price"      # 成交额/成交量 → 均价
    if pair == ("money", "price"):
        return "volume"     # 成交额/价格 → 股数
    if pair == ("size", "price"):
        return "count"      # 市值/价格 → 股本
    if pair == ("size", "volume"):
        return "price"      # 市值/成交量 → 单位股价格
    if pair == ("price", "per_share"):
        return "ratio"      # 价格/每股收益 → PE 类估值倍数
    if pair == ("per_share", "price"):
        return "ratio"      # 每股收益/价格 → 盈利收益率
    if pair == ("money", "size"):
        return "ratio"      # 成交额/市值 → 换手率
    if pair == ("size", "money"):
        return "ratio"      # 市值/成交额 → 换手率倒数
    if pair == ("count", "size"):
        return "per_share"
    return ""               # 无法解释的组合一律拒绝


def _dim_of(node: "Node", registry: Dict[str, FieldMeta]) -> str:
    """推导节点的量纲。"" 表示未知（不参与校验）。"""
    if node.field:
        meta = registry.get(node.field)
        return meta.dim if meta else ""
    if node.const is not None:
        return "const"
    op, args = node.op, node.args
    if op in ("PctChange", "Var"):
        # PctChange 是相对变化（无量纲）；Var 输出量纲平方，与既有量纲体系不可相加，
        # 统一按 ratio 处理避免"方差 − 价格"这类式子绕过量纲校验。
        return "ratio"
    if op == "CountIf":
        return "count"      # 输出"窗口内条件成立天数"，与输入量纲无关
    if op == "Sequence":
        return "count"      # 输出"条件连续成立天数"，同理与输入量纲无关
    if op in ("Product", "ZScore", "TsScale", "CSScale", "CSGroupZScore"):
        # Product 是连乘（量纲被指数化，无法与既有量纲体系相加）；
        # ZScore/TsScale/CSScale/CSGroupZScore 都是归一化后的无量纲量。
        return "ratio"
    if op == "SumIf":
        # 条件求和的量纲由被加权的序列（第二参数）决定，第一参数是布尔条件
        return _dim_of(args[1], registry) if len(args) > 1 else ""
    if op in TS_WINDOW_OPS or op in TS_SLOPE_OPS or op == "Abs":
        if op in ("Rank", "Rsquare"):
            return "ratio"  # 时序排名/R² 为无量纲比例，不透传输入量纲
        return _dim_of(args[0], registry) if args else ""
    if op in IDX_OPS:
        return "count"      # 输出"距极值天数"，与输入量纲无关
    if op in ("Corr", "Cov", "Skew", "Kurt", "Sign", "Log", "Power",
              "Gt", "Lt", "Ge", "Le", "Eq", "And", "Or", "Not", "Neq", "SignedPower"):
        return "ratio"
    if op == "If":
        da = _dim_of(args[1], registry)
        db = _dim_of(args[2], registry)
        return da if da == db else "ratio"
    if op in ("Greater", "Less"):
        da = _dim_of(args[0], registry)
        db = _dim_of(args[1], registry)
        if da == "const":
            return db
        if db == "const":
            return da
        return da if da == db else ""
    if op == "+" or op == "-":
        da, db = _dim_of(args[0], registry), _dim_of(args[1], registry)
        if da == "const":
            return db
        if db == "const":
            return da
        return da if da == db else ""
    if op == "*":
        return _dim_mul(_dim_of(args[0], registry), _dim_of(args[1], registry))
    if op in ("/", SAFE_DIV):
        return _dim_div(_dim_of(args[0], registry), _dim_of(args[1], registry))
    if op in CROSS_SECTION_OPS:
        # 截面排名/标准化/分组去均值都输出无量纲比例，不透传输入量纲；
        # CSDemean / CSNeutral / CSMedian / CSWinsorize / CSGroupBackfill 保留原始
        # 量纲（去中心化、缩尾、回填都不改变单位），单独处理。
        if op in ("CSDemean", "CSNeutral", "CSMedian", "CSWinsorize", "CSGroupBackfill"):
            return _dim_of(args[0], registry) if args else ""
        return "ratio"
    if op == "Hump":
        # 平滑保持原值，量纲与输入一致
        return _dim_of(args[0], registry) if args else ""
    return ""


_LEVEL_DIMS = ("price", "money", "size", "volume", "count", "per_share")

# 输出仍是 level 量纲但可能取负的算子：对它们用 Abs/Sign 是合语义的（偏离量/差分）。
_SIGNED_LEVEL_OPS = frozenset({
    "Delta", "AvgDiff", "Resi", "Slope", "Product", "-",
    "CSDemean", "CSNeutral", "CSMedian", "CSWinsorize",
})

# 季频财务字段的公告滞后（自然日）：取 120 天保守估计，覆盖年报最晚 4/30 披露。
_QUARTERLY_PIT_LAG_DAYS = 120


def longest_back_rolling(node: Node) -> int:
    """推断表达式需要的历史交易日窗口（等价 qlib 的 get_longest_back_rolling）。

    入参:
        node: 因子 AST（不允许含未来引用，校验层已拦截负偏移）。
    出参:
        需要的最大回看交易日数（非负整数）。纯字段/常量返回 0。
    说明:
        规则：窗口算子为"子节点回看 + (w-1)"；Ref(k>0) 为"子节点 + k"；
        Ref(k<0) 只读未来，不增加回看；截面算子不加时间维度；
        其余算子取子节点最大值。
    注意:
        与旧实现 `max(常量)` 的差别：Mean(Mean($x,20),20) 需要 39 天而非 20 天。
        该值用于数据预热与"窗口是否可满足"的可行性判断。
    """
    if node.field or node.const is not None:
        return 0
    op = node.op
    back = [longest_back_rolling(a) for a in node.args]
    # 兼容 Qlib 单参 Rank(x) 等可选窗口写法：参数不足时不额外增加窗口回看，
    # 但子节点自身的回看必须保留（否则含单参 Rank 的表达式会直接 IndexError）。
    if op in TS_WINDOW_OPS:
        # SumIf 的窗口在第三位（cond, x, w），其余时序算子窗口都在第二位
        win_pos = 2 if op == "SumIf" else 1
        win = _is_int_const(node.args[win_pos]) if len(node.args) > win_pos else None
        if len(node.args) <= win_pos:
            return max(back) if back else 0
        if win is None:
            # 非常量窗口（理论上校验层会拒绝）按子节点回看返回，避免凭空放大
            return (back[0] if back else 0) if op != "SumIf" else (max(back[:2]) if len(back) >= 2 else 0)
        if op == "Ref":
            return back[0] + max(int(win), 0) if back else max(int(win), 0)
        if op == "PctChange":
            # PctChange 用 shift(w) 对齐 t-w 时点（不是 w-1），回看比通用窗口多 1 天
            return back[0] + max(int(win), 0) if back else max(int(win), 0)
        base = max(back[:2]) if (op == "SumIf" and len(back) >= 2) else (back[0] if back else 0)
        return base + max(int(win) - 1, 0)
    if op in IDX_OPS:
        win = _is_int_const(node.args[1]) if len(node.args) > 1 else None
        base = back[0] if back else 0
        return base + (max(int(win) - 1, 0) if win is not None else 0)
    if op in TS_SLOPE_OPS:
        win = _is_int_const(node.args[1]) if len(node.args) > 1 else None
        base = back[0] if back else 0
        return base + (max(int(win) - 1, 0) if win is not None else 0)
    if op == "Sma":
        # 递推 IIR 无严格有限截断：预热按 3*n 估计。
        # 注意残余权重上界为 (1-m/n)^(3n)，最差（m/n→0 极限，如 n=20,m=1）约 4.6%~5%，
        # 调用方若对初始种子残差敏感（要求 <1%），需自行放大预热余量（如约 4.5*n）。
        win = _is_int_const(node.args[1]) if len(node.args) > 1 else None
        base = back[0] if back else 0
        return base + (3 * int(win) if win is not None else 0)
    if op in TS_PAIR_OPS:
        win = _is_int_const(node.args[2]) if len(node.args) > 2 else None
        base = max(back[:2]) if len(back) >= 2 else 0
        return base + (max(int(win) - 1, 0) if win is not None else 0)
    return max(back) if back else 0


def back_rolling_days(node: Node, registry: Optional[Dict[str, FieldMeta]] = None) -> int:
    """把交易日回看换算为自然日预热长度，并叠加季频字段的公告滞后。

    入参:
        node: 因子 AST。
        registry: 字段注册表；None 时读取默认注册表。
    出参:
        自然日数。含季频字段时额外加 _QUARTERLY_PIT_LAG_DAYS。
    说明:
        交易日 → 自然日按 1.5 倍保守折算（一年约 244 交易日 / 365 自然日）。
    """
    reg = registry if registry is not None else load_registry()
    days = int(math.ceil(longest_back_rolling(node) * 1.5))
    has_quarter = any(
        getattr(reg.get(f), "freq", "") == "q" for f in fields_of(node)
    )
    if has_quarter:
        days += _QUARTERLY_PIT_LAG_DAYS
    return days


_SAMPLED_GENERATOR_GROUPS = frozenset({
    "ts1", "pair", "slope", "unary", "power", "compare", "maxmin", "arith", "arith_safe",
})


def search_space_version(windows: Optional[Sequence[int]] = None,
                         max_depth: Optional[int] = None,
                         max_nodes: Optional[int] = None,
                         enable_cross_section: bool = False,
                         fields: Optional[Sequence[str]] = None,
                         require_ops: Sequence[str] = ()) -> str:
    """搜索空间版本：一次"假设检验族"的身份标识。

    入参:
        windows/max_depth/max_nodes: 生成器实际使用的空间参数；None 取模块默认值。
        enable_cross_section: 是否把截面算子纳入采样（会实质扩大假设空间）。
        fields: 生成器实际使用的字段池；None 取默认数值字段池。
        require_ops: 生成器强制包含的算子过滤条件（如 risk 定向的 ("Std","Corr")）。
    出参:
        12 位十六进制摘要。
    口径:
        只对"会改变假设空间大小"的要素取摘要：grammar 版本、AST schema、
        当前模式下**可被生成器采样的**算子集合及窗口约束、窗口集合、深度/节点上限、
        截面开关、字段池与必含算子约束。
    边界:
        不可采样算子（如仅解析兼容用的 Sma、未开启截面时的 CS 算子）不进入摘要，
        避免"加了不可采样算子却把同一假设空间切开成两个族"。后端能力标签亦不进入摘要。
    注意:
        多重检验基数按本摘要分组，见 Ledger.multiplicity_by_search_space。
    """
    field_pool = sorted(str(f) for f in (fields if fields is not None else numeric_fields()))
    payload = {
        "grammar_version": GRAMMAR_VERSION,
        "ast_schema": AST_SCHEMA_VERSION,
        "windows": sorted(int(w) for w in (windows if windows is not None else DEFAULT_WINDOWS)),
        "max_depth": int(max_depth if max_depth is not None else MAX_DEPTH),
        "max_nodes": int(max_nodes if max_nodes is not None else MAX_NODES),
        "cross_section": bool(enable_cross_section),
        "fields": field_pool,
        "require_ops": sorted(str(op) for op in (require_ops or ())),
        "operators": sorted(
            (
                spec.name, int(spec.arity), spec.category,
                tuple(spec.allowed_windows or ()), spec.min_window,
            )
            for spec in OS.list_operator_specs()
            if spec.supported and (
                spec.generator_group in _SAMPLED_GENERATOR_GROUPS
                or (enable_cross_section and spec.generator_group == "cross_section")
            )
        ),
    }
    text = json.dumps(payload, ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:12]


def _validate(node: Node, errs: List[str], registry: Dict[str, FieldMeta],
              arith_ctx: bool) -> None:
    """递归校验。arith_ctx 标记当前是否位于算术/逻辑子树内。"""
    if node.field:
        meta = registry.get(node.field)
        if meta is None:
            errs.append(f"未登记字段: {node.field}")
        elif not meta.available:
            errs.append(f"字段未物化（请先同步到 qlib features）: {node.field}")
        elif meta.is_categorical and arith_ctx:
            errs.append(f"类别字段不得参与算术/逻辑: {node.field}")
        return

    if node.const is not None:
        if not math.isfinite(float(node.const)):
            errs.append("常量必须有限")
        return

    op = node.op
    if not op:
        errs.append("空运算节点")
        return

    spec = OS.get_operator_spec(op)
    if spec is None:
        errs.append(f"未登记算子: {op}")
        return
    if not spec.supported:
        errs.append(f"P0 未实现算子: {op}")
        return
    if len(node.args) != spec.arity:
        errs.append(f"{op} 需要 {spec.arity} 个参数，实际 {len(node.args)}")
        return

    # 窗口/偏移参数必须是整数常量；允许集合与语义由 OperatorSpec 统一提供。
    if spec.window_arg is not None:
        win = _is_int_const(node.args[spec.window_arg])
        if win is None:
            errs.append(f"{op} 的窗口必须是整数常量")
        elif spec.min_window is not None and win < spec.min_window:
            label = "Ref 偏移" if op == "Ref" else f"{op} 窗口"
            errs.append(
                f"{label}必须 >={spec.min_window}，实际 {win}"
            )
        elif spec.allowed_windows is not None and win not in spec.allowed_windows:
            errs.append(f"{op} 窗口 {win} 不在允许集合 {list(spec.allowed_windows)}")

    # ── Sma 平滑系数 m：必须为 ≥1 的整数常量，且不超过窗口 n（m/n ∈ (0,1]）──
    if op == "Sma" and len(node.args) >= 3:
        n_win, m_win = _is_int_const(node.args[1]), _is_int_const(node.args[2])
        if m_win is None or m_win < 1 or (n_win is not None and m_win > n_win):
            errs.append(f"Sma 平滑参数 M 须满足 1 <= M <= N，实际 M={m_win}, N={n_win}")

    # ── CSSizeNeutral 的市值参数：必须是市值字段，不能传任意序列 ──
    if op == "CSSizeNeutral" and len(node.args) == 2:
        size_arg = node.args[1]
        if not size_arg.field or size_arg.field not in SIZE_FIELDS:
            errs.append(
                "CSSizeNeutral 第二个参数必须是市值字段"
                f"（{'/'.join(SIZE_FIELDS)}），实际 "
                f"{size_arg.field or '非字段表达式'}"
            )

    # 常量除以零
    if op == "/" and node.args[1].const == 0:
        errs.append("除数为常量 0")

    # ── 安全除法：分母为常量 0 时与 "/" 同样拒绝；语义上输出 NaN 而非 inf ──
    if op == SAFE_DIV:
        den = node.args[1]
        if den.const is not None and float(den.const) == 0.0:
            errs.append("SafeDiv 分母为常量 0（结果恒 NaN，无信息）")

    # ── CountIf / SumIf / Sequence：首个参数必须是布尔结构（比较/逻辑算子）──
    #    对连续序列计数"非零"几乎恒等于窗口长度（除极少数恰好取 0 的日子），
    #    输出的横截面几乎无差异，实测会直接撞上"取值过少"淘汰门；SumIf 同理，
    #    条件恒真时退化成 Sum。Sequence 则退化成"恒等于窗口上限"的常数。
    if op in ("CountIf", "SumIf", "Sequence"):
        head = node.args[0]
        allowed_bool = tuple(COMPARE_OPS) + ("And", "Or", "Not")
        if not (head.op and head.op in allowed_bool):
            errs.append(
                f"{op} 的第一个参数必须是比较/逻辑算子（如 Gt(...)），"
                f"实际是 {head.op or head.field}；否则计数/求和恒等于窗口统计，无信息")

    # ── 第三批算子的数值参数约束 ──
    if op == "Quantile":
        # 分位点必须落在 (0,1) 开区间：0/1 端点退化为 Min/Max，中间值才有新信息
        q = node.args[2].const if len(node.args) > 2 else None
        if q is None or not (0.0 < float(q) < 1.0):
            errs.append(f"Quantile 的分位点必须在 (0,1) 开区间，实际 {q}")
    if op == "Hump":
        th = node.args[1].const if len(node.args) > 1 else None
        if th is None or not (0.0 < float(th) <= 1.0):
            errs.append(f"Hump 的阈值必须在 (0,1]，实际 {th}")
    if op == "CSWinsorize":
        n = node.args[1].const if len(node.args) > 1 else None
        if n is None or not (1.0 <= float(n) <= 10.0):
            errs.append(
                f"CSWinsorize 的截断倍数必须在 [1,10]（median ± n·1.4826·MAD），实际 {n}")

    # ── 截面算子：只看同一交易日的横截面，必须作用在数值列上 ──
    if op in CROSS_SECTION_OPS:
        head = node.args[0]
        if head.field:
            meta = registry.get(head.field)
            if meta is not None and meta.is_categorical:
                errs.append(f"{op} 不能作用在类别字段 {head.field} 上")
        if op in GROUP_OPS:
            gnode = node.args[1]
            if not gnode.field:
                errs.append(f"{op} 的第二个参数必须是分组字段（如 $sw_l1）")
            else:
                gmeta = registry.get(gnode.field)
                if gmeta is None:
                    errs.append(f"未登记分组字段: {gnode.field}")
                elif not gmeta.is_categorical:
                    errs.append(
                        f"{op} 的分组字段必须是类别字段（is_categorical=True）: {gnode.field}"
                    )
        # CSNeutral 把市值对"行业哑变量 + log 市值"回归取残差：若输入本身就是市值的
        # 变换，残差恒为 0（数值上只剩浮点噪声），生成器误采样会白白消耗试次预算。
        if op == "CSNeutral" and is_size_only(node.args[0]):
            errs.append(
                "CSNeutral 的输入是市值的纯变换，规模中性化后残差恒为 0（退化信号）；"
                "改中性化基本面或量价信号，如 CSNeutral($roe, $sw_l1)"
            )
        # 规模中性同理：输入若是市值自身的纯变换，对 ln(市值) 回归后残差恒为 0。
        if op == "CSSizeNeutral" and is_size_only(node.args[0]):
            errs.append(
                "CSSizeNeutral 的输入是市值的纯变换，规模中性化后残差恒为 0（退化信号）；"
                "改中性化基本面或量价信号，如 CSSizeNeutral($roe, $circ_mv)"
            )

    # ── 量纲与退化检查：拦截"价格−成交额"这类量纲混杂、以及 a+a / a−a / a×a 退化结构 ──
    if op in ARITH_OPS:
        a_str, b_str = to_qlib(node.args[0]), to_qlib(node.args[1])
        if op in ("+", "-", "*") and a_str == b_str:
            errs.append(f"{op} 两侧表达式相同（退化结构）")
        da, db = _dim_of(node.args[0], registry), _dim_of(node.args[1], registry)
        if op in ("+", "-"):
            if da and db and "const" not in (da, db) and da != db:
                errs.append(f"{op} 两侧量纲不一致: {da} vs {db}")
        elif op == "*":
            if da and db and _dim_mul(da, db) == "":
                errs.append(f"* 量纲混杂（level×level）: {da} × {db}")
        elif op == "/":
            # [P0-3] 除法此前完全不做量纲校验，`比率/股价` 这类无经济含义的式子可长驱直入
            if da and db and _dim_div(da, db) == "":
                errs.append(f"/ 量纲不可解释: {da} / {db}")

    # ── [覆盖率修复 2026-12-16] Corr 不得直接对未日频化的季频字段取相关 ──
    #    前向填充后季频序列在 5~60 日窗口内几乎恒定 → std≈0 → 相关系数全 NaN。
    #    实测（近 2000 条试次）：Corr+季频 278 条，覆盖率中位 0.474，65.1% 被覆盖率门淘汰；
    #    同库 Corr 不含季频 63 条，中位 0.999，仅 12.7% 淘汰——差 5 倍，是最大单一损耗源。
    #    允许的写法：Corr(Std($roe,20), $close, 10)（内层已输出逐日序列）、
    #               Corr($roe, $close, 10) ✗（原始季频）
    if op == "Corr":
        qf = set()
        for a in node.args[:-1]:
            qf |= _raw_quarterly_fields(a, registry)
        if qf:
            errs.append(
                f"Corr 不得直接对季频字段取相关（窗口内近乎恒定，std≈0 → 全 NaN）："
                f"字段 {sorted(qf)}；先用时序算子日频化，如 Std($roe, 20)")

    # ── [覆盖率修复 2026-12-16] Log 不得作用在可为负的字段上 ──
    #    负值段全部产出 NaN。实测 Log 直接吃季频字段 83 条，覆盖率中位 0.833，57% 被淘汰。
    #    财务报表类字段常态为负（亏损、负增长），这类表达式在语法层就该拦掉。
    if op == "Log":
        bad = [a.field for a in node.args
               if a.field and a.field in _SIGNED_FIELDS]
        if bad:
            errs.append(
                f"Log 不得作用在可为负的字段 {bad}（负值段全为 NaN）；"
                f"改用 Rank({bad[0]}, 20) 或 Abs 后再取对数")
        # 统计量类算子输出可正可负或可取 0（Slope 有符号、Sign 取 -1/0/1、
        # Rank 可取 0、Std/Corr 可取 0），Log 作用其上会产生 -inf 或 NaN。
        # 实测：Log(Slope(Min($current_ratio,20),10)) 覆盖率仅 0.060。
        bad_op = [a.op for a in node.args if a.op in _LOG_DOMAIN_BAD_OPS]
        if bad_op:
            errs.append(
                f"Log 的参数是 {bad_op[0]}（输出可正可负或可取 0），定义域不成立；"
                f"先加 Abs 或改作用在恒正量纲上")

    # ── [P0-3] 算子嵌套退化：Log(Log(x)) 这类式子只压缩噪声，没有经济含义 ──
    if op == "Log" and node.args and node.args[0].op == "Log":
        errs.append("Log 不得嵌套：Log 输出已无量纲，二次对数无可解释含义")

    # ── [P0-3] Abs/Sign 作用在恒非负算子上是无操作（Rank∈[0,1]、Std≥0、Abs 幂等）──
    if op in ("Sign", "Abs") and node.args:
        inner = node.args[0].op
        if op == "Abs" and inner in ("Rank", "Std", "Abs", "Var", "CountIf"):
            errs.append(f"Abs 作用于 {inner} 输出（恒非负）无信息，仅放大噪声")
        elif op == "Sign" and inner in ("Rank", "Std", "Var", "CountIf"):
            errs.append(f"Sign 作用于 {inner} 输出（恒非负）结果恒为 1")

    # ── [P0-3] 季频字段的时序窗口上限：前向填充后日频序列只有约 4 个不同值/年，
    #    用 120/250 日窗口直接做 Std/Mean/Corr 统计，测的是填充痕迹而非财务变化 ──
    #    只检查"尚未被时序算子日频化"的季频字段：Mean(Corr(季频,日频,5),120) 的内层
    #    Corr 已输出日频序列，外层 120 日平滑是有意义的，不能因为嵌套里有季频字段就误杀。
    if op in TS_WINDOW_OPS or op in TS_PAIR_OPS or op in TS_SLOPE_OPS:
        win = _is_int_const(node.args[-1])
        if win is not None and win > _QUARTERLY_MAX_WINDOW:
            qf = set()
            for a in node.args[:-1]:
                qf |= _raw_quarterly_fields(a, registry)
            if qf:
                errs.append(
                    f"{op} 对季频字段用 {win} 日窗口超上限 {_QUARTERLY_MAX_WINDOW}"
                    f"（前向填充后年度仅约 4 个有效观测），字段: {sorted(qf)}")

    # Sign/Abs 作用在恒正量（价格/成交额/市值/成交量/户数）上没有信息，只放大噪声。
    # 但"量纲是 price 却可能取负"的算子要先放行：Delta/AvgDiff/Resi/Slope/CSDemean…
    # 输出仍是 price 单位的偏离量，Abs/Sign 正是 Alpha101 里最常用的合语义写法
    # （如 Abs(Delta($close,5))），不能按"恒正量纲"一刀切。
    if op in ("Sign", "Abs"):
        da = _dim_of(node.args[0], registry)
        if da in _LEVEL_DIMS and not (node.args[0].op and
                                      node.args[0].op in _SIGNED_LEVEL_OPS):
            errs.append(f"{op} 作用在恒正量纲 {da} 上无语义（结果恒为 1 或恒等）")

    # 子节点：算术/比较/幂运算内部视为算术上下文
    child_arith = arith_ctx or op in ARITH_OPS or op == "Power" or op in LOGIC_ARITY
    for idx, child in enumerate(node.args):
        # 分组参数是"轴"而非数值：即便外层是算术，也不能按算术上下文校验
        if op in GROUP_OPS and idx == 1:
            _validate(child, errs, registry, False)
        else:
            _validate(child, errs, registry, child_arith)


def complexity(node: Node) -> Tuple[int, int]:
    """返回 (最大深度, 节点总数)。叶子节点深度记为 1。"""
    if not node.args:
        return 1, 1
    depths, total = [], 1
    for child in node.args:
        d, n = complexity(child)
        depths.append(d)
        total += n
    return 1 + max(depths), total


def count_fields(node: Node) -> int:
    """表达式中字段节点出现次数（用于判断是否为常量表达式）。"""
    if node.field:
        return 1
    return sum(count_fields(c) for c in node.args)


SIZE_FIELDS = ("$circ_mv", "$total_mv")


def fields_of(node: Node) -> set:
    """表达式中出现过的全部字段名集合（用于结构性判定与数据加载）。

    入参:
        node: 因子 AST。
    出参:
        字段名集合，包含表达式文本里出现字段与算子声明的隐式字段
        （如 CSNeutral 需要的 ``$circ_mv``，它不在文本里但必须一起加载）。
    注意:
        隐式字段只来自 OperatorSpec.extra_fields，不在 grammar 里再写第二份名单；
        漏掉的话生产取数不会拉市值，CSNeutral 会在求值时直接报缺字段。
    """
    if node.field:
        return {node.field}
    out = set()
    if node.op:
        spec = OS.get_operator_spec(node.op)
        if spec is not None and spec.extra_fields:
            out |= set(spec.extra_fields)
    for c in node.args:
        out |= fields_of(c)
    return out


def _raw_quarterly_fields(node: Node, registry: Dict[str, FieldMeta]) -> set:
    """收集"尚未被时序算子日频化"的季频字段。

    遇到时序算子（Mean/Std/Corr/Slope 等）即停止下探：它的输出已经是逐日序列，
    外层再做长窗口平滑是有意义的。这样既能拦住 `Mean($tr_yoy, 120)`（直接对季频字段取长窗），
    又不会误杀 `Mean(Corr($grossprofit_margin, $total_mv, 5), 120)`。
    """
    if node.field:
        meta = registry.get(node.field)
        return {node.field} if (meta is not None and meta.freq == "q") else set()
    if node.op in TS_WINDOW_OPS or node.op in TS_PAIR_OPS or node.op in TS_SLOPE_OPS:
        return set()
    out: set = set()
    for c in node.args:
        out |= _raw_quarterly_fields(c, registry)
    return out


def _check_compare_discreteness(node: Node, errs: List[str],
                                in_long_accum: bool = False) -> None:
    """布尔比较算子必须被足够长的累加窗口连续化，否则横截面档位不足。

    入参:
        node: 待检查子树
        errs: 违规项收集列表（原地追加）
        in_long_accum: 当前是否已处于 Sum/Mean/EMA 且窗口 ≥ 阈值的位置
    规则:
        Gt/Ge/Lt/Le/Eq 输出只有 {0,1} 两档。Rank/Log/Abs/算术这类单调或线性变换
        都不增加档位数，最终在 800 只股票的横截面上大量并列，既无法分层回测，
        也不足以支撑 IC 排序。实测近一批 40 条里含此四类的 12 条，12 条全部被
        "取值过少(nunique<50)"淘汰——这占用了三成算力却必然打空。
    例外:
        Sum/Mean/EMA(布尔序列, 窗口 ≥ 60) 会把 0/1 累加成 0~w 的连续档位，放行。
    """
    if node.op in COMPARE_OPS and not in_long_accum:
        errs.append(
            f"{node.op} 输出只有 0/1 两档，横截面档位不足（实测 100% 被取值过少淘汰）；"
            f"改写为 Sum({node.op}(...), {_COMPARE_ACCUM_MIN_WINDOW}) 这类长窗累加"
            f"（窗口 ≥ {_COMPARE_ACCUM_MIN_WINDOW} 日）后再排序")

    child_long = in_long_accum
    if node.op in _ACCUMULATE_OPS and node.args:
        win = _is_int_const(node.args[-1])
        if win is not None and win >= _COMPARE_ACCUM_MIN_WINDOW:
            child_long = True
    # CountIf/SumIf/Sequence 的首参是被"消费掉"的布尔条件，不会把 0/1 直接送到
    # 横截面排序上，因此不受"必须长窗累加"约束（否则 CountIf(Gt(...), 5) 会被
    # 与"裸 Gt"相同的理由误杀）。
    cond_consumers = ("CountIf", "SumIf", "Sequence")
    for i, c in enumerate(node.args):
        if node.op in cond_consumers and i == 0:
            _check_compare_discreteness(c, errs, True)
        else:
            _check_compare_discreteness(c, errs, child_long)


def is_size_only(node: Node) -> bool:
    """判断表达式是否只是市值的变换：所有叶子字段都落在市值字段集合内。

    用途: 拦住 `Rank($total_mv, 20)`、`Mean($circ_mv, 5)` 这类"披着算子外衣的市值因子"。
    它们与市值的横截面 R² 可能很低（因为先做了时间序列变换），但经济含义仍是规模暴露，
    对多因子组合没有增量信息。与 size_r2 数值门互补：这条管"本质是不是市值"，
    size_r2 管"统计上被市值解释了多少"。
    """
    fs = fields_of(node)
    return bool(fs) and fs <= set(SIZE_FIELDS)


def validate(node: Node, registry: Optional[Dict[str, FieldMeta]] = None) -> List[str]:
    """校验 AST 是否符合白名单与结构约束。

    出参:
        违规项列表；空列表表示通过。
    """
    reg = registry or load_registry()
    errs: List[str] = []
    _validate(node, errs, reg, arith_ctx=False)
    depth, nodes = complexity(node)
    if depth > MAX_DEPTH:
        errs.append(f"深度 {depth} 超过上限 {MAX_DEPTH}")
    if nodes > MAX_NODES:
        errs.append(f"节点数 {nodes} 超过上限 {MAX_NODES}")
    if count_fields(node) == 0:
        errs.append("常量表达式（不含任何字段）")
    _check_compare_discreteness(node, errs)
    return errs


# ───────────────────────────── 规范化与指纹 ─────────────────────────────


def _fmt_num(v: float) -> str:
    if float(v).is_integer():
        return str(int(v))
    return format(float(v), ".10g")


def _canon(node: Node) -> str:
    """规范化字符串：去掉多余括号、交换律排序、常量归一。"""
    if node.field:
        return node.field
    if node.const is not None:
        return _fmt_num(node.const)
    op = node.op
    parts = [_canon(c) for c in node.args]
    if op in ARITH_OPS:
        if op in COMMUTATIVE_OPS:
            parts = sorted(parts)
        return f"({parts[0]} {op} {parts[1]})"
    if op in COMMUTATIVE_OPS:
        parts = sorted(parts)
    return f"{op}({','.join(parts)})"


def fingerprint(node: Node) -> str:
    """规范指纹（16 位十六进制），用作试次账本的唯一键。"""
    return hashlib.sha1(_canon(node).encode("utf-8")).hexdigest()[:16]


def to_qlib(node: Node) -> str:
    """编译为 qlib 表达式字符串（写入因子库 YAML 的 expression.qlib）。"""
    if node.field:
        return node.field
    if node.const is not None:
        return _fmt_num(node.const)
    parts = [to_qlib(c) for c in node.args]
    if node.op in ARITH_OPS:
        return f"({parts[0]} {node.op} {parts[1]})"
    return f"{node.op}({', '.join(parts)})"


# ───────────────────────────── 本地求值 ─────────────────────────────

Panel = Dict[str, pd.DataFrame]  # 字段 → 宽表 (index=datetime, columns=instrument)


def _rolling_cumsum(a: np.ndarray, w: int) -> np.ndarray:
    """沿时间轴的滚动求和（满窗），返回同形状数组，前 w-1 行为 NaN。"""
    t, n = a.shape
    c = np.cumsum(np.vstack([np.zeros((1, n)), a]), axis=0)
    out = np.full((t, n), np.nan, dtype=float)
    if t >= w:
        out[w - 1:] = c[w:] - c[:-w]
    return out


def _stable_std_window(values: np.ndarray) -> float:
    """单窗口两遍法样本标准差，避免大偏移与极端值离窗时的相减误差。"""
    vals = np.asarray(values, dtype=float)
    vals = vals[np.isfinite(vals)]
    if vals.size < 2:
        return float("nan")
    mean = float(vals.mean())
    diff = vals - mean
    return float(np.sqrt(np.sum(diff * diff) / (vals.size - 1)))


def _rolling_std_stable(x: pd.DataFrame, w: int) -> pd.DataFrame:
    """与 pandas 同口径的滚动样本标准差，对高风险列使用两遍法稳定计算。

    入参:
        x: 宽表 (index=datetime, columns=instrument)。
        w: 滚动窗口长度。
    出参:
        同形状 DataFrame，min_periods=1，ddof=1。
    边界:
        常数列/有效样本 <2 返回 NaN；普通价格列走 pandas 快路径，
        大偏移或出现极端离群值的列逐窗中心化计算，避免累计和相消。
    异常:
        输入非 DataFrame 时由调用方保证，不在此吞错。
    注意:
        仅对检测到数值风险列启用逐窗算法，保持常规生产面板吞吐。
    """
    fast = x.rolling(w, min_periods=1).std(ddof=1)
    risky_cols = []
    for col in x.columns:
        vals = x[col].to_numpy(dtype=float)
        finite = vals[np.isfinite(vals)]
        if finite.size < 2:
            continue
        center = float(np.median(finite))
        mad = float(np.median(np.abs(finite - center)))
        max_abs = float(np.max(np.abs(finite)))
        scale = max(mad, 1e-12)
        if abs(center) > 1e4 * scale or max_abs > 1e4 * max(abs(center), scale):
            risky_cols.append(col)
    if not risky_cols:
        return fast
    out = fast.copy()
    for col in risky_cols:
        out[col] = x[col].rolling(w, min_periods=1).apply(
            _stable_std_window, raw=True
        )
    return out


def _rolling_idx_extreme(x: pd.DataFrame, w: int, is_max: bool = True) -> pd.DataFrame:
    """滚动极值位置：窗口内最大值/最小值的位置，从 1 起（min_periods=1）。

    [功能] 与 qlib 0.9.7 完全一致：
          qlib `IdxMax._load_internal` = `series.rolling(w, min_periods=1).apply(lambda a: a.argmax() + 1, raw=True)`
          （IdxMin 用 argmin），注意 qlib 未剔除 NaN，而是直接 numpy argmax/argmin：
          NaN 在两者中都按“最值”参与比较，窗口内存在 NaN 时返回**首个 NaN 的位置 +1**；
          窗口内全 NaN（有效计数 0 < min_periods=1）→ 该行返回 NaN。
          [修正 2026-12-22] 旧实现把 NaN 当作 -inf 跳过，且预热区把左填充 NaN 计入位置：
          对含内部 NaN 的序列（停牌/财务缺失字段）与预热区（前 w-1 行）均与 qlib 不一致，现修正。
    [入参] x: 宽表 (index=datetime, columns=instrument)；w: 窗口；is_max: 取最大还是最小。
    [出参] 同形状 DataFrame，取值 1~w；窗口内全 NaN 或当日全缺失处为 NaN。
    [口径] 2026-12-15 读 qlib 0.9.7 源码确认：返回的是 **位置+1**，不是"距今天数"；
          2026-12-22 再读 ops.py 确认 NaN 参与极值比较、预热区窗口为实际长度（无左填充）。
    [性能] 滑动窗口视图向量化；预热区仅 w-1 行单独处理。
    """
    arr = x.to_numpy(dtype=float)
    t, n = arr.shape
    out = np.full((t, n), np.nan, dtype=float)
    if t == 0 or n == 0:
        return pd.DataFrame(out, index=x.index, columns=x.columns)
    w = max(int(w), 1)
    filled = arr if is_max else -arr          # 统一按“找最大”处理（NaN 取负仍为 NaN）

    # 预热区 i < w-1：qlib 的窗口是实际长度 i+1（不含左填充），位置相对实际窗口起点
    for i in range(min(w - 1, t)):
        seg = filled[: i + 1]
        nanm = np.isnan(seg)
        has_nan = nanm.any(axis=0)
        all_nan = nanm.all(axis=0)
        pos = np.argmax(np.where(nanm, -np.inf, seg), axis=0)
        pos = np.where(has_nan, np.argmax(nanm, axis=0), pos)  # 首个 NaN 胜出
        val = (pos + 1).astype(float)
        val[all_nan] = np.nan
        out[i] = val

    # 满窗区 i >= w-1：窗口长度固定 w = [i-w+1, i]
    m = t - w + 1
    if m > 0:
        view = np.lib.stride_tricks.sliding_window_view(filled, w, axis=0)   # (m, n, w)，视图不复制
        # 按内存预算分块（单块约 150MB），避免 w=250 时一次性展开 5GB
        chunk = max(1, int(1.5e8 / max(1, n * w * 8)))
        for s in range(0, m, chunk):
            e = min(s + chunk, m)
            blk = view[s:e]                                    # (k, n, w)
            nanm = np.isnan(blk)
            has = nanm.any(axis=-1)
            alln = nanm.all(axis=-1)
            pos = np.argmax(np.where(nanm, -np.inf, blk), axis=-1)
            pos = np.where(has, np.argmax(nanm, axis=-1), pos)  # 首个 NaN 胜出
            idx = (pos + 1).astype(float)
            idx[alln] = np.nan                                 # 全缺失窗口 → NaN
            out[s + w - 1 : e + w - 1] = idx
    return pd.DataFrame(out, index=x.index, columns=x.columns)


def _rolling_rank_pct(x: pd.DataFrame, w: int) -> pd.DataFrame:
    """滚动百分位排名，语义等价 qlib Rank（= pandas Rolling.rank(pct=True)）。

    [功能] 对每个 (日期, 标的)，算当日值在过去 w 日窗口内的百分位。
    [入参] x: 宽表 (index=datetime, columns=instrument)；w: 窗口长度（>=1）。
    [出参] 同形状 DataFrame，取值 0~1；当日值缺失或窗口全缺失处为 NaN。
    [口径] 分母=窗口内非缺失个数；并列值取 average 排名
          （rank = 小于数 + (相等数+1)/2），与 pandas pct=True + method="average" 一致。
    [性能] 主体用 sliding_window_view 分块向量化：单条约 20~30ms，
          较 pandas Rolling.rank 快 5 倍以上（bench 实测 0.14s → 0.02s）。
    [注意] 前 w-1 行窗口不足，按 min_periods=1 用逐行切片处理（与 qlib 一致）。
    """
    arr = x.to_numpy(dtype=float)
    t, n = arr.shape
    out = np.full((t, n), np.nan, dtype=float)
    if t == 0 or n == 0:
        return pd.DataFrame(out, index=x.index, columns=x.columns)
    w = max(int(w), 1)

    # 大窗口下 pandas 的 Cython 实现更快（实测 w=250：numpy 585ms vs pandas 203ms），
    # 因为比较型向量化的内存带宽随窗口线性膨胀；小窗口则 numpy 明显更快。
    if w > 60:
        return x.rolling(w, min_periods=1).rank(pct=True)

    def _pct(win: np.ndarray, v: np.ndarray) -> np.ndarray:
        """win (..., w) / v (...,) → 百分位 (...,)，全行复用。"""
        valid = ~np.isnan(win)
        less = np.count_nonzero((win < v[..., None]) & valid, axis=-1)
        eq = np.count_nonzero((win == v[..., None]) & valid, axis=-1)
        cnt = valid.sum(axis=-1)
        with np.errstate(invalid="ignore", divide="ignore"):
            pct = (less + (eq + 1) / 2.0) / cnt
        pct[cnt == 0] = np.nan
        pct[np.isnan(v)] = np.nan
        return pct

    # 1) 窗口不足的前 w-1 行（min_periods=1）
    head = min(w - 1, t)
    for i in range(head):
        out[i] = _pct(arr[: i + 1].T, arr[i])  # (n, i+1) × (n,)

    # 2) 满窗部分：分块滑动窗口视图
    if t >= w:
        from numpy.lib.stride_tricks import sliding_window_view

        view = sliding_window_view(arr, w, axis=0)  # (t-w+1, n, w)
        CHUNK = 256
        for s in range(0, view.shape[0], CHUNK):
            blk = view[s: s + CHUNK]           # (b, n, w)
            v = blk[:, :, -1]                  # (b, n)
            out[s + w - 1: s + w - 1 + blk.shape[0]] = _pct(blk, v)
    return pd.DataFrame(out, index=x.index, columns=x.columns)


def _prefix_sum(a: np.ndarray) -> np.ndarray:
    """沿时间轴构造带前导零的前缀和。

    入参: a 为二维数组 (time, instrument)。
    出参: (time+1, instrument) 数组，首行为 0。
    边界: 输入为空时返回仅含首行的零数组。
    """
    return np.cumsum(np.vstack([np.zeros((1, a.shape[1])), a]), axis=0)


def _rolling_ols_stats(y: pd.DataFrame, w: int):
    """计算滚动 OLS 的公共前缀统计量。

    入参: y 为宽表 (index=datetime, columns=instrument)；w 为窗口长度。
    出参: (vals, cnt, s_pos, s_pos2, s_y, s_yy, s_posy, t_index)。
    边界: 窗口不足 w 时按实际行数统计；NaN 不计入有效样本，不抛异常。
    """
    vals = y.to_numpy(dtype=float)
    t_len, n_cols = vals.shape
    # 先按标的减去首个有限值。对 slope/R² 是平移不变的，对 resi 会同时平移
    # 因变量与拟合值，残差保持不变，同时避免大市值/成交额下的前缀和相消。
    valid = np.isfinite(vals)
    offsets = np.zeros(n_cols, dtype=float)
    for j in range(n_cols):
        finite = np.flatnonzero(valid[:, j])
        if finite.size:
            offsets[j] = vals[finite[0], j]
    centered = vals - offsets[None, :]
    centered[~valid] = np.nan
    safe = np.where(valid, centered, 0.0)
    pos = np.arange(t_len, dtype=float)[:, None]
    p_cnt = _prefix_sum(valid.astype(float))
    p_pos = _prefix_sum(np.where(valid, pos, 0.0))
    p_pos2 = _prefix_sum(np.where(valid, pos * pos, 0.0))
    p_y = _prefix_sum(safe)
    p_yy = _prefix_sum(safe * safe)
    p_posy = _prefix_sum(np.where(valid, pos * centered, 0.0))

    t_index = np.arange(t_len)
    start = np.maximum(0, t_index - w + 1)
    cnt = p_cnt[t_index + 1] - p_cnt[start]
    s_pos = p_pos[t_index + 1] - p_pos[start]
    s_pos2 = p_pos2[t_index + 1] - p_pos2[start]
    s_y = p_y[t_index + 1] - p_y[start]
    s_yy = p_yy[t_index + 1] - p_yy[start]
    s_posy = p_posy[t_index + 1] - p_posy[start]
    return centered, cnt, s_pos, s_pos2, s_y, s_yy, s_posy, t_index


def _rolling_wma(y: pd.DataFrame, w: int) -> pd.DataFrame:
    """按 qlib 0.9.7 口径计算滚动 WMA。

    入参: y 为宽表；w 为窗口长度。
    出参: 同形 DataFrame；不完整窗口按 min_periods=1 计算。
    边界: 窗口全 NaN 返回 NaN；NaN 位置保留时间权重，并按有效个数求均值。
    注意: qlib 在权重归一化后使用 np.nanmean(w*x)，不是加权和。
    """
    vals = y.to_numpy(dtype=float)
    t_len, _ = vals.shape
    valid = np.isfinite(vals)
    safe = np.where(valid, vals, 0.0)
    pos = np.arange(1, t_len + 1, dtype=float)[:, None]
    p_cnt = _prefix_sum(valid.astype(float))
    p_y = _prefix_sum(safe)
    p_posy = _prefix_sum(np.where(valid, pos * safe, 0.0))

    t_index = np.arange(t_len)
    start = np.maximum(0, t_index - w + 1)
    cnt = p_cnt[t_index + 1] - p_cnt[start]
    s_y = p_y[t_index + 1] - p_y[start]
    s_posy = p_posy[t_index + 1] - p_posy[start]
    win_len = (t_index - start + 1)[:, None].astype(float)
    weight_sum = win_len * (win_len + 1.0) / 2.0
    weighted = s_posy - start[:, None] * s_y
    with np.errstate(divide="ignore", invalid="ignore"):
        out = weighted / (weight_sum * cnt)
    out[cnt == 0] = np.nan
    return pd.DataFrame(out, index=y.index, columns=y.columns)


def _rolling_decay_linear(y: pd.DataFrame, w: int) -> pd.DataFrame:
    """滚动线性衰减加权均值（对应 Alpha101 的 DECAYLINEAR）。

    入参:
        y: 宽表 (index=datetime, columns=instrument)。
        w: 滚动窗口长度。
    出参:
        同形状 DataFrame；不完整窗口按 min_periods=1 计算。
    边界:
        窗口内无有效样本返回 NaN；缺失样本不占权重（skip_missing），
        分母只累计有效样本的权重。
    注意:
        权重规则为"离当前日越近权重越大"：滞后 k 的权重 = w - k（k=0..w-1）。
        用恒等式 Σ(w-k)·x = (w-t-1)·Σx + Σ(位置·x) 把 O(n·w) 降到 O(n)；
        位置序号 p 从 1 起，t 为当前行序号（0 起），故权重 = w-t-1+p。
    """
    vals = y.to_numpy(dtype=float)
    t_len = vals.shape[0]
    valid = np.isfinite(vals)
    pos = np.arange(1, t_len + 1, dtype=float)[:, None]
    p_cnt = _prefix_sum(valid.astype(float))
    p_y = _prefix_sum(np.where(valid, vals, 0.0))
    p_pos = _prefix_sum(np.where(valid, pos, 0.0))
    p_posy = _prefix_sum(np.where(valid, pos * vals, 0.0))

    t_index = np.arange(t_len)
    start = np.maximum(0, t_index - w + 1)
    cnt = p_cnt[t_index + 1] - p_cnt[start]
    s_y = p_y[t_index + 1] - p_y[start]
    s_pos = p_pos[t_index + 1] - p_pos[start]
    s_posy = p_posy[t_index + 1] - p_posy[start]
    base = (w - t_index - 1)[:, None].astype(float)
    num = base * s_y + s_posy
    den = base * cnt + s_pos
    with np.errstate(divide="ignore", invalid="ignore"):
        out = num / den
    out[den <= 0] = np.nan
    return pd.DataFrame(out, index=y.index, columns=y.columns)


def _rolling_resi(y: pd.DataFrame, w: int) -> pd.DataFrame:
    """滚动时间回归残差（对应 qlib Resi）。

    入参: y 为宽表；w 为窗口长度。
    出参: 同形 DataFrame；当前值减窗口时间回归拟合值。
    边界: 有效样本少于 2、时间自变量退化或当前值为 NaN 时返回 NaN。
    """
    vals, cnt, s_pos, s_pos2, s_y, _, s_posy, t_index = _rolling_ols_stats(y, w)
    denom = cnt * s_pos2 - s_pos ** 2
    with np.errstate(divide="ignore", invalid="ignore"):
        slope = (cnt * s_posy - s_pos * s_y) / denom
        x_mean = s_pos / cnt
        y_mean = s_y / cnt
        pred = y_mean + slope * (t_index[:, None] - x_mean)
        resi = vals - pred
    resi[(cnt < 2) | (denom == 0) | np.isnan(vals)] = np.nan
    return pd.DataFrame(resi, index=y.index, columns=y.columns)


def _rolling_rsquare(y: pd.DataFrame, w: int) -> pd.DataFrame:
    """滚动时间回归 R²（对应 qlib Rsquare）。

    入参: y 为宽表；w 为窗口长度。
    出参: 同形 DataFrame；数值范围通常为 [0,1]。
    边界: 有效样本少于 2、分母为 0 或滚动标准差接近 0（atol=2e-5）时返回 NaN；
          当前行可为 NaN，仍按窗口内有效样本计算（与 qlib 一致）。
    """
    _, cnt, s_pos, s_pos2, s_y, s_yy, s_posy, _ = _rolling_ols_stats(y, w)
    denom_x = cnt * s_pos2 - s_pos ** 2
    denom_y = cnt * s_yy - s_y ** 2
    num = cnt * s_posy - s_pos * s_y
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        rvalue = num / np.sqrt(denom_x * denom_y)
        r2 = rvalue * rvalue
    r2[(cnt < 2) | (denom_x <= 0) | (denom_y <= 0)] = np.nan
    safe_y = y.astype(float).where(np.isfinite(y))
    std = safe_y.rolling(w, min_periods=1).std()
    mask = np.isclose(std.to_numpy(dtype=float), 0.0, atol=2e-5)
    r2[mask] = np.nan
    finite_r2 = np.isfinite(r2)
    r2[finite_r2] = np.clip(r2[finite_r2], 0.0, 1.0)
    return pd.DataFrame(r2, index=y.index, columns=y.columns)


def _rolling_slope(y: pd.DataFrame, w: int) -> pd.DataFrame:
    """窗口内 y 对时间位置的 OLS 斜率。

    口径与 qlib ``Slope`` 一致（qlib/data/_libs/rolling.pyx）：
      1) 允许不完整窗口（min_periods=1），仅有效样本 <2 时无定义；
      2) x 轴取"距当前日的间隔"，等价于窗口内等距整数下标；
      3) NaN 视为缺失，对应位置从回归中剔除（连续窗口内则等价于 nan 跳过）。

    实现用累计和闭式解（满窗时与 qlib 完全同式）：
        slope = (n·Σ(x·y) − Σx·Σy) / (n·Σx² − (Σx)²)
    """
    _, cnt, s_i, s_ii, s_y, _, s_iy, _ = _rolling_ols_stats(y, w)
    denom = cnt * s_ii - s_i ** 2
    with np.errstate(divide="ignore", invalid="ignore"):
        slope = (cnt * s_iy - s_i * s_y) / denom
    slope[(cnt < 2) | (denom == 0)] = np.nan
    return pd.DataFrame(slope, index=y.index, columns=y.columns)


# ───────────────────── 求值加速：公共子式缓存与同轴快路径（P0） ─────────────────────


class SubtreeCache:
    """表达式子树结果的有界 LRU 缓存（公共子式复用）。

    [功能] 同一子树（如 ``Mean($close, 20)``）在批量枚举/随机采样里会被反复求值，
           缓存其宽表结果避免重复计算。
    [入参] max_bytes: 缓存字节上限（按 DataFrame 内存占用估算）；<=0 关闭缓存。
    [边界] 单条结果超过上限一半则不缓存，避免一条大结果清空整个缓存。
    [注意] 缓存值是只读共享的：下游算子一律返回新对象，不得对入参原地修改。
    """

    def __init__(self, max_bytes: int = 128 * 1024 * 1024):
        """max_bytes 默认 128MB：生产 500 只面板单帧约 12.6MB，可容约 10 个节点；
        每个 worker 独立一份（不跨进程共享），设 0 可关闭。"""
        self.max_bytes = int(max_bytes)
        self._store: "OrderedDict[str, Tuple[pd.DataFrame, int]]" = OrderedDict()
        self._bytes = 0
        self.hits = 0
        self.misses = 0

    def get(self, key: str) -> Optional[pd.DataFrame]:
        """取缓存；未命中返回 None 并累计 misses。"""
        item = self._store.get(key)
        if item is None:
            self.misses += 1
            return None
        self._store.move_to_end(key)
        self.hits += 1
        return item[0]

    def put(self, key: str, df: pd.DataFrame) -> None:
        """写入缓存并按字节上限淘汰最久未用项。"""
        if self.max_bytes <= 0 or key in self._store:
            return
        nbytes = int(df.memory_usage(deep=False).sum())
        if nbytes * 2 > self.max_bytes:
            return
        self._store[key] = (df, nbytes)
        self._bytes += nbytes
        while self._bytes > self.max_bytes and self._store:
            _, (_, old) = self._store.popitem(last=False)
            self._bytes -= old

    def clear(self) -> None:
        """清空缓存（面板重建后必须调用，否则命中旧面板结果）。"""
        self._store.clear()
        self._bytes = 0

    @property
    def nbytes(self) -> int:
        return self._bytes


def _is_pure_const(node: Node) -> bool:
    """是否为纯常量节点（无字段、无运算、无子节点、常量非空）。"""
    return (not node.field) and (not node.op) and (not node.args) and node.const is not None


def _const_float(node: Node) -> float:
    """取纯常量节点的数值；调用前须经 ``_is_pure_const`` 判定。"""
    assert node.const is not None, "非纯常量节点"
    return float(node.const)


def _align2(a: pd.DataFrame, b: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """两宽表对齐：同 index 同 columns 直接返回（免去 align 的索引重建），否则 outer 对齐。"""
    if a.index.equals(b.index) and a.columns.equals(b.columns):
        return a, b
    return a.align(b, join="outer")


def _arrays2(a: pd.DataFrame, b: pd.DataFrame):
    """取两宽表的对齐 numpy 视图，返回 (av, bv, index, columns)。

    快路径: 同轴时跳过 union/reindex（原实现每次 union+reindex 都是全表复制）。
    """
    if a.index.equals(b.index) and a.columns.equals(b.columns):
        return a.to_numpy(), b.to_numpy(), a.index, a.columns
    idx = a.index.union(b.index)
    cols = a.columns.union(b.columns)
    return (a.reindex(index=idx, columns=cols).to_numpy(),
            b.reindex(index=idx, columns=cols).to_numpy(), idx, cols)


def _sanitize_inf(out: pd.DataFrame) -> pd.DataFrame:
    """inf/-inf 统一置 NaN；无 inf 时直接返回原对象（省掉 replace 的全表复制）。"""
    arr = out.to_numpy()
    if np.isinf(arr).any():
        return out.mask(np.isinf(arr))
    return out


def _to_frame(value, panel: Panel) -> pd.DataFrame:
    """常量或引用节点 → 宽表。"""
    if isinstance(value, Node):
        if value.field:
            if value.field not in panel:
                raise KeyError(f"面板缺少字段: {value.field}")
            return panel[value.field]
        if value.const is not None:
            first = next(iter(panel.values()))
            return pd.DataFrame(float(value.const), index=first.index, columns=first.columns)
    raise TypeError(f"无法求值的节点: {value}")


def _eval(node: Node, panel: Panel, memo: Optional[SubtreeCache] = None) -> pd.DataFrame:
    """求值入口：memo 非空时按规范化字符串复用已算子树的宽表结果（仅运算节点）。"""
    if memo is None or not node.op:
        return _eval_impl(node, panel, memo)
    key = _canon(node)
    hit = memo.get(key)
    if hit is not None:
        return hit
    out = _eval_impl(node, panel, memo)
    memo.put(key, out)
    return out


def _rolling_product(x: pd.DataFrame, w: int) -> pd.DataFrame:
    """滚动连乘。

    入参:
        x: 输入宽表；w: 窗口长度（交易日）。
    出参:
        宽表；窗口内无有效样本时 NaN。
    边界:
        窗口内出现 0 → 结果 0（0 参与连乘是数学事实，不做平滑替代）；
        NaN 视为"不参与连乘"（与 qlib/Skipping NaN 的统计口径一致）；
        负数按奇偶计数决定符号，避免用 log 之后丢失符号。
    注意:
        用"前缀和 + 符号/零计数"实现 O(T·N)，避免逐窗 np.prod（w=250 时慢三个数量级）。
    """
    arr = x.to_numpy(dtype=float)
    valid = np.isfinite(arr)
    absv = np.abs(np.where(valid, arr, 1.0))
    lx = np.where(valid & (absv > 0), np.log(np.where(absv > 0, absv, 1.0)), 0.0)
    neg = np.where(valid & (arr < 0), 1.0, 0.0)
    zero = np.where(valid & (arr == 0), 1.0, 0.0)

    def _prefix(a: np.ndarray) -> np.ndarray:
        out = np.zeros((a.shape[0] + 1, a.shape[1]), dtype=float)
        np.cumsum(a, axis=0, out=out[1:])
        return out

    p_neg, p_zero, p_log, p_cnt = _prefix(neg), _prefix(zero), _prefix(lx), _prefix(valid.astype(float))
    t = np.arange(arr.shape[0])
    lo = np.maximum(t - w + 1, 0)
    n_neg = p_neg[t + 1] - p_neg[lo]
    n_zero = p_zero[t + 1] - p_zero[lo]
    n_cnt = p_cnt[t + 1] - p_cnt[lo]
    with np.errstate(over="ignore", invalid="ignore"):
        mag = np.exp(p_log[t + 1] - p_log[lo])
    out = mag * np.where(np.mod(n_neg, 2) == 1, -1.0, 1.0)
    out = np.where(n_zero > 0, 0.0, out)
    out = np.where(n_cnt > 0, out, np.nan)
    return pd.DataFrame(out, index=x.index, columns=x.columns)


def _rolling_mad(x: pd.DataFrame, w: int) -> pd.DataFrame:
    """滚动平均绝对偏差 mean(|x - Mean(x,w)|)，与 qlib Mad 逐点一致。

    入参:
        x: 输入宽表；w: 窗口长度。
    出参:
        宽表；窗口内无有效样本时 NaN。
    边界:
        w=1 时偏差恒为 0（单点窗口均值就是自己），非缺失位置输出 0。
    注意:
        不能用"先算滚动均值序列、再对 |x-均值| 求滚动均值"的写法：那样每个样本
        会用自己时点的均值去减，而 qlib 是每个窗口都用该窗口自身的均值。
        这里用滑动窗口视图分批计算，按内存预算切列，w=250 时也不至于爆内存。
    """
    arr = x.to_numpy(dtype=float)
    t_len, n_col = arr.shape
    if w <= 1:
        out = np.where(np.isfinite(arr), 0.0, np.nan)
        return pd.DataFrame(out, index=x.index, columns=x.columns)
    pad = np.full((w - 1, n_col), np.nan)
    ext = np.vstack([pad, arr])
    view = np.lib.stride_tricks.sliding_window_view(ext, w, axis=0)  # (T, N, w)
    out = np.full((t_len, n_col), np.nan)
    chunk = max(1, int(2e7 // max(t_len * w, 1)))
    for start in range(0, n_col, chunk):
        blk = view[:, start:start + chunk, :]
        cnt = np.isfinite(blk).sum(axis=2)
        with np.errstate(divide="ignore", invalid="ignore"):
            mean = np.nansum(blk, axis=2) / cnt
            dev = np.abs(blk - mean[:, :, None])
            madv = np.nansum(dev, axis=2) / cnt
        madv = np.where(cnt > 0, madv, np.nan)
        out[:, start:start + chunk] = madv
    return pd.DataFrame(out, index=x.index, columns=x.columns)


def _rolling_sequence(cond: pd.DataFrame, w: int) -> pd.DataFrame:
    """条件连续成立的天数（上限 w）。

    入参:
        cond: 布尔/0-1 宽表；w: 天数上限。
    出参:
        宽表，(0, w] 区间取值；条件不成立当天为 0。
    说明:
        缺失视为"不成立"（与 CountIf 的 false_on_nan 口径一致）。
    """
    flag = cond.fillna(0).to_numpy() != 0
    out = np.zeros(flag.shape, dtype=float)
    run = np.zeros(flag.shape[1], dtype=float)
    for t in range(flag.shape[0]):
        run = np.where(flag[t], run + 1.0, 0.0)
        out[t] = np.minimum(run, float(w))
    return pd.DataFrame(out, index=cond.index, columns=cond.columns)


def _hump(x: pd.DataFrame, th: float) -> pd.DataFrame:
    """抑噪平滑：变化幅度小于 th*|上一保留值| 时沿用上一保留值。

    入参:
        x: 输入宽表；th: 相对阈值（(0,1]）。
    出参:
        宽表；首个有效值之前保持 NaN。
    边界:
        上一保留值为 0 时阈值为 0，任何非零变化都会更新（不产生永久锁死）。
    注意:
        必须按"口径保留值"递推（WQ hump 语义），不能用 x.shift(1) 的原始前值近似。
    """
    arr = x.to_numpy(dtype=float)
    out = np.full(arr.shape, np.nan)
    prev = np.full(arr.shape[1], np.nan, dtype=float)
    for t in range(arr.shape[0]):
        row = arr[t]
        valid = np.isfinite(row)
        has_prev = np.isfinite(prev)
        seed = valid & ~has_prev
        prev[seed] = row[seed]
        moved = valid & has_prev & (np.abs(row - prev) >= th * np.abs(prev))
        prev[moved] = row[moved]
        out[t] = np.where(np.isfinite(prev), prev, np.nan)
    return pd.DataFrame(out, index=x.index, columns=x.columns)


def _group_stats(x: pd.DataFrame, group: pd.DataFrame):
    """分组截面统计的向量化实现：一次 bincount 算出组内均值/样本标准差/成员数。

    入参:
        x: 数值宽表；group: 与 x 同轴的分组编码宽表（$sw_l1 等）。
    出参:
        (mean, std, cnt)：三者均为与 x 同形状的宽表；缺失样本与缺组位置为 NaN。
    边界:
        组内有效成员 < 2 时 std 为 NaN（样本标准差无定义）；组内全等时 std = 0。
    注意:
        原实现按"组编码循环 + 逐组 where/rank"，31 组时 300 行面板约 590ms；
        这里把 (日期 × 股票) 摊平后按 (日期,组码) 做 bincount，同一算法降到 20ms 量级。
        只用于均值/方差这类可累加的统计；分组排名仍需逐组排序，留在旧路径。
    """
    arr = x.to_numpy(dtype=float)
    g = group.reindex(index=x.index, columns=x.columns).to_numpy(dtype=float)
    t_len, n_col = arr.shape
    valid = np.isfinite(arr) & np.isfinite(g)
    out_mean = np.full(arr.shape, np.nan)
    out_std = np.full(arr.shape, np.nan)
    out_cnt = np.zeros(arr.shape)
    if not valid.any():
        return (pd.DataFrame(out_mean, index=x.index, columns=x.columns),
                pd.DataFrame(out_std, index=x.index, columns=x.columns),
                pd.DataFrame(out_cnt, index=x.index, columns=x.columns))

    # 组码 → 0..G-1 的紧凑索引；group 里可能夹 NaN，先剔掉
    codes = np.unique(g[valid])
    code_idx = np.searchsorted(codes, g)
    t_idx = np.repeat(np.arange(t_len)[:, None], n_col, axis=1)
    flat = (t_idx * codes.size + code_idx)[valid]
    vals = arr[valid]
    cnt = np.bincount(flat, minlength=t_len * codes.size).astype(float)
    s1 = np.bincount(flat, weights=vals, minlength=t_len * codes.size)
    s2 = np.bincount(flat, weights=vals * vals, minlength=t_len * codes.size)
    with np.errstate(divide="ignore", invalid="ignore"):
        mean_g = np.where(cnt > 0, s1 / cnt, np.nan)
        var_g = np.where(cnt > 1, (s2 - cnt * mean_g ** 2) / np.maximum(cnt - 1, 1), np.nan)
        var_g = np.where(var_g > 0, var_g, np.where((cnt > 1) & (var_g <= 0), 0.0, np.nan))
        std_g = np.sqrt(var_g)
    mean_map = mean_g.reshape(t_len, codes.size)
    std_map = std_g.reshape(t_len, codes.size)
    cnt_map = cnt.reshape(t_len, codes.size)
    sel = valid
    out_mean[sel] = mean_map[t_idx[sel], code_idx[sel]]
    out_std[sel] = std_map[t_idx[sel], code_idx[sel]]
    out_cnt[sel] = cnt_map[t_idx[sel], code_idx[sel]]
    return (pd.DataFrame(out_mean, index=x.index, columns=x.columns),
            pd.DataFrame(out_std, index=x.index, columns=x.columns),
            pd.DataFrame(out_cnt, index=x.index, columns=x.columns))


def _group_rank_pct(x: pd.DataFrame, group: pd.DataFrame) -> pd.DataFrame:
    """分组百分位排名（组内），等价逐组 rank(axis=1, pct=True)。

    入参:
        x: 数值宽表；group: 同轴分组编码宽表。
    出参:
        宽表，取值 (0,1]；缺失样本与组内有效成员 < 2 的位置为 NaN。
    边界:
        并列值按平均名次（与 pandas rank 默认 average 一致）；组码缺失视为不参与分组。
    注意:
        逐组 block.rank(axis=1) 在 31 组×800 列×1200 日下约 3.6s。这里把
        (日期, 组码) 合成一个键，用一次 np.lexsort 全局排序后按"键分组 + 并列段"
        计算平均名次，纯 numpy 一遍扫完；并列必须按段处理，不能直接用序号。
    """
    arr = x.to_numpy(dtype=float)
    g = group.reindex(index=x.index, columns=x.columns).to_numpy(dtype=float)
    out = np.full(arr.shape, np.nan)
    valid = np.isfinite(arr) & np.isfinite(g)
    if not valid.any():
        return pd.DataFrame(out, index=x.index, columns=x.columns)

    t_len, n_col = arr.shape
    codes = np.unique(g[valid])
    # 一维构造 (日期, 组码) 复合键：比二维 repeat 省一次大数组分配
    key_all = (np.arange(t_len * n_col) // n_col) * codes.size + np.searchsorted(
        codes, g.ravel())
    key = key_all.reshape(arr.shape)[valid]
    vals = arr[valid]
    pos_flat = np.flatnonzero(valid)  # 值在 C 顺序展平数组中的位置，回写用

    order = np.lexsort((vals, key))
    key_s, val_s = key[order], vals[order]
    n = key_s.size

    # 组边界与组内位置
    grp_head = np.r_[True, key_s[1:] != key_s[:-1]]
    grp_id = np.cumsum(grp_head) - 1
    grp_start = np.flatnonzero(grp_head)
    grp_size = np.diff(np.r_[grp_start, n])
    pos = np.arange(n) - grp_start[grp_id]

    # 并列段：同组且同值的连续行
    same = np.zeros(n, dtype=bool)
    same[1:] = (key_s[1:] == key_s[:-1]) & (val_s[1:] == val_s[:-1])
    seg_head = np.r_[True, ~same[1:]]
    seg_id = np.cumsum(seg_head) - 1
    n_seg = int(seg_id[-1]) + 1
    seg_pos0 = np.zeros(n_seg)
    seg_pos0[seg_id[seg_head]] = pos[seg_head]
    seg_len = np.bincount(seg_id, minlength=n_seg).astype(float)
    avg_pos = seg_pos0[seg_id] + (seg_len[seg_id] - 1.0) / 2.0
    with np.errstate(divide="ignore", invalid="ignore"):
        pct = (avg_pos + 1.0) / grp_size[grp_id]
    pct = np.where(grp_size[grp_id] < 2, np.nan, pct)

    flat = out.ravel()
    flat[pos_flat[order]] = pct
    return pd.DataFrame(out, index=x.index, columns=x.columns)


def _cs_neutral(x: pd.DataFrame, group: pd.DataFrame, size: pd.DataFrame,
                size_field: str) -> pd.DataFrame:
    """行业中性 + 规模中性（FWL 两步残差化）。

    入参:
        x: 待中性化的宽表 (index=datetime, columns=instrument)。
        group: 行业编码宽表，与 x 同形（缺失/非有限编码的标的不参与）。
        size: 市值宽表（如 $circ_mv），内部取 log。
        size_field: 市值字段名，仅用于报错信息。
    出参:
        与 x 同形的残差宽表；无法中性化的样本为 NaN。
    边界:
        - 组内当日有效样本 < 2：去均值后恒为 0，属退化信号，置 NaN；
        - 当日可用于回归的样本对 < 3、去均值后市值无变异（分母 ≤ 0）→ 整行 NaN；
        - x 与 size 任一缺失 → 该样本 NaN（不做插值，也不用 0 代替）。
    注意:
        等价于对 [行业哑变量, log(市值)] 做一次横截面多元回归取残差：
        先各自组内去均值消掉行业哑变量，再对去均值后的市值做单变量回归。
        用 bincount 把"逐日 × 逐行业"的组内求和向量化，O(T·N) 而非逐日 groupby。
    """
    g = group.reindex(index=x.index, columns=x.columns)
    mv = size.reindex(index=x.index, columns=x.columns)
    xv = x.to_numpy(dtype=float)
    gv = g.to_numpy(dtype=float)
    mvv = mv.to_numpy(dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        sv = np.log(np.where(mvv > 0, mvv, np.nan))

    t_len, _ = xv.shape
    codes = np.unique(gv[np.isfinite(gv)])
    if codes.size == 0:
        return pd.DataFrame(np.nan, index=x.index, columns=x.columns)
    # 行业编码数量很小（申万一级 < 50），线性扫描映射比 pandas.factorize 更省事
    code_idx = np.full(gv.shape, -1, dtype=np.int64)
    for i, code in enumerate(codes):
        code_idx[gv == code] = i
    total = t_len * int(codes.size)
    key = (np.arange(t_len)[:, None] * int(codes.size) + code_idx)
    shape = (t_len, int(codes.size))

    x_ok = np.isfinite(xv) & (code_idx >= 0)
    m_ok = np.isfinite(sv) & (code_idx >= 0)
    # [2026-12-25] 行业去均值与规模回归必须用同一份样本：此前 x 的组内均值按
    # x 自身有效集算、log 市值按市值有效集算，两者覆盖不一致时"去均值"不彻底，
    # 残差仍残留行业暴露（实测 $pe_ttm 口径残差行业均值 8.9e-04，
    # 而 $close 这类覆盖一致字段只有 1e-14）。改为按配对完整个例（x 与市值同时有效）统计。
    pair_ok = x_ok & m_ok
    cnt_x = np.bincount(key[pair_ok], minlength=total).reshape(shape).astype(float)
    sum_x = np.bincount(key[pair_ok], weights=xv[pair_ok], minlength=total).reshape(shape)
    cnt_m = np.bincount(key[pair_ok], minlength=total).reshape(shape).astype(float)
    sum_m = np.bincount(key[pair_ok], weights=sv[pair_ok], minlength=total).reshape(shape)

    rows = np.arange(t_len)[:, None]
    pick = np.where(code_idx >= 0, code_idx, 0)
    cx, mx = cnt_x[rows, pick], sum_x[rows, pick]
    cm, sm = cnt_m[rows, pick], sum_m[rows, pick]
    with np.errstate(divide="ignore", invalid="ignore"):
        mean_x = mx / cx
        mean_m = sm / cm
    # 组内样本 <2 时去均值恒为 0（无截面差异），按既有契约置 NaN
    valid = pair_ok & (cx >= 2) & (cm >= 2)
    x_dm = np.where(valid, xv - mean_x, np.nan)
    s_dm = np.where(valid, sv - mean_m, np.nan)

    pairs = np.isfinite(x_dm).sum(axis=1)
    num = np.nansum(x_dm * s_dm, axis=1)
    den = np.nansum(s_dm ** 2, axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        beta = num / den
    bad = (pairs < 3) | (den <= 0) | ~np.isfinite(beta)
    out = x_dm - beta[:, None] * s_dm
    out[bad, :] = np.nan
    return pd.DataFrame(out, index=x.index, columns=x.columns)


def _cs_size_neutral(x: pd.DataFrame, size: pd.DataFrame,
                     size_field: str) -> pd.DataFrame:
    """规模中性：x 对 ln(市值) 做当日横截面单变量回归取残差。

    入参:
        x: 待中性化的宽表 (index=datetime, columns=instrument)。
        size: 市值宽表（$circ_mv 或 $total_mv），内部取 log。
        size_field: 市值字段名，仅用于报错信息。
    出参:
        与 x 同形的残差宽表；无法中性化的样本为 NaN。
    边界:
        - 市值 ≤0 或缺失 → 该样本 NaN（不插值、不用 0 代替）；
        - 当日有效样本对 < 3、去均值后市值无变异（Σs̃² ≤ 0）→ 整行 NaN；
        - 与 _cs_neutral 不同：这里不做行业分组，是全截面单变量回归。
    注意:
        等价于 x − mean(x) − β·(ln(size) − mean(ln size))，β = Σ(x̃·s̃)/Σ(s̃²)。
        截面均值与 β 均为当日口径，不做时序平滑；与 CSNeutral 的差别是
        CSNeutral 先按行业组内去均值再回归，本算子只扣规模暴露。
    """
    mv = size.reindex(index=x.index, columns=x.columns)
    xv = x.to_numpy(dtype=float)
    mvv = mv.to_numpy(dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        sv = np.log(np.where(mvv > 0, mvv, np.nan))

    ok = np.isfinite(xv) & np.isfinite(sv)
    cnt = ok.sum(axis=1).astype(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        mean_x = np.where(cnt > 0, np.nansum(np.where(ok, xv, np.nan), axis=1) / cnt, np.nan)
        mean_s = np.where(cnt > 0, np.nansum(np.where(ok, sv, np.nan), axis=1) / cnt, np.nan)
    x_dm = np.where(ok, xv - mean_x[:, None], np.nan)
    s_dm = np.where(ok, sv - mean_s[:, None], np.nan)

    num = np.nansum(x_dm * s_dm, axis=1)
    den = np.nansum(s_dm ** 2, axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        beta = num / den
    bad = (cnt < 3) | (den <= 0) | ~np.isfinite(beta)
    out = x_dm - beta[:, None] * s_dm
    out[bad, :] = np.nan
    return pd.DataFrame(out, index=x.index, columns=x.columns)


def _eval_cross_section(op: str, args: Tuple[Node, ...], panel: Panel,
                        memo: Optional[SubtreeCache] = None) -> pd.DataFrame:
    """截面算子求值：按"同一交易日不同标的"聚合。

    入参:
        op: CSRank / CSZScore / CSDemean / CSNeutral / CSGroupRank / CSGroupDemean。
        args: 算子参数；分组算子第二个参数是行业编码宽表。
        panel: 字段 → 宽表。
        memo: 子树缓存（透传）。
    出参:
        与输入同形状的宽表；缺失样本保持 NaN。
    边界:
        当日有效样本 < 2 时，标准差/分组统计无意义，整行置 NaN；
        分组去均值对单成员分组置 NaN（否则恒为 0，属退化信号）。
    注意:
        这些算子只在原生后端执行（OperatorSpec qlib_supported=False），
        Qlib 表达式层没有对应语义，不能悄悄翻译过去。
    """
    x = _eval(args[0], panel, memo)
    if op == "CSRank":
        # 分母为当日非缺失个数，并列取平均名次；与 pandas rank(pct=True) 一致
        return x.rank(axis=1, pct=True)
    if op == "CSDemean":
        # 截面去均值：保留原始量纲，不做尺度归一（这是与 CSZScore 的唯一区别）
        cnt = x.notna().sum(axis=1)
        return x.sub(x.mean(axis=1), axis=0).mask(cnt < 2, np.nan)
    if op == "CSNeutral":
        # 行业中性 + 规模中性：市值字段是 OperatorSpec.extra_fields 声明的隐式字段，
        # 取数侧（fields_of）已把它带上；这里缺失说明调用方没按契约供数，直接报错。
        spec = OS.get_operator_spec("CSNeutral")
        size_field = (spec.extra_fields[0] if spec and spec.extra_fields else "$circ_mv")
        size = panel.get(size_field)
        if size is None:
            raise ValueError(
                f"CSNeutral 需要隐式字段 {size_field}（流通市值）参与规模中性化，"
                f"当前面板未提供；请按 fields_of(node) 供数"
            )
        group = _eval(args[1], panel, memo)
        return _cs_neutral(x, group, size, size_field)
    if op == "CSSizeNeutral":
        # 规模中性：第二个参数是显式市值字段（$circ_mv 或 $total_mv），不再隐式。
        size_field = args[1].field or "$circ_mv"
        size = _eval(args[1], panel, memo)
        return _cs_size_neutral(x, size, size_field)
    if op == "CSZScore":
        cnt = x.notna().sum(axis=1)
        mean = x.mean(axis=1)
        std = x.std(axis=1, ddof=1)
        out = x.sub(mean, axis=0).div(std.where(std > 0), axis=0)
        return out.mask(cnt < 2, np.nan)
    if op == "CSMedian":
        # 截面中位数中心化：抗极值优于 CSDemean（均值），保留原始量纲
        cnt = x.notna().sum(axis=1)
        return x.sub(x.median(axis=1), axis=0).mask(cnt < 2, np.nan)
    if op == "CSScale":
        # x / sum|x|：分母为 0（全零截面）时无定义，置 NaN
        den = x.abs().sum(axis=1)
        return x.div(den.where(den > 0), axis=0)
    if op == "CSWinsorize":
        # 缩尾：median ± n·1.4826·MAD（1.4826 使 MAD 与标准差同尺度）
        n_std = float(_const_float(args[1])) if len(args) > 1 else 3.0
        cnt = x.notna().sum(axis=1)
        med = x.median(axis=1)
        mad = (x.sub(med, axis=0)).abs().median(axis=1) * 1.4826
        lo = med - n_std * mad
        hi = med + n_std * mad
        out = x.clip(lower=lo, upper=hi, axis=0)
        # MAD 为 0（截面高度集中）时不截断，只把有效样本不足的行置 NaN
        return out.mask(cnt < 2, np.nan)

    group = _eval(args[1], panel, memo).reindex(index=x.index, columns=x.columns)
    if op in ("CSGroupDemean", "CSGroupZScore"):
        # 组内均值/标准差用 bincount 向量化（原逐组 where 循环 31 组约 600ms）
        mean, std, cnt = _group_stats(x, group)
        if op == "CSGroupDemean":
            # 组内去均值：保留原始量纲；单成员组置 NaN（否则恒为 0，属退化信号）
            return (x - mean).mask((cnt < 2) | x.isna())
        # 组内 zscore（ddof=1）：组内标准差 ≤0 或成员 <2 时无相对信息，置 NaN
        with np.errstate(divide="ignore", invalid="ignore"):
            out = (x - mean) / std.where(std > 0)
        return out.mask((cnt < 2) | x.isna())
    if op == "CSGroupBackfill":
        # 组内中位数回填缺失：只补 NaN，不动已有值；整组当日全缺失则保持 NaN。
        # 用长表 groupby(日期,组码).transform("median")，避免逐组循环。
        n_col = x.shape[1]
        long_df = pd.DataFrame({
            "v": x.to_numpy(dtype=float).ravel(),
            "g": group.to_numpy(dtype=float).ravel(),
            "t": np.repeat(x.index.to_numpy(), n_col),
        })
        # dropna=True：组码缺失的样本不参与回填（与逐组循环版跳过 NaN 组码一致）
        med_long = long_df.groupby(["t", "g"], dropna=True)["v"].transform("median")
        med = pd.DataFrame(med_long.to_numpy().reshape(x.shape),
                           index=x.index, columns=x.columns)
        return x.where(x.notna(), med)
    if op == "CSGroupRank":
        # 组内百分位排名：一次全局 lexsort + 并列段平均名次，纯 numpy 实现
        # （逐组 block.rank(axis=1) 在 31 组×800 列×1200 日约 3.6s，这里降到百毫秒级）。
        return _group_rank_pct(x, group)
    # 走到这里说明是未登记的分组算子，属实现遗漏，必须显式报错而不是静默返回空表
    raise NotImplementedError(f"未实现的分组截面算子: {op}")


def _eval_impl(node: Node, panel: Panel, memo: Optional[SubtreeCache] = None) -> pd.DataFrame:
    """递归求值实现；memo 透传给子节点以共享子树缓存。"""
    if node.field or node.const is not None:
        return _to_frame(node, panel)

    op = node.op
    args = node.args
    spec = OS.get_operator_spec(op)
    if spec is None or not spec.supported:
        raise NotImplementedError(f"求值器未登记算子: {op}")
    custom = OS.get_custom_evaluator(op)
    if custom is not None:
        return custom(node, panel, memo)

    if op == SAFE_DIV:
        # 分母为 0 → NaN（不是 inf，也不是 0）；分母本来缺失也保持 NaN。
        lc, rc = _is_pure_const(args[0]), _is_pure_const(args[1])
        if lc != rc:
            if lc:
                a, b = _const_float(args[0]), _eval(args[1], panel, memo)
            else:
                a, b = _eval(args[0], panel, memo), _const_float(args[1])
        else:
            a, b = _eval(args[0], panel, memo), _eval(args[1], panel, memo)
            a, b = _align2(a, b)
        with np.errstate(divide="ignore", invalid="ignore"):
            if isinstance(b, pd.DataFrame):
                return a / b.where(b != 0)
            den = b if b != 0 else float("nan")
            return a / den

    if op in CROSS_SECTION_OPS:
        return _eval_cross_section(op, args, panel, memo)

    if op in ARITH_OPS:
        lc, rc = _is_pure_const(args[0]), _is_pure_const(args[1])
        if lc != rc:
            # 一侧是纯常量：用标量广播，省掉整表常量节点与对齐
            if lc:
                a, b = _const_float(args[0]), _eval(args[1], panel, memo)
            else:
                a, b = _eval(args[0], panel, memo), _const_float(args[1])
        else:
            a, b = _eval(args[0], panel, memo), _eval(args[1], panel, memo)
            a, b = _align2(a, b)
        with np.errstate(divide="ignore", invalid="ignore"):
            if op == "+":
                return a + b
            if op == "-":
                return a - b
            if op == "*":
                return a * b
            return a / b

    if op == "Sma":
        # 通达信/聚宽 Sma(X,N,M)：Y_t = (M*X_t + (N-M)*Y_{t-1})/N，首值以首个有效 X 初始化；
        # X 缺失时沿用上一期递推值（carry_last_on_nan），尚未出现有效值前保持 NaN。
        x = _eval(args[0], panel, memo)
        n = int(args[1].const)
        m = int(args[2].const)
        alpha = float(m) / float(n)
        arr = x.to_numpy(dtype=float)
        out = np.full(arr.shape, np.nan, dtype=float)
        prev = np.full(arr.shape[1], np.nan, dtype=float)
        for t in range(arr.shape[0]):
            row = arr[t]
            valid = np.isfinite(row)
            has_prev = np.isfinite(prev)
            seed = valid & ~has_prev
            cont = valid & has_prev
            prev[seed] = row[seed]
            prev[cont] = alpha * row[cont] + (1.0 - alpha) * prev[cont]
            out[t] = prev
        return pd.DataFrame(out, index=x.index, columns=x.columns)

    if op == "SumIf":
        # SumIf(cond, x, w)：窗口内条件成立时对 x 求和。缺失条件视为不成立（与
        # CountIf 的 false_on_nan 口径一致），避免 NaN 条件把整窗求和拉成 NaN。
        cond = _eval(args[0], panel, memo)
        x = _eval(args[1], panel, memo)
        if args[2].const is None:
            raise ValueError("SumIf 的窗口参数必须解析为常量")
        w = int(args[2].const)
        cond = cond.reindex(index=x.index, columns=x.columns)
        hit = x.where(cond.fillna(0) != 0)
        return hit.rolling(w, min_periods=1).sum()

    if op == "Hump":
        # 抑噪平滑：不属时序窗口族（无窗口参数），单独分派，避免进入 TS_WINDOW 分支
        # 后被强制要求 args[1] 是窗口常量而崩掉。
        if args[1].const is None:
            raise ValueError("Hump 的阈值必须解析为常量")
        return _hump(_eval(args[0], panel, memo), float(args[1].const))

    if op in TS_WINDOW_OPS:
        if len(args) < 2:
            # 单参 Rank(x) 是研报"截面排名"的写法，而这里 Rank 是滚动排名；
            # 以前直接 args[1] 触发 IndexError，错误信息看不出根因，现明确指向 CSRank。
            hint = "；截面排名请改用 CSRank(x)" if op == "Rank" else ""
            raise ValueError(f"{op} 需要 (x, 窗口) 两个参数{hint}")
        x = _eval(args[0], panel, memo)
        if args[1].const is None:
            raise ValueError(f"{op} 的窗口参数必须解析为常量")
        w = int(args[1].const)
        if op == "Ref":
            if w < 0:
                raise ValueError(f"禁止负偏移 Ref（未来函数风险）: {w}")
            return x.shift(w)
        if op == "Delta":
            return x - x.shift(w)
        roll = x.rolling(w, min_periods=1)  # 与 qlib Rolling(min_periods=1) 一致：允许不完整窗口
        if op == "Mean":
            return roll.mean()
        if op == "Std":
            # qlib Std 使用样本标准差（ddof=1）；高风险数值列使用中心化稳定算法。
            return _rolling_std_stable(x, w)
        if op == "Sum":
            return roll.sum()
        if op == "Max":
            return roll.max()
        if op == "Min":
            return roll.min()
        if op in ("Skew", "Kurt"):
            return roll.skew() if op == "Skew" else roll.kurt()
        if op == "EMA":
            # 与 qlib 对齐：ewm(span=w, min_periods=1).mean()，adjust 取 pandas 默认 True
            # （2026-12-15 读源码确认；写成 adjust=False 会与 qlib 差 0.6% 量级）
            return x.ewm(span=w, min_periods=1).mean()
        if op == "Med":
            return roll.median()
        if op == "WMA":
            return _rolling_wma(x, w)
        if op == "Resi":
            return _rolling_resi(x, w)
        if op == "Rsquare":
            return _rolling_rsquare(x, w)
        if op == "Rank":
            # 语义与 qlib 的 Rolling.rank(pct=True) 完全一致（2026-12-14 实测锁定）：
            # 分母为窗口内非缺失个数，并列取 average 排名。曾用 (x <= 当日x).mean()
            # （method="max"）与 qlib 最大差 0.25，已废弃。
            # 性能：pandas Rolling.rank 为 0.14s/条，这里是 0.02s 量级（bench 实测）。
            return _rolling_rank_pct(x, w)
        if op == "PctChange":
            # x / Ref(x, w) - 1；分母为 0 或缺失 → NaN（价格类字段不会为 0，
            # 但比率/差值类字段可能为 0，必须显式挡住，否则得到 ±inf）
            prev = x.shift(w)
            with np.errstate(divide="ignore", invalid="ignore"):
                return (x / prev.where(prev != 0)) - 1.0
        if op == "Var":
            # 样本方差（ddof=1），与 Std 同口径：Var = Std^2，排序完全等同
            return roll.var(ddof=1)
        if op == "CountIf":
            # 窗口内条件成立天数；缺失视为条件不成立（不参与计数），min_periods=1
            hit = (x.notna() & x.ne(0)).astype(float)
            return hit.rolling(w, min_periods=1).sum()
        if op == "DecayLinear":
            return _rolling_decay_linear(x, w)
        if op == "Product":
            return _rolling_product(x, w)
        if op == "Mad":
            return _rolling_mad(x, w)
        if op == "ZScore":
            # (x - Mean) / Std(ddof=1)；Std 为 0（窗口内全等）时无定义，置 NaN
            mean = roll.mean()
            std = _rolling_std_stable(x, w)
            with np.errstate(divide="ignore", invalid="ignore"):
                return (x - mean) / std.where(std > 0)
        if op == "TsScale":
            # 窗口 min-max 归一：(x - Min) / (Max - Min)，与 WQ ts_scale 同口径
            rmin, rmax = roll.min(), roll.max()
            span = rmax - rmin
            with np.errstate(divide="ignore", invalid="ignore"):
                return (x - rmin) / span.where(span > 0)
        if op == "AvgDiff":
            # x - Mean(x, w)：偏离度，等价 Mean 与减法的组合（仅做定义复现）
            return x - roll.mean()
        if op == "Sequence":
            # 条件连续成立天数，缺失视为不成立
            return _rolling_sequence(x, w)
        if op == "TsBackfill":
            # 用最近 w 天内有效值回填缺失（WQ ts_backfill 的受限版）；更早的空洞保持 NaN
            return x.ffill(limit=w)
        if op == "Quantile":
            # 与 qlib Quantile 一致：rolling(w, min_periods=1).quantile(q)
            q = float(args[2].const) if len(args) > 2 and args[2].const is not None else 0.5
            return roll.quantile(q)

    if op in IDX_OPS:
        # qlib 语义：返回窗口内极值的位置 + 1（argmax/argmin + 1，1 起，NaN 参与比较）
        x = _eval(args[0], panel, memo)
        w = int(args[1].const)
        return _rolling_idx_extreme(x, w, is_max=(op == "IdxMax"))

    if op in TS_PAIR_OPS:
        a, b = _eval(args[0], panel, memo), _eval(args[1], panel, memo)
        a, b = _align2(a, b)
        w = int(args[2].const)
        roll = a.rolling(w, min_periods=1)  # 与 qlib PairRolling(min_periods=1) 一致
        if op == "Beta":
            # Beta(x, y, w) = Cov(x, y) / Var(y)：对 y 的滚动暴露，不做尺度归一。
            # Var(y) 为 0 或样本不足 → NaN（除以 0 会得到 ±inf，不是有效暴露度）。
            cov = roll.cov(b)
            var_b = b.rolling(w, min_periods=1).var(ddof=1)
            with np.errstate(divide="ignore", invalid="ignore"):
                return cov / var_b.where(var_b > 0)
        if op == "Cov":
            return roll.cov(b)
        res = roll.corr(b)
        # qlib Corr 会把任一侧滚动标准差≈0 的位置置 NaN（atol=2e-5）
        zero = (np.isclose(a.rolling(w, min_periods=1).std(), 0, atol=2e-5)
                | np.isclose(b.rolling(w, min_periods=1).std(), 0, atol=2e-5))
        return res.mask(zero)

    if op in TS_SLOPE_OPS:
        return _rolling_slope(_eval(args[0], panel, memo), int(args[1].const))

    if op in UNARY_OPS:
        x = _eval(args[0], panel, memo)
        with np.errstate(divide="ignore", invalid="ignore"):
            if op == "Abs":
                return x.abs()
            if op == "Log":
                return np.log(x.where(x > 0))
            if op == "Sqrt":
                # 定义域要求非负：负值一律 NaN（不是复数，也不是 0）
                return np.sqrt(x.where(x >= 0))
            return np.sign(x)

    if op in POWER_OPS:
        # 指数通常是常量：标量广播，免掉整表常量节点（Power($close, 2) 高频路径）
        if _is_pure_const(args[1]) and not _is_pure_const(args[0]):
            a, b = _eval(args[0], panel, memo), _const_float(args[1])
        else:
            a, b = _eval(args[0], panel, memo), _eval(args[1], panel, memo)
            a, b = _align2(a, b)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            if op == "SignedPower":
                # Alpha101 signed power：sign(x)·|x|^e，保留符号，指数 <1 时压缩尾部
                return np.sign(a) * np.abs(a) ** b
            return a ** b

    if op == "If":
        cond = _eval(args[0], panel, memo)
        a = _eval(args[1], panel, memo)
        b = _eval(args[2], panel, memo)
        # 三者共同对齐，避免 a/b 各自与 cond 对齐后形状不一致；同轴时跳过 union/reindex
        if (cond.index.equals(a.index) and a.index.equals(b.index)
                and cond.columns.equals(a.columns) and a.columns.equals(b.columns)):
            idx, cols = cond.index, cond.columns
        else:
            idx = cond.index.union(a.index).union(b.index)
            cols = cond.columns.union(a.columns).union(b.columns)
            cond, a, b = (x.reindex(index=idx, columns=cols) for x in (cond, a, b))
        # qlib 语义：np.where(cond, a, b)，条件 NaN 视为真（取左）
        mask = cond.to_numpy() != 0
        out = np.where(mask, a.to_numpy(), b.to_numpy())
        return pd.DataFrame(out, index=idx, columns=cols)

    if op in ("Greater", "Less"):
        # qlib: np.maximum / np.minimum，逐元素取大取小；同轴时跳过 union/reindex
        a, b = _eval(args[0], panel, memo), _eval(args[1], panel, memo)
        av, bv, idx, cols = _arrays2(a, b)
        out = np.maximum(av, bv) if op == "Greater" else np.minimum(av, bv)
        return pd.DataFrame(out, index=idx, columns=cols)

    if op in ("Gt", "Lt", "Ge", "Le", "Neq", "Eq"):
        a, b = _eval(args[0], panel, memo), _eval(args[1], panel, memo)
        av, bv, idx, cols = _arrays2(a, b)
        if op == "Neq":
            # 任一侧缺失视为不成立，否则 NaN != x 恒为 True 会污染截面
            raw = (av != bv) & np.isfinite(av) & np.isfinite(bv)
        elif op == "Eq":
            # 语义复现用：两侧均为有限且相等 → 1，否则 0（缺失视为不成立）。
            # 只有 0/1 两档，单独使用必然被"取值过少"门淘汰，请套长窗累加。
            raw = (av == bv) & np.isfinite(av) & np.isfinite(bv)
        else:
            raw = {"Gt": av > bv, "Lt": av < bv,
                   "Ge": av >= bv, "Le": av <= bv}[op]
        # qlib 用 np.greater 等，NaN 参与比较结果为 False（不是 NaN），故不置 NaN
        return pd.DataFrame(raw.astype(float), index=idx, columns=cols)

    if op == "Not":
        # 布尔取反：非零 → 0，零与缺失 → 1（nan_policy=false_on_nan 的一致延伸）
        x = _eval(args[0], panel, memo)
        return (x.eq(0) | x.isna()).astype(float)

    if op in ("And", "Or"):
        a, b = _eval(args[0], panel, memo), _eval(args[1], panel, memo)
        av, bv, idx, cols = _arrays2(a, b)
        avb, bvb = av != 0, bv != 0
        res = (avb & bvb) if op == "And" else (avb | bvb)
        return pd.DataFrame(res.astype(float), index=idx, columns=cols)

    raise NotImplementedError(f"求值器未实现算子: {op}")


def evaluate(node: Node, panel: Panel, memo: Optional[SubtreeCache] = None) -> pd.DataFrame:
    """本地向量化求值，返回宽表 (index=datetime, columns=instrument)。

    入参:
        node: 已解析的 AST
        panel: 字段 → 宽表
        memo: 可选子树缓存；批量求值时传入同一个实例可复用公共子树结果。
    注意:
        inf 统一置 NaN；全 NaN 列保留（由下游覆盖率门槛淘汰）。
    """
    out = _eval(node, panel, memo)
    return _sanitize_inf(out)


def to_series(wide: pd.DataFrame) -> pd.Series:
    """宽表 → (instrument, datetime) MultiIndex Series，与既有标签/因子面板对齐。

    出参顺序: 先按 instrument 升序、再按 datetime 升序（等价 sort_index 结果）。
    注意:
        NaN 一律保留（对应 stack(future_stack=True) 语义）。
        快路径: index/columns 均单调递增、columns 无重复且列 dtype 全为 float64 时，
        目标顺序本就等于"转置后按行扁平"，直接构造 MultiIndex 而无需 stack + 全量比较排序
        （实测单条省约 60ms）；条件不满足时回退原实现，结果逐位一致。
    """
    if (wide.index.is_monotonic_increasing and wide.columns.is_monotonic_increasing
            and wide.columns.is_unique and len(wide.columns) > 0
            and all(dt == np.float64 for dt in wide.dtypes)):
        vals = wide.to_numpy(copy=False).T.ravel()
        idx = pd.MultiIndex.from_product(
            [wide.columns, wide.index], names=["instrument", "datetime"])
        return pd.Series(vals, index=idx, name="value")
    try:
        s = wide.stack(future_stack=True)  # pandas>=2.1 新实现，保留 NaN
    except TypeError:  # 兼容旧版本
        s = wide.stack(dropna=False)
    s.index = s.index.set_names(["datetime", "instrument"])
    s = s.swaplevel().sort_index()
    return s.rename("value")

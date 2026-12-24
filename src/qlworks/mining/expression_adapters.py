"""表达式后端适配边界：本地（原生）、Qlib 与 DuckDB。

本模块是"哪个后端能执行这条表达式"的唯一判定点：路由依据是
OperatorSpec（qlib_supported / duckdb_support），不是关键字黑名单。
适配器显式返回实际使用的后端、语义版本与回退原因，禁止把语义不一致的
结果当成同一后端静默混用。

[三个后端的能力边界]
    native   自研 AST 求值器：全部算子（含截面算子、跨资产状态）
    duckdb   AST → SQL 结构化编译：仅 translate 子集 + 非嵌套窗口
    qlib     AST → qlib 表达式文本：仅 qlib_supported=True 的算子

[纪律]
    1) 不认识的算子一律抛 BackendUnsupportedError，不做"猜一个"。
    2) 回退必须带 fallback_reason，调用方不得吞掉。
    3) semantics_id 随结果返回，用于判定两次计算是否同一口径。
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Iterable, Iterator, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

from qlworks.mining import grammar as G
from qlworks.mining import operator_spec as OS


class BackendUnsupportedError(ValueError):
    """后端明确拒绝执行某表达式，调用方必须切换后端或显式处理。"""


@dataclass(frozen=True)
class AdapterResult:
    """后端编译/执行结果。

    入参:
        backend: 实际执行后端（native/qlib/duckdb）。
        expression: 对应后端表达式文本（native 为空）。
        fallback_reason: 从首选后端回退的原因；无回退为空。
        semantics_id: 表达式语义版本摘要；算子口径变化时随之变化。
        lookback: 该表达式需要的历史交易日数（由 AST 静态推断）。
    注意:
        调用方不得忽略 fallback_reason，否则无法审计口径切换；
        semantics_id 不同的两次结果不具备可比性。
    """

    backend: str
    expression: str
    fallback_reason: str = ""
    semantics_id: str = ""
    lookback: int = 0


def _walk(node: G.Node) -> Iterator[G.Node]:
    """深度优先遍历 AST 节点。"""
    yield node
    for child in node.args:
        yield from _walk(child)


def _ops_of(node: G.Node) -> tuple[str, ...]:
    """按出现顺序去重返回表达式用到的算子名。"""
    seen: list[str] = []
    for item in _walk(node):
        if item.op and item.op not in seen:
            seen.append(item.op)
    return tuple(seen)


def semantics_id(node: G.Node) -> str:
    """表达式语义指纹：语言版本 + 每个算子的 NaN/预热契约。

    入参:
        node: 待判定语义的 AST。
    出参:
        12 位十六进制摘要。
    说明:
        只要算子集合、NaN 策略、预热语义任一变化，摘要就变；
        用它判断"这批 IC 和上一批是否同一口径"，比比对代码版本更直接。
    """
    parts = [G.GRAMMAR_VERSION, G.AST_SCHEMA_VERSION]
    for op in _ops_of(node):
        spec = OS.get_operator_spec(op)
        if spec is None:
            parts.append(f"{op}:unknown")
            continue
        parts.append(
            f"{op}:{spec.nan_policy}:{spec.warmup}:{spec.arity}:{spec.output_type}"
        )
    payload = "|".join(parts)
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:12]


# ───────────────────────────── 原生后端 ─────────────────────────────


class LocalAdapter:
    """原生后端：复用 grammar 的宽表向量化求值器。"""

    name = "native"

    def evaluate(
        self,
        node: G.Node,
        panel: Mapping[str, pd.DataFrame],
        memo: Optional[G.SubtreeCache] = None,
    ) -> pd.DataFrame:
        """本地求值 AST，返回宽表 DataFrame。"""
        return G.evaluate(node, dict(panel), memo=memo)

    def compile(
        self,
        node: G.Node,
        registry: Optional[Mapping[str, G.FieldMeta]] = None,
    ) -> AdapterResult:
        """原生后端无编译产物，返回回看与语义信息。"""
        return AdapterResult(
            backend=self.name,
            expression="",
            semantics_id=semantics_id(node),
            lookback=G.longest_back_rolling(node),
        )


# ───────────────────────────── Qlib 后端 ─────────────────────────────


class QlibAdapter:
    """Qlib 后端：编译为 qlib 表达式文本，可选真跑 qlib 取数比对。"""

    name = "qlib"

    def compile(
        self,
        node: G.Node,
        registry: Optional[Mapping[str, G.FieldMeta]] = None,
    ) -> AdapterResult:
        """返回规范 qlib 表达式；不支持算子显式拒绝。"""
        for item in _walk(node):
            if not item.op:
                continue
            spec = OS.get_operator_spec(item.op)
            if spec is None:
                raise BackendUnsupportedError(f"QlibAdapter 未登记算子: {item.op}")
            if not spec.qlib_supported:
                raise BackendUnsupportedError(f"QlibAdapter 不支持算子: {item.op}")
            if item.op == "Ref":
                # 后端编译链路也必须拦截负偏移/非常量 Ref，不能只靠调用方先跑 G.validate
                off = G._is_int_const(item.args[1]) if len(item.args) > 1 else None  # noqa: SLF001
                if off is None or off < 0:
                    raise BackendUnsupportedError(
                        f"QlibAdapter 禁止负偏移或非常量 Ref（未来函数防护）: {off}"
                    )
        return AdapterResult(
            backend=self.name,
            expression=G.to_qlib(node),
            semantics_id=semantics_id(node),
            lookback=G.longest_back_rolling(node),
        )

    def evaluate(
        self,
        node: G.Node,
        instruments: Sequence[str],
        start: str,
        end: str,
        fetch_start: Optional[str] = None,
    ) -> pd.DataFrame:
        """调用 qlib 真实执行表达式，返回宽表（index=datetime, columns=instrument）。

        入参:
            node: 因子 AST。
            instruments: 股票代码列表（小写，内部转 qlib 大写）。
            start/end: 结果区间。
            fetch_start: 拉取起点；None 时按最长回看自动前推。
        出参:
            宽表 DataFrame（列名统一小写）。
        异常:
            BackendUnsupportedError：算子不可由 qlib 表达。
            ImportError：当前环境未安装 qlib。
        注意:
            该方法是"跨后端对拍"的参照实现：结果应与 LocalAdapter 一致，
            预热区差异必须单独排除后再比较。
        """
        compiled = self.compile(node)
        import qlib  # 延迟导入，测试环境可跳过
        from qlib.config import REG_CN
        from qlib.data import D

        from qlworks.config import QLIB_DATA_DIR

        try:
            qlib.init(provider_uri=str(QLIB_DATA_DIR), region=REG_CN,
                      joblib_backend="threading", maxtasksperchild=1)
        except Exception:
            pass
        warm = fetch_start or (
            pd.Timestamp(start)
            - pd.Timedelta(days=int(G.back_rolling_days(node) or 0) + 30)
        ).strftime("%Y-%m-%d")
        codes = [str(c).upper() for c in instruments]
        raw = D.features(codes, [compiled.expression], warm, end)
        if raw is None or raw.empty:
            return pd.DataFrame()
        if isinstance(raw.columns, pd.MultiIndex):
            raw.columns = [c[0] for c in raw.columns]
        wide = raw[compiled.expression].unstack("instrument").sort_index()
        wide.columns = [str(c).lower() for c in wide.columns]
        return wide.loc[wide.index >= pd.Timestamp(start)]


# ───────────────────────────── DuckDB 后端 ─────────────────────────────

# AST 可直接编译为单条 SELECT 的算子集合；不在此表的算子一律回退或拒绝。
_SQL_WINDOW_OPS = {
    "Mean": "AVG", "Std": "STDDEV", "Sum": "SUM", "Min": "MIN", "Max": "MAX",
}
_SQL_SCALAR_OPS = {"Abs": "ABS", "Sign": "SIGN"}
_PARTITION = "PARTITION BY ts_code ORDER BY trade_date"


def _window_frame(window: int) -> str:
    """窗口聚合的 ROWS 帧：含当前行在内的 window 行，与 min_periods=1 一致。"""
    return f"ROWS BETWEEN {int(window) - 1} PRECEDING AND CURRENT ROW"


def _has_window(node: G.Node) -> bool:
    """判断子树是否含需要窗口函数的算子（用于拦截嵌套窗口）。

    判定依据来自 OperatorSpec.window_arg，与登记表同源；Ref/Delta 走 LAG，
    同样是窗口函数，一并算作窗口算子。
    """
    for item in _walk(node):
        if item.op in ("Ref", "Delta"):
            return True
        spec = OS.get_operator_spec(item.op) if item.op else None
        if spec is not None and spec.window_arg is not None:
            return True
    return False


def sql_from_ast(node: G.Node) -> str:
    """把 AST 结构化编译为 DuckDB SQL（单条 SELECT 的标量表达式）。

    入参:
        node: 因子 AST（字段名按 ``$name`` 书写）。
    出参:
        SQL 表达式字符串，可直接嵌入 ``SELECT ... FROM _panel``。
    异常:
        BackendUnsupportedError：含未翻译算子、嵌套窗口、未来引用或类别字段。
    注意:
        与旧的正则翻译相比：只走 AST、窗口帧由节点类型决定、嵌套窗口显式拒绝，
        不会产生"半翻译残留"的静默错误。除零统一用 NULLIF 转 NULL（下游转 NaN）。
    """
    fields = sorted(G.fields_of(node))
    registry = G.load_registry()
    for field in fields:
        meta = registry.get(field)
        if meta is not None and meta.is_categorical:
            raise BackendUnsupportedError(f"DuckDB 不支持类别字段: {field}")

    def compile_node(n: G.Node) -> str:
        if n.field:
            return n.field.lstrip("$")
        if n.const is not None:
            return G._fmt_num(n.const)  # noqa: SLF001 与文本口径保持同一数值格式
        op, args = n.op, n.args
        if op == "Ref":
            off = G._is_int_const(args[1])  # noqa: SLF001
            if off is None or off < 0:
                raise BackendUnsupportedError("DuckDB 不支持负偏移 Ref")
            if off == 0:
                return compile_node(args[0])
            if _has_window(args[0]):
                raise BackendUnsupportedError(
                    "Ref 的参数含窗口算子，单条 SELECT 不支持嵌套窗口")
            inner = compile_node(args[0])
            return f"LAG({inner}, {off}) OVER ({_PARTITION})"
        if op == "Delta":
            off = G._is_int_const(args[1])  # noqa: SLF001
            if off is None or off < 0:
                raise BackendUnsupportedError("DuckDB 不支持负偏移 Delta")
            if _has_window(args[0]):
                raise BackendUnsupportedError(
                    "Delta 的参数含窗口算子，单条 SELECT 不支持嵌套窗口")
            inner = compile_node(args[0])
            return f"({inner} - LAG({inner}, {off}) OVER ({_PARTITION}))"
        if op in _SQL_WINDOW_OPS:
            win = G._is_int_const(args[1])  # noqa: SLF001
            if win is None or win <= 0:
                raise BackendUnsupportedError(f"{op} 窗口必须是正整数常量")
            inner = args[0]
            if _has_window(inner):
                raise BackendUnsupportedError(
                    f"{op} 的参数含窗口算子，单条 SELECT 不支持嵌套窗口")
            func = _SQL_WINDOW_OPS[op]
            return (f"{func}({compile_node(inner)}) OVER "
                    f"({_PARTITION} {_window_frame(win)})")
        if op in _SQL_SCALAR_OPS:
            return f"{_SQL_SCALAR_OPS[op]}({compile_node(args[0])})"
        if op == "Log":
            # 原生口径 np.log(x.where(x > 0))：非正值与缺失一律 NaN，不能用 LN 直接算，
            # 否则 LN(0) 得到 -inf、LN(负) 直接报错。
            inner = compile_node(args[0])
            return f"(CASE WHEN ({inner}) > 0 THEN LN({inner}) ELSE NULL END)"
        if op == "Cov":
            win = G._is_int_const(args[2])  # noqa: SLF001
            if win is None or win <= 0:
                raise BackendUnsupportedError("Cov 窗口必须是正整数常量")
            left, right = args[0], args[1]
            if _has_window(left) or _has_window(right):
                raise BackendUnsupportedError("Cov 的参数含窗口算子，单条 SELECT 不支持嵌套窗口")
            # 样本协方差（ddof=1）与 pandas rolling.cov(min_periods=1) 一致；
            # 有效配对 <2 时 COVAR_SAMP 返回 NULL，与 pandas 的 NaN 对齐。
            return (f"COVAR_SAMP({compile_node(right)}, {compile_node(left)}) "
                    f"OVER ({_PARTITION} {_window_frame(win)})")
        if op == "Slope":
            win = G._is_int_const(args[1])  # noqa: SLF001
            if win is None or win <= 0:
                raise BackendUnsupportedError("Slope 窗口必须是正整数常量")
            inner = args[0]
            if _has_window(inner):
                raise BackendUnsupportedError(
                    "Slope 的参数含窗口算子，单条 SELECT 不支持嵌套窗口")
            # 回归自变量是 _t（窗口内交易日序号）。斜率对自变量平移不变，
            # 故绝对序号与原生"距当前日间隔"等价；缺失行由 REGR_SLOPE 自动成对剔除。
            return (f"REGR_SLOPE({compile_node(inner)}, _t) "
                    f"OVER ({_PARTITION} {_window_frame(win)})")
        if op == "Power":
            return f"POWER({compile_node(args[0])}, {compile_node(args[1])})"
        if op in ("+", "-", "*"):
            return f"({compile_node(args[0])} {op} {compile_node(args[1])})"
        if op in ("/", G.SAFE_DIV):
            # 除零 → NULL（等价原生后端的 NaN），不使用 DuckDB 的报错语义
            return (f"({compile_node(args[0])} / "
                    f"NULLIF({compile_node(args[1])}, 0))")
        if op in ("Greater", "Less"):
            # 不能用 GREATEST/LEAST：DuckDB 会忽略 NULL 取另一侧，原生后端是 NaN 传播，
            # 会让含缺失的样本在深评与快筛得到不同值。显式走 CASE 保留 NaN 语义。
            left, right = compile_node(args[0]), compile_node(args[1])
            keep = ">=" if op == "Greater" else "<="
            return (f"(CASE WHEN ({left}) IS NULL OR ({right}) IS NULL THEN NULL "
                    f"WHEN ({left}) {keep} ({right}) THEN ({left}) ELSE ({right}) END)")
        raise BackendUnsupportedError(f"DuckDB 未支持算子: {op}")

    return compile_node(node)


class DuckDBAdapter:
    """DuckDB 后端：AST → SQL 结构化编译，可回退 Qlib 并可内存求值。"""

    name = "duckdb"

    def compile(
        self,
        node: G.Node,
        registry: Optional[Mapping[str, G.FieldMeta]] = None,
    ) -> AdapterResult:
        """编译为 DuckDB SQL，或返回带原因的 Qlib 安全回退。

        入参:
            node: 待编译 AST。
            registry: 可选字段注册表（季频字段判定）。
        出参:
            backend=duckdb 时 expression 为 SQL；回退时 backend=qlib。
        异常:
            BackendUnsupportedError：算子被 OperatorSpec 标记 reject（如截面算子），
            或既不能走 DuckDB 也不能走 Qlib。
        """
        fallback: list[str] = []
        has_window = False
        for item in _walk(node):
            if not item.op:
                continue
            spec = OS.get_operator_spec(item.op)
            if spec is None:
                raise BackendUnsupportedError(
                    f"DuckDBAdapter 未登记算子: {item.op}"
                )
            if spec.duckdb_support == "reject":
                raise BackendUnsupportedError(
                    f"DuckDBAdapter 明确拒绝算子: {item.op}"
                )
            if spec.duckdb_support == "fallback_qlib":
                fallback.append(f"算子 {item.op} 仅支持 Qlib 语义")
            if spec.window_arg is not None:
                has_window = True

        reg = dict(registry) if registry is not None else G.load_registry()
        quarter_fields = sorted(
            field for field in G.fields_of(node)
            if getattr(reg.get(field), "freq", "") == "q"
        )
        if quarter_fields and has_window:
            fallback.append(
                f"季频字段 {quarter_fields} 含窗口算子，DuckDB 需走既有 Qlib/forward-fill 口径"
            )
        if fallback:
            return self._qlib_fallback(node, fallback)

        try:
            sql = sql_from_ast(node)
        except BackendUnsupportedError as exc:
            return self._qlib_fallback(node, [f"DuckDB 结构化编译拒绝: {exc}"])
        return AdapterResult(
            backend=self.name,
            expression=sql,
            semantics_id=semantics_id(node),
            lookback=G.longest_back_rolling(node),
        )

    def _qlib_fallback(self, node: G.Node, reasons: Iterable[str]) -> AdapterResult:
        """构造带原因的 Qlib 回退结果；Qlib 也不支持时抛出。"""
        try:
            QlibAdapter().compile(node)
        except BackendUnsupportedError as exc:
            raise BackendUnsupportedError(
                "表达式既不能走 DuckDB 也不能走 Qlib: " + str(exc)
            ) from exc
        return AdapterResult(
            backend="qlib",
            expression=G.to_qlib(node),
            fallback_reason="；".join(dict.fromkeys(str(r) for r in reasons)),
            semantics_id=semantics_id(node),
            lookback=G.longest_back_rolling(node),
        )

    def evaluate(
        self,
        node: G.Node,
        panel: Mapping[str, pd.DataFrame],
        registry: Optional[Mapping[str, G.FieldMeta]] = None,
    ) -> pd.DataFrame:
        """在内存宽表上执行 DuckDB SQL，返回与本地求值同形状的宽表。

        入参:
            node: 待求值 AST。
            panel: 字段名到宽表 (index=datetime, columns=instrument) 的映射。
            registry: 可选字段元信息；用于季频等语义边界判断。
        出参:
            宽表 DataFrame；仅 backend=duckdb 时执行。
        异常:
            compile 回退 Qlib 或算子明确拒绝时抛出 BackendUnsupportedError。
            panel 缺少字段或 SQL 执行失败时向上抛出，避免静默返回差异结果。
        """
        result = self.compile(node, registry=registry)
        if result.backend != "duckdb":
            raise BackendUnsupportedError(
                f"表达式需回退 {result.backend}: {result.fallback_reason}"
            )
        fields = sorted(G.fields_of(node))
        missing = [field for field in fields if field not in panel]
        if missing:
            raise KeyError(f"DuckDBAdapter 面板缺少字段: {missing}")
        first = panel[fields[0]]
        idx = first.index
        cols = first.columns
        n_dates, n_cols = len(idx), len(cols)
        long = pd.DataFrame({
            "ts_code": np.tile(np.asarray(cols, dtype=str), n_dates),
            "trade_date": np.repeat(idx.to_numpy(), n_cols),
            # _t：每一 ts_code 内的交易日序号（0 起）。Slope 需要时间轴做回归自变量，
            # 而 SQL 无法在聚合参数里再开窗口，故由调用方把时间轴物化成列。
            "_t": np.repeat(np.arange(n_dates, dtype=float), n_cols),
        })
        for field in fields:
            wide = panel[field].reindex(index=idx, columns=cols)
            long[field.lstrip("$")] = wide.to_numpy(dtype=float).reshape(-1)

        import duckdb

        conn = duckdb.connect()
        conn.register("_panel", long)
        try:
            raw = conn.execute(
                f"SELECT ts_code, trade_date, {result.expression} AS value "
                "FROM _panel ORDER BY ts_code, trade_date"
            ).df()
        finally:
            conn.close()
        out = raw.pivot(index="trade_date", columns="ts_code", values="value")
        out.index = pd.to_datetime(out.index)
        out = out.reindex(index=idx, columns=[str(c) for c in cols])
        out.columns = cols
        out = out.astype(float)
        # 与本地 grammar.evaluate 的 _sanitize_inf 保持同一语义：
        # 正数/0 在 DuckDB 产生 inf，必须统一置 NaN；0/0 的 NaN 保留。
        return out.replace([np.inf, -np.inf], np.nan)


# ───────────────────────────── 注册中心 ─────────────────────────────


class AdapterRegistry:
    """后端注册中心：按 OperatorSpec 决定谁执行，禁止调用方自行拼回退链。

    入参:
        native/duckdb/qlib: 可注入的适配器实例（测试替身/加速用）。
    出参:
        resolve() 给后端名；compile() 给 AdapterResult；evaluate() 给结果宽表。
    边界:
        优先级默认 duckdb → qlib → native：单条求值 DuckDB 最快、原生最慢，
        只在表达式含"原生独有算子"（截面算子等）时才落到 native。
    异常:
        BackendUnsupportedError：没有任何后端能执行。
    注意:
        native 永远可用，因此"无法执行"只在显式禁用 native 时发生。
    """

    PRIORITY: tuple[str, ...] = ("duckdb", "qlib", "native")

    def __init__(self, native=None, duckdb=None, qlib=None):
        self.native = native or LocalAdapter()
        self.duckdb = duckdb or DuckDBAdapter()
        self.qlib = qlib or QlibAdapter()

    def _adapter(self, name: str):
        return {"native": self.native, "duckdb": self.duckdb, "qlib": self.qlib}[name]

    def native_only(self, node: G.Node) -> bool:
        """表达式是否只能由原生后端执行。

        判定：存在被 DuckDB 明确拒绝（reject）的算子，或存在 Qlib 不支持
        且 DuckDB 也无法翻译的算子。仅"Qlib 不支持但 DuckDB 可翻译"（如
        SafeDiv）不算原生独有——否则会白白放弃更快的 DuckDB 路径。
        """
        for item in _walk(node):
            if not item.op:
                continue
            spec = OS.get_operator_spec(item.op)
            if spec is None:
                continue
            if spec.duckdb_support == "reject":
                return True
            if not spec.qlib_supported and spec.duckdb_support != "translate":
                return True
        return False

    def resolve(self, node: G.Node) -> str:
        """返回首个能执行该表达式的后端名。"""
        if self.native_only(node):
            return "native"
        for name in self.PRIORITY:
            if name == "native":
                return "native"
            adapter = self._adapter(name)
            try:
                result = adapter.compile(node)
            except BackendUnsupportedError:
                continue
            if result.backend == name:
                return name
        return "native"

    def compile(self, node: G.Node, backend: Optional[str] = None,
                registry: Optional[Mapping[str, G.FieldMeta]] = None) -> AdapterResult:
        """编译到指定后端（None 表示按 resolve 自动选择）。"""
        name = backend or self.resolve(node)
        result = self._adapter(name).compile(node, registry=registry)
        if result.backend != name:
            raise BackendUnsupportedError(
                f"后端 {name} 未能执行该表达式（实际回退 {result.backend}: "
                f"{result.fallback_reason}）"
            )
        return result

    def evaluate(self, node: G.Node, panel: Optional[Mapping[str, pd.DataFrame]] = None,
                 backend: Optional[str] = None, memo=None) -> pd.DataFrame:
        """按后端执行并返回宽表；qlib 后端请直接调用 QlibAdapter.evaluate。"""
        name = backend or self.resolve(node)
        adapter = self._adapter(name)
        if name == "native":
            if panel is None:
                raise ValueError("native 后端需要 panel")
            return adapter.evaluate(node, panel, memo=memo)
        if name == "duckdb":
            if panel is None:
                raise ValueError("duckdb 后端需要 panel")
            return adapter.evaluate(node, panel)
        raise BackendUnsupportedError(
            "qlib 后端需要 instruments/start/end，请直接调用 QlibAdapter.evaluate"
        )
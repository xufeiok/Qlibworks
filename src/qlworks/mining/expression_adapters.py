"""表达式后端适配边界：本地、Qlib 与 DuckDB。

适配器显式返回实际使用的后端及回退原因，禁止把语义不一致的结果当成同一后端
静默混用。DuckDB 只执行 OperatorSpec 标记为 translate 且翻译器可验证的子集。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator, Mapping, Optional

import numpy as np
import pandas as pd

from qlworks.mining import grammar as G
from qlworks.mining import operator_spec as OS


class BackendUnsupportedError(ValueError):
    """后端明确拒绝执行某表达式，调用方必须切换后端或显式处理。"""


@dataclass(frozen=True)
class AdapterResult:
    """后端编译结果。

    入参:
        backend: 实际执行后端（qlib/duckdb）。
        expression: 对应后端表达式文本。
        fallback_reason: 从 DuckDB 回退 Qlib 时的原因；无回退为空。
    注意:
        调用方不得忽略 fallback_reason，否则无法审计口径切换。
    """

    backend: str
    expression: str
    fallback_reason: str = ""


def _walk(node: G.Node) -> Iterator[G.Node]:
    """深度优先遍历 AST 节点。"""
    yield node
    for child in node.args:
        yield from _walk(child)


class LocalAdapter:
    """复用 grammar 本地向量化求值器。"""

    def evaluate(
        self,
        node: G.Node,
        panel: Mapping[str, pd.DataFrame],
        memo: Optional[G.SubtreeCache] = None,
    ) -> pd.DataFrame:
        """本地求值 AST，返回宽表 DataFrame。"""
        return G.evaluate(node, dict(panel), memo=memo)


class QlibAdapter:
    """Qlib 表达式适配器；仅编译并验证算子具备 Qlib 语义。"""

    def compile(
        self,
        node: G.Node,
        registry: Optional[Mapping[str, G.FieldMeta]] = None,
    ) -> AdapterResult:
        """返回规范 Qlib 表达式；不支持算子显式拒绝。"""
        for item in _walk(node):
            if not item.op:
                continue
            spec = OS.get_operator_spec(item.op)
            if spec is None:
                raise BackendUnsupportedError(f"QlibAdapter 未登记算子: {item.op}")
            if not spec.qlib_supported:
                raise BackendUnsupportedError(f"QlibAdapter 不支持算子: {item.op}")
        return AdapterResult(backend="qlib", expression=G.to_qlib(node))


class DuckDBAdapter:
    """DuckDB 适配器；支持子集执行数值金样，其余显式回退或拒绝。"""

    def compile(
        self,
        node: G.Node,
        registry: Optional[Mapping[str, G.FieldMeta]] = None,
    ) -> AdapterResult:
        """编译为 DuckDB SQL，或返回带原因的 Qlib 安全回退。"""
        fallback: list[str] = []
        windows: list[int] = []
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
                windows.append(spec.window_arg)

        reg = dict(registry) if registry is not None else G.load_registry()
        quarter_fields = sorted(
            field for field in G.fields_of(node)
            if getattr(reg.get(field), "freq", "") == "q"
        )
        if quarter_fields and windows:
            fallback.append(
                f"季频字段 {quarter_fields} 含窗口算子，DuckDB 需走既有 Qlib/forward-fill 口径"
            )
        if fallback:
            return AdapterResult(
                backend="qlib",
                expression=G.to_qlib(node),
                fallback_reason="；".join(dict.fromkeys(fallback)),
            )

        from qlworks.evaluation.factor_store import FactorStore

        qlib_expr = G.to_qlib(node)
        sql = FactorStore._qlib_to_duckdb(qlib_expr)
        if not sql:
            return AdapterResult(
                backend="qlib",
                expression=qlib_expr,
                fallback_reason="DuckDB 翻译器无法保证该表达式的窗口/NaN 语义一致",
            )
        return AdapterResult(backend="duckdb", expression=str(sql))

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

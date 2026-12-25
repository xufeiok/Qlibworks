"""把中文 alpha 书写法（GTJA / WorldQuant 风格文本）机械翻译成 qlworks grammar 表达式。

[用途]
  因子库里有一批历史字典导入的条目，表达式写成 `Rank(x)^2`、`A == B`、`A & B`、
  `(a)./(b)`、`Vol` 等 alpha 惯例写法，原生引擎无法解析。本模块只做**可证明等价的
  机械映射**，把这类写法翻译成等价的算子函数式；无法机械还原的（内联变量、外部指数
  数据、递归 SELF、含中文说明）一律抛 `LegacyAlphaError`，不做语义猜测。

[映射表]
  `a ^ b`            -> Power(a, b)；指数恰为 0.5 时 -> Sqrt(a)
  `a == b`           -> Eq(a, b)
  `a > b` / `>=`     -> Gt(a, b) / Ge(a, b)
  `a < b` / `<=`     -> Lt(a, b) / Le(a, b)
  `a & b` / `&&`/AND -> And(a, b)
  `a | b` / `||`/OR  -> Or(a, b)
  `a .* b` / `a ./ b`-> `*` / `/`
  Ts_Min -> Min, Ts_Max -> Max, Ts_Rank -> Rank（均为时序窗口算子）
  Rank(x) -> CSRank(x)（alpha 惯例 Rank 指截面排名）
  Count(cond, w) -> CountIf(cond, w)
  Vol / VOL / volume -> $volume
  Decaylinear -> DecayLinear, DELAT -> Delta, Wma -> WMA
  隐式乘法 `A(B)` -> `A * B`

[不在范围内的写法]（抛异常，交人工处理）
  内联变量 DTM / DBM / LD / HD / TR / HGIH；外部数据 BANCHMARKINDEXCLOSE、SMB、HML；
  递归 SELF；REGRESI / REGBETA / FILTER 这类非本项目算子；含中文说明的残缺式。

[已知边界]
  翻译只保证"书写法等价"，**不保证**通过 `grammar.validate`：窗口白名单
  （仅 5/10/20/60/120/250）、复杂度上限（深度 ≤5、节点 ≤12）、字段注册表仍会独立裁决。
"""

from __future__ import annotations

import re
from typing import Optional

from qlworks.mining.operator_spec import operator_names

#: 合法算子集合，取自 operator_spec，避免与规格表漂移
OPS = {name for name in operator_names() if name[:1] not in "+-*/"}

#: 标识符改写（时序/写法别名 -> 本引擎算子），值为 `$field` 表示字段
IDENT_MAP = {
    "Vol": "$volume", "VOL": "$volume", "volume": "$volume",
    "Decaylinear": "DecayLinear", "DecayLinear": "DecayLinear",
    "DELAT": "Delta", "Delat": "Delta",
    "Wma": "WMA", "Sma": "Sma",
    "Count": "CountIf",
    "Ts_Min": "Min", "Ts_Max": "Max", "Ts_Rank": "Rank",
    "Ts_Sum": "Sum", "Ts_Mean": "Mean", "Ts_Std": "Std",
}

#: 需要显式拒绝的标识符：内联变量或外部数据，机械映射无法还原语义
REJECT_IDS = frozenset({
    "BANCHMARKINDEXCLOSE", "BANCHMARKINDEXOPEN", "BENCHMARKINDEXCLOSE",
    "SELF", "DTM", "DBM", "LD", "HD", "TR", "HGIH", "CLOS",
    "MKT", "SMB", "HML", "REGRESI", "REGBETA", "FILTER", "SEQUENCE",
})

_TOKEN_RE = re.compile(r"""
  (?P<num>\d+(?:\.\d+)?)
| (?P<field>\$[A-Za-z_][A-Za-z0-9_]*)
| (?P<ident>[A-Za-z_][A-Za-z0-9_]*)
| (?P<op><=|>=|==|&&|\|\||\.\/|\.\*|\^|&|\||>|<|\+|-|\*|/|\(|\)|,)
| (?P<ws>\s+)
""", re.VERBOSE)

_CMP_OPS = {"==": "Eq", ">": "Gt", "<": "Lt", ">=": "Ge", "<=": "Le"}
_AND_OPS = ("&", "&&", "AND")
_OR_OPS = ("|", "||", "OR")
_MUL_OPS = {"*": "*", ".*": "*", "/": "/", "./": "/"}


class LegacyAlphaError(Exception):
    """无法机械翻译（未知标识符、内联变量、外部数据、语法畸形等）。"""


def _tokenize(src: str) -> list[tuple[str, str]]:
    """切分记号；遇到未登记字符抛 LegacyAlphaError。

    入参:
        src: 待翻译的表达式文本。
    出参:
        [(kind, text)]，kind ∈ {num, field, ident, op}；空白已被丢弃。
    异常:
        LegacyAlphaError: 出现无法识别的字符。
    """
    pos, out = 0, []
    while pos < len(src):
        m = _TOKEN_RE.match(src, pos)
        if not m:
            raise LegacyAlphaError(f"无法识别字符 {src[pos]!r}（位置 {pos}）")
        pos = m.end()
        if m.lastgroup != "ws":
            out.append((m.lastgroup, m.group()))
    return out


class _Parser:
    """按 alpha 惯例优先级的递归下降解析器，直接产出 grammar 表达式文本。

    优先级（低→高）: `|` < `&` < 比较 < `+ -` < `* /`（含隐式乘法） < 一元负 < `^`（右结合）
    """

    def __init__(self, tokens: list[tuple[str, str]]):
        self._t = tokens
        self._i = 0

    def _peek(self) -> Optional[tuple[str, str]]:
        return self._t[self._i] if self._i < len(self._t) else None

    def _take(self, want: Optional[str] = None) -> tuple[str, str]:
        tok = self._peek()
        if tok is None:
            raise LegacyAlphaError("表达式提前结束")
        if want is not None and tok[1] != want:
            raise LegacyAlphaError(f"期望 {want!r}，实际 {tok[1]!r}")
        self._i += 1
        return tok

    def _is_call(self) -> bool:
        nxt = self._t[self._i + 1] if self._i + 1 < len(self._t) else None
        return bool(nxt and nxt[1] == "(")

    def parse(self) -> str:
        node = self._p_or()
        if self._peek() is not None:
            raise LegacyAlphaError(f"多余内容 {self._peek()[1]!r}")
        return node

    def _p_or(self) -> str:
        node = self._p_and()
        while self._peek() and self._peek()[1] in _OR_OPS:
            self._take()
            node = f"Or({node}, {self._p_and()})"
        return node

    def _p_and(self) -> str:
        node = self._p_cmp()
        while self._peek() and self._peek()[1] in _AND_OPS:
            self._take()
            node = f"And({node}, {self._p_cmp()})"
        return node

    def _p_cmp(self) -> str:
        node = self._p_add()
        tok = self._peek()
        if tok and tok[1] in _CMP_OPS:
            op = _CMP_OPS[self._take()[1]]
            node = f"{op}({node}, {self._p_add()})"
        return node

    def _p_add(self) -> str:
        node = self._p_mul()
        while self._peek() and self._peek()[1] in ("+", "-"):
            op = self._take()[1]
            node = f"{node} {op} {self._p_mul()}"
        return node

    def _p_mul(self) -> str:
        node = self._p_unary()
        while True:
            tok = self._peek()
            if tok is None:
                break
            if tok[1] in _MUL_OPS:
                op = _MUL_OPS[self._take()[1]]
                node = f"{node} {op} {self._p_unary()}"
            elif tok[1] == "(":
                # 隐式乘法：(A)(B) / A(B)
                node = f"{node} * {self._p_unary()}"
            elif tok[0] == "ident" and tok[1] not in REJECT_IDS and self._is_call():
                # 隐式乘法：)Name( -> ) * Name(
                node = f"{node} * {self._p_unary()}"
            else:
                break
        return node

    def _p_unary(self) -> str:
        if self._peek() and self._peek()[1] == "-":
            self._take()
            return f"(-1 * {self._p_unary()})"
        return self._p_pow()

    def _p_pow(self) -> str:
        base = self._p_atom()
        if self._peek() and self._peek()[1] == "^":
            self._take()
            exp = self._p_unary()          # 幂右结合
            return f"Sqrt({base})" if exp.strip() == "0.5" else f"Power({base}, {exp})"
        return base

    def _p_atom(self) -> str:
        tok = self._peek()
        if tok is None:
            raise LegacyAlphaError("缺少操作数")
        kind, val = tok
        if kind == "num":
            self._take()
            return val
        if kind == "field":
            self._take()
            return val
        if val == "(":
            self._take()
            inner = self._p_or()
            self._take(")")
            return f"({inner})"
        if kind == "ident":
            self._take()
            if val in REJECT_IDS:
                raise LegacyAlphaError(f"标识符 {val} 无法机械映射（内联变量/外部数据）")
            name = IDENT_MAP.get(val, val)
            if name.startswith("$"):
                return name
            if name in OPS:
                if self._peek() and self._peek()[1] == "(":
                    self._take("(")
                    args = [self._p_or()]
                    while self._peek() and self._peek()[1] == ",":
                        self._take(",")
                        args.append(self._p_or())
                    self._take(")")
                    return f"{name}({', '.join(args)})"
                return name
            raise LegacyAlphaError(f"未知标识符 {val}")
        raise LegacyAlphaError(f"意外的记号 {val!r}")


def translate(src: str) -> str:
    """把一条 legacy alpha 表达式翻译成等价的 grammar 表达式文本。

    入参:
        src: 原始表达式（alpha 书写法，可带结尾分号或首尾空白）。
    出参:
        可直接交给 `grammar.parse` 的表达式字符串。
    异常:
        LegacyAlphaError: 含中文说明、未知标识符、内联变量/外部数据、语法畸形等无法机械翻译的情况。
    注意:
        只保证书写法等价，不保证通过 `grammar.validate`（窗口白名单/复杂度/字段注册表独立裁决）。
    """
    text = src.strip()
    if text.endswith(";"):
        text = text[:-1].strip()
    if re.search(r"[\u4e00-\u9fff]", text):
        raise LegacyAlphaError("含中文说明文字，无法机械翻译")
    # 先把 Ts_Rank 保护起来，再把裸 Rank 统一成截面排名（alpha 惯例）
    text = re.sub(r"Ts_Rank\b", "__TSRANK__", text)
    text = re.sub(r"Rank\b", "CSRank", text)
    text = text.replace("__TSRANK__", "Rank")
    return _Parser(_tokenize(text)).parse()

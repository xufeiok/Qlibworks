"""由 AST 生成因子"经济含义"初稿（机器可读，人工只需复核不必从零写）。

自动挖掘出来的候选没有预先写好的经济学假设，过去资产表里只能填
"待人工补经济含义"这种占位。本模块按表达式结构生成一段可核查的中文初稿：
数据面 → 加工链 → 信号读数 → 已知风险，人工转正时按实际表现改写即可。

入参/出参/边界见各函数 docstring；本模块只读 AST，不做任何求值或校验。
"""

from __future__ import annotations

from typing import List, Optional

from . import grammar as G

# 兜底字段中文名：优先复用 field_registry.yaml 的 desc，仅补充未登记或需简短展示的常见字段。
_FIELD_LABEL = {
    "$close": "收盘价",
    "$open": "开盘价",
    "$high": "最高价",
    "$low": "最低价",
    "$volume": "成交量",
    "$amount": "成交额",
    "$vwap": "成交均价",
    "$circ_mv": "流通市值",
    "$total_mv": "总市值",
    "$turnover_rate": "换手率",
    "$sw_l1": "申万一级行业",
    "$pe_ttm": "市盈率TTM",
    "$pb": "市净率",
    "$ps_ttm": "市销率TTM",
    "$dv_ttm": "股息率TTM",
    "$money_flow": "主力资金流",
    "$rzye": "融资余额",
    "$roe": "净资产收益率",
    "$roa": "总资产收益率",
    "$grossprofit_margin": "毛利率",
    "$netprofit_margin": "净利率",
    "$debt_to_assets": "资产负债率",
    "$current_ratio": "流动比率",
    "$eps": "每股收益",
    "$ocfps": "每股经营现金流",
    "$netprofit_yoy": "净利润同比",
    "$dt_netprofit_yoy": "扣非净利润同比",
    "$basic_eps_yoy": "基本每股收益同比",
    "$tr_yoy": "营业收入同比",
}


def _resolve_field_label(field_name: str) -> str:
    """获取字段中文名：优先读本地简写映射，其次回退 grammar 字段注册表 desc。"""
    if field_name in _FIELD_LABEL:
        return _FIELD_LABEL[field_name]
    try:
        meta = G.load_registry().get(field_name)
        if meta and meta.desc:
            return meta.desc
    except Exception:  # noqa: BLE001 注册表不可读时保留原始字段名
        pass
    return field_name

# 加工方式短语：(算子, 说明模板)。模板用 {w} 表示窗口，{f} 表示字段中文名。
_OP_STAGE = {
    "Mean": "对 {f} 取 {w} 日滚动均值（平滑降噪，压掉单日噪声）",
    "Sum": "对 {f} 在 {w} 日窗口内累加",
    "Med": "对 {f} 取 {w} 日滚动中位数（抗单日极端值）",
    "Max": "取 {f} 的 {w} 日滚动最高值",
    "Min": "取 {f} 的 {w} 日滚动最低值",
    "Std": "计算 {f} 的 {w} 日波动率（样本标准差）",
    "Var": "计算 {f} 的 {w} 日样本方差（与 Std 同序）",
    "Mad": "计算 {f} 的 {w} 日平均绝对偏差（离散度，抗极值）",
    "Skew": "计算 {f} 的 {w} 日偏度（收益分布不对称性）",
    "Kurt": "计算 {f} 的 {w} 日峰度（尾部厚度）",
    "Delta": "对 {f} 取 {w} 日差分（价格/量的绝对变化）",
    "PctChange": "对 {f} 取 {w} 日变化率（相对幅度，跨标的可比）",
    "AvgDiff": "计算 {f} 与其 {w} 日均值的偏离（超调幅度）",
    "Ref": "引用 {f} 的 {w} 日前取值（构造时序比较）",
    "WMA": "对 {f} 取 {w} 日线性加权均值（近端权重更高）",
    "DecayLinear": "对 {f} 取 {w} 日线性衰减加权均值（近端优先）",
    "Quantile": "取 {f} 的 {w} 日滚动分位值（分布位置）",
    "ZScore": "把 {f} 标准化为相对 {w} 日均值/标准差的倍数（去量纲）",
    "TsScale": "把 {f} 在 {w} 日内的位置归一化到 [0,1]（区间位置）",
    "Product": "对 {f} 在 {w} 日窗口内连乘（复合增长近似）",
    "Corr": "计算 {f} 的 {w} 日滚动相关性（量价/双序列联动强度）",
    "Cov": "计算 {f} 的 {w} 日滚动协方差",
    "Beta": "计算 {f} 对参照序列的 {w} 日滚动敏感度（暴露而非强度）",
    "CSRank": "对 {f} 做当日横截面百分位排名（选相对强弱，剔除整体涨跌）",
    "CSZScore": "对 {f} 做当日横截面标准化（去均值、去尺度）",
    "CSDemean": "对 {f} 做当日截面去均值（保留量纲的相对高低）",
    "CSMedian": "对 {f} 做当日截面减中位数（抗极值版去均值）",
    "CSScale": "把 {f} 按当日横截面绝对值之和归一（组合权重口径）",
    "CSWinsorize": "把 {f} 横截面缩尾到中位数 ± n·MAD（先控极值再比较）",
    "CSGroupRank": "在 {f} 的组内（行业）做百分位排名（行业中性化排序）",
    "CSGroupZScore": "在 {f} 的组内（行业）做标准化（行业中性化去量纲）",
    "CSGroupDemean": "在 {f} 的组内（行业）去均值（剔除行业整体水平）",
    "CSNeutral": "对 {f} 先做行业中性、再做流通市值中性（剥离行业与规模 beta）",
    "CSGroupBackfill": "用 {f} 所在行业的中位数回填缺失值",
    "TsBackfill": "用 {f} 最近 {w} 日内的有效值回填缺失",
    "Gt": "判断 {f} 是否高于参照（0/1 事件标记）",
    "Lt": "判断 {f} 是否低于参照（0/1 事件标记）",
    "Ge": "判断 {f} 是否不低于参照（0/1 事件标记）",
    "Le": "判断 {f} 是否不高于参照（0/1 事件标记）",
    "Eq": "判断两侧是否相等（0/1 事件标记）",
    "Neq": "判断两侧是否不等（0/1 事件标记）",
    "And": "两个条件同时成立时记 1（事件叠加）",
    "Or": "任一条件成立时记 1（事件并集）",
    "Not": "条件取反（事件补集）",
    "If": "按条件在两条分支间切换取值",
    "CountIf": "统计窗口内条件成立的天数（事件频率）",
    "SumIf": "在条件成立的日子累加数值（事件加权的量）",
    "Sequence": "统计条件连续成立的持续天数（事件持续性）",
    "Hump": "变化不足阈值时沿用上一保留值（抑噪、压换手）",
    "Log": "取对数（压缩量级、接近正态）",
    "Sqrt": "取平方根（压缩量级）",
    "Abs": "取绝对值（只留幅度、丢方向）",
    "Sign": "取符号（只留方向、丢幅度）",
    "Power": "按指数做幂变换（放大尾部差异）",
    "SignedPower": "保号幂变换（方向不变、幅度重标定）",
    "SafeDiv": "安全除法（分母为 0 时置空而不是无穷大）",
    "Sma": "通达信式递归平滑（近端权重的指数平滑）",
}

# 外层算子决定"这个数怎么读"，用它给出信号解读句。
_SIGNAL_KIND = {
    "cross_section": "信号读数是当日横截面上的相对位置，越高代表在全市场（或行业内）越靠前",
    "compare": "信号读数是 0/1 事件标记的频率，需要套长窗累加后才能当连续强度使用",
    "logic": "信号读数是条件成立与否的组合状态，单独使用区分度低",
}

# 分类兜底短语：_OP_STAGE 里没登记的算子按 category 给一句通用描述。
_CATEGORY_PHRASE = {
    "ts_window": "对输入序列做 {w} 日滚动加工",
    "cross_section": "做当日横截面加工（组内比较）",
    "pair_window": "对两条序列做 {w} 日滚动联合统计",
    "slope_window": "估计 {w} 日窗口内的线性趋势斜率",
    "idx_window": "定位 {w} 日窗口内极值发生的位置",
    "sma_window": "做递归平滑",
    "power": "做幂变换",
    "arith_func": "做安全算术运算",
    "transform": "做抑噪变换",
    "unary": "做逐点一元变换",
    "arithmetic": "做逐点算术运算",
    "compare": "做逐点比较，输出 0/1",
    "logic": "做条件逻辑组合，输出 0/1",
}


def _field_labels(node: G.Node, out: List[str]) -> None:
    """收集表达式涉及字段的中文名（去重、保序）。

    入参:
        node: AST 节点；out: 累加列表（原地修改）。
    出参:
        无。
    边界:
        未知字段原样回显（保留 `$` 前缀，便于回查字段白名单）。
    """
    if node.field:
        label = _resolve_field_label(node.field)
        if label not in out:
            out.append(label)
    for arg in node.args:
        _field_labels(arg, out)


def _window_of(node: G.Node) -> Optional[int]:
    """取算子第一个常量参数作为窗口（没有常量参数返回 None）。

    入参:
        node: 算子节点。
    出参:
        正整数窗口；无窗口参数或窗口非整数时返回 None。
    边界:
        窗口按 AST 里的常量识别，不区分「窗口位」与「常数位」的具体语义；
        因此 Th 之类的常数参数也可能被识别成窗口，只用于文案措辞，不影响求值。
    """
    for arg in node.args:
        if arg.const is not None:
            try:
                val = int(arg.const)
            except (TypeError, ValueError):
                return None
            if val > 0 and float(val) == float(arg.const):
                return val
    return None


def _stage_phrase(node: G.Node) -> Optional[str]:
    """把单个算子节点翻成一句加工说明。"""
    if not node.op:
        return None
    w = _window_of(node)
    text = _OP_STAGE.get(node.op)
    if text is None:
        from .operator_spec import get_operator_spec

        spec = get_operator_spec(node.op)
        cat = spec.category if spec else "ts_window"
        text = _CATEGORY_PHRASE.get(cat, "做逐点加工") + f"（{node.op}）"
    fields: List[str] = []
    _field_labels(node, fields)
    field_txt = "、".join(fields[:2]) if fields else "输入序列"
    if "{f}" in text:
        text = text.replace("{f}", field_txt)
    if "{w}" in text:
        if w is None:
            text = text.replace(" {w} 日", "").replace("{w} 日", "").replace("{w}", "")
        else:
            text = text.replace("{w}", str(w))
    return text


def describe_theory_expr(expr: str) -> str:
    """由表达式文本生成经济含义初稿。

    入参:
        expr: qlib 风格表达式文本。
    出参:
        2~3 句中文：数据面 + 加工链 + 信号读数；表达式不可解析时返回空串。
    边界:
        只做结构翻译，不判断因子好坏、不给预期收益；不可解析时不抛异常。
    """
    text = (expr or "").strip()
    if not text:
        return ""
    try:
        return describe_theory(G.parse(text))
    except Exception:
        return ""


def describe_theory(node: G.Node) -> str:
    """由 AST 生成经济含义初稿（供资产写入时直接调用）。

    入参:
        node: 因子 AST。
    出参:
        中文描述字符串；空表达式（无字段无算子）时返回空串。
    边界:
        加工链最多取前 4 层，避免长表达式把说明写成流水账；
        描述不替代人工判断，只保证"不是占位话术"。
    注意:
        输出是确定性文本（同一 AST 恒等），可直接进资产表并被测试断言。
    """
    if not node.op and not node.field:
        return ""

    fields: List[str] = []
    _field_labels(node, fields)
    data_txt = "、".join(fields) if fields else "输入序列"

    # 加工链：沿主链（第一个算子参数）向下取，最多 4 层
    chain: List[str] = []
    cur: Optional[G.Node] = node
    while cur is not None and cur.op and len(chain) < 4:
        phrase = _stage_phrase(cur)
        if phrase:
            chain.append(phrase)
        cur = cur.args[0] if cur.args else None
    # 采集顺序是外→内，阅读顺序应是从原始数据加工到最终信号，故反转
    chain.reverse()
    # 第二层起不再重复字段名，避免"对 收盘价…再对 收盘价…"的啰嗦
    for i in range(1, len(chain)):
        for label in fields:
            chain[i] = chain[i].replace(f"对 {label} ", "对该序列 ").replace(
                f"{label} 的", "该序列的")

    parts = [f"数据面：{data_txt}。"]
    if chain:
        parts.append("加工链：" + "，再".join(chain) + "。")

    # 信号读数：按最外层算子的分类给一句
    outer = node.op
    kind = None
    if outer:
        from .operator_spec import get_operator_spec

        spec = get_operator_spec(outer)
        if spec:
            kind = _SIGNAL_KIND.get(spec.category)
    if kind:
        parts.append(f"信号读数：{kind}。")
    elif outer:
        parts.append("信号读数：输出是连续数值，越大代表该结构越强（方向由预评估假设确定，实测 IC 仅作验证）。")
    return "".join(parts)

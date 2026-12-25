"""generator.py — 候选表达式生成器。

[定位]
    P0 用"模板枚举 + 随机采样"产生候选，不引入 gplearn/deap 等第三方依赖。
    G1（模板枚举）负责覆盖语法空间；G3（遗传搜索）在 P2 以本模块为基础扩展。

[能力]
    enumerate_universe(max_exprs)   按深度递增枚举，规范化去重，确定性顺序
    sample(n, seed)                 随机语法树采样（结构受 grammar 约束）

[约束]
    - 只生成 grammar 能校验通过的表达式（深度≤5、节点≤12、窗口取自允许集合）。
    - 生成阶段即做规范化去重，避免同一表达式换皮进入账本。
    - 显式排除 x-x / x/x 这类退化结构（对截面 IC 恒为常数或 NaN，白耗算力）。

[注意]
    枚举空间是有限资源。字段数 8、窗口 6 时总量在 10^4~10^5 量级，
    每天 1 万条会在 1~2 周内见底；要维持产出只能扩字段，不是加算力。
"""

from __future__ import annotations

import random
from typing import Dict, Iterable, Iterator, List, Optional, Sequence, Set

import numpy as np

from qlworks.mining import grammar as G
from qlworks.mining import operator_spec as OS

# 兼容既有测试/调用方的公开集合；实际采样在运行时从 OperatorSpec 动态读取。
_PAIR_OPS = OS.generator_operators("pair")
_TS_OPS = tuple(
    op for group in ("ts1", "pair", "slope")
    for op in OS.generator_operators(group)
)
_ARITH = OS.generator_operators("arith")
_POWER_EXPONENTS = (2, 3)


def generator_operators(group: Optional[str] = None) -> tuple[str, ...]:
    """动态返回 OperatorSpec 中可供生成器采样的算子。

    入参:
        group: 生成分组（ts1/pair/slope/unary/power/compare/maxmin/arith）。
    出参:
        当前注册表内的算子名称元组；自定义算子注册后立即可见。
    """
    return OS.generator_operators(group)


class Generator:
    """候选生成器。

    入参:
        fields: 可参与算术的字段（默认从注册表取 available 且非类别字段）
        windows: 允许窗口（默认 grammar.DEFAULT_WINDOWS）
        max_depth / max_nodes: 结构上限，与 grammar 校验保持一致
        require_ops: 表达式必须至少包含其中之一的算子（默认 None 不约束）。
            定向挖掘用：risk 族要求含 Std/Corr，否则纯价格形态会被 infer_family
            判回 momentum_price 在定向过滤里丢弃（实测约一半预算）。
    """

    def __init__(self, fields: Optional[Sequence[str]] = None,
                 windows: Sequence[int] = G.DEFAULT_WINDOWS,
                 max_depth: int = G.MAX_DEPTH, max_nodes: int = G.MAX_NODES,
                 require_ops: Optional[Sequence[str]] = None,
                 enable_cross_section: bool = False):
        """初始化生成器。

        入参:
            fields/windows/max_depth/max_nodes: 搜索空间定义。
            require_ops: 必须包含的算子（定向挖掘用）。
            enable_cross_section: 是否把截面算子纳入采样。
        边界:
            默认关闭截面算子：它们只在原生后端执行，纳入默认空间会改变既有
            统计口径与产出结构；需要时显式开启。
        注意:
            开启后产出的因子必须在深评端走 grammar/native 后端，
            Qlib 表达式层无法表达（适配器会显式拒绝，不会静默降级）。
        """
        self.fields = list(fields) if fields else G.numeric_fields()
        self.windows = list(windows)
        self.max_depth = max_depth
        self.max_nodes = max_nodes
        self.require_ops = tuple(require_ops) if require_ops else ()
        self.enable_cross_section = bool(enable_cross_section)
        if not self.fields:
            raise ValueError("没有可用字段：请检查 field_registry.yaml 的 available 标记")

        # 所有生成算子均从同一 OperatorSpec 注册表读取，不再维护第二份名单。
        missing = [o for o in generator_operators() if OS.get_operator_spec(o) is None]
        if missing:
            raise ValueError(f"生成器算子缺少 OperatorSpec: {missing}")

    # ── 单次随机构造 ──

    def _registry(self) -> Dict[str, G.FieldMeta]:
        """字段注册表缓存（量纲导向采样用，按需加载一次）。"""
        if getattr(self, "_field_registry", None) is None:
            self._field_registry = G.load_registry()
        return self._field_registry

    def _dim(self, node: G.Node) -> str:
        """节点的量纲标签；"" 表示未知。"""
        try:
            return G._dim_of(node, self._registry())  # noqa: SLF001 同包内部契约
        except Exception:
            return ""

    def _leaf(self, rng: random.Random, dim: Optional[str] = None) -> G.Node:
        """取叶子节点；给了 dim 时优先返回同量纲字段，避免生成即被量纲门拒绝。"""
        if dim and dim != "const":
            pool = [
                f for f in self.fields
                if self._dim(G.field_node(f)) == dim
            ]
            if pool:
                return G.field_node(rng.choice(pool))
        return G.field_node(rng.choice(self.fields))

    def _make(self, rng: random.Random, depth: int, dim: Optional[str] = None) -> G.Node:
        """递归构造一棵随机子树（深度从 1 起）。

        入参:
            rng: 随机源。
            depth: 当前深度（从 1 起）。
            dim: 期望量纲；给出时优先用同量纲叶子/子结构，减少量纲门拒绝。
        出参:
            未校验的候选子树。
        说明:
            仅"加减法+比较"两侧需要同量纲；乘除与幂不受此约束。
        """
        if depth >= self.max_depth or rng.random() < 0.28:
            return self._leaf(rng, dim)

        kinds = ["ts1", "ts2", "arith", "cmp", "unary", "pow", "maxmin"]
        weights = [30, 9, 26, 11, 14, 5, 5]
        if self.enable_cross_section:
            # 截面算子单列一组：只做一层包裹，避免 CS(CS(x)) 这类无意义叠加
            kinds.append("cs")
            weights.append(10)
        kind = rng.choices(kinds, weights=weights, k=1)[0]

        if kind == "cs":
            op = rng.choice(generator_operators("cross_section"))
            inner = self._make(rng, depth + 1)
            # CSNeutral 对市值变换取残差恒为 0，采样到必然被校验层丢掉：
            # 这里直接回退成 inner，省下一次试次预算（校验层仍保留同一条拦截规则）。
            if op == "CSNeutral" and G.is_size_only(inner):
                return inner
            if op in G.GROUP_OPS:
                groups = sorted(
                    name for name, meta in self._registry().items()
                    if meta.is_categorical and meta.available
                )
                if not groups:
                    return inner
                return G.op_node(op, inner, G.field_node(rng.choice(groups)))
            return G.op_node(op, inner)

        if kind == "ts1":
            op = rng.choice(generator_operators("ts1"))
            return G.op_node(op, self._make(rng, depth + 1), G.const_node(rng.choice(self.windows)))
        if kind == "ts2":
            if rng.random() < 0.7:
                return G.op_node(rng.choice(generator_operators("pair")),
                                 self._make(rng, depth + 1),
                                 self._make(rng, depth + 1),
                                 G.const_node(rng.choice(self.windows)))
            return G.op_node(rng.choice(generator_operators("slope")),
                             self._make(rng, depth + 1),
                             G.const_node(rng.choice(self.windows)))
        if kind == "arith":
            # 合并 arith_safe（如 SafeDiv），让安全除法真正进入随机采样池而非仅作解析兼容
            arith_pool = tuple(generator_operators("arith")) + tuple(
                op for op in generator_operators("arith_safe")
                if op not in generator_operators("arith")
            )
            op = rng.choice(arith_pool)
            left = self._make(rng, depth + 1, dim)
            # 加/减要求两侧同量纲：右子树带上左子树的量纲标签再采样
            right_dim = self._dim(left) if op in ("+", "-") else None
            right = self._make(rng, depth + 1, right_dim)
            if op in ("-", "/") and G.to_qlib(left) == G.to_qlib(right):
                right = self._leaf(rng, right_dim)
            return G.op_node(op, left, right)
        if kind == "cmp":
            # 布尔比较用 qlib 的 Gt/Lt/Ge/Le（Greater/Less 在 qlib 里是取大/取小）
            left = self._make(rng, depth + 1, dim)
            right = self._make(rng, depth + 1, self._dim(left))
            if G.to_qlib(left) == G.to_qlib(right):
                right = self._leaf(rng, self._dim(left))
            return G.op_node(rng.choice(generator_operators("compare")), left, right)
        if kind == "pow":
            # 幂指数固定为小常量集合，避免引入额外配置和无界参数搜索。
            return G.op_node(rng.choice(generator_operators("power")),
                             self._make(rng, depth + 1),
                             G.const_node(rng.choice(_POWER_EXPONENTS)))
        if kind == "maxmin":
            # Greater/Less 为逐元素取大/取小，不是布尔比较。
            left = self._make(rng, depth + 1)
            right = self._make(rng, depth + 1)
            if G.to_qlib(left) == G.to_qlib(right):
                # 保证两侧是不同子表达式：用同序列短窗均值作为另一侧
                right = G.op_node("Mean", left, G.const_node(5))
            return G.op_node(rng.choice(generator_operators("maxmin")), left, right)
        if kind == "unary":
            return G.op_node(rng.choice(generator_operators("unary")),
                             self._make(rng, depth + 1))
        return self._leaf(rng)

    def _make_with_required_op(self, rng: random.Random) -> Optional[G.Node]:
        """当 require_ops 非空时，在根节点直接引导构造目标算子，降低定向挖掘丢弃率。"""
        if not self.require_ops:
            return None
        op = rng.choice(self.require_ops)
        spec = OS.get_operator_spec(op)
        if spec is None or not spec.supported:
            return None
        if spec.category == "pair_window":
            return G.op_node(
                op,
                self._make(rng, 2),
                self._make(rng, 2),
                G.const_node(rng.choice(self.windows)),
            )
        if spec.category in ("ts_window", "slope_window", "idx_window"):
            return G.op_node(
                op,
                self._make(rng, 2),
                G.const_node(rng.choice(self.windows)),
            )
        return None

    def one(self, rng: random.Random) -> Optional[G.Node]:
        """构造一条通过校验的表达式；连续失败返回 None。"""
        for _ in range(8):
            if self.require_ops and rng.random() < 0.6:
                node = self._make_with_required_op(rng) or self._make(rng, 1)
            else:
                node = self._make(rng, 1)
            if G.validate(node):
                continue
            depth, nodes = G.complexity(node)
            if depth > self.max_depth or nodes > self.max_nodes:
                continue
            if self.require_ops and not self._has_any_op(node, self.require_ops):
                continue
            return node
        return None

    @staticmethod
    def _has_any_op(node: G.Node, ops: Sequence[str]) -> bool:
        """子树中是否出现指定算子之一（供定向挖掘的形态约束使用）。"""
        if node.op and str(node.op) in ops:
            return True
        return any(Generator._has_any_op(c, ops) for c in node.args)

    # ── 随机采样（挖掘主路径）──

    def sample(self, n: int, seed: int = 0, existing: Optional[Set[str]] = None,
               max_attempts: Optional[int] = None) -> List[G.Node]:
        """随机采样 n 条互不重复的表达式。

        入参:
            n: 目标条数
            seed: 随机种子（同 seed 可复现）
            existing: 已存在的指纹集合（来自账本），命中即跳过
            max_attempts: 尝试上限，默认 n*20；触顶后返回实际条数
        出参:
            Node 列表（已规范化去重、已通过 grammar 校验）
        """
        rng = random.Random(seed)
        seen: Set[str] = set(existing or ())
        out: List[G.Node] = []
        attempts = 0
        cap = max_attempts or max(n * 20, 100)
        while len(out) < n and attempts < cap:
            attempts += 1
            node = self.one(rng)
            if node is None:
                continue
            fp = G.fingerprint(node)
            if fp in seen:
                continue
            seen.add(fp)
            out.append(node)
        return out

    # ── 模板枚举（空间测量 / 全覆盖批次）──

    def _level1(self) -> List[G.Node]:
        """一阶：单字段的时序变换与逐元素变换。"""
        out: List[G.Node] = [G.field_node(f) for f in self.fields]
        for f in self.fields:
            base = G.field_node(f)
            for op in generator_operators("ts1"):
                for w in self.windows:
                    out.append(G.op_node(op, base, G.const_node(w)))
            for op in generator_operators("unary"):
                out.append(G.op_node(op, base))
        return out

    def _p0_binary_templates(self) -> List[G.Node]:
        """P0 二元算子的最小模板覆盖。

        入参: 无，使用实例的 fields 与 windows。
        出参: 每个字段 4 条确定性模板（Power 两档指数、Greater/Less 对自身均值）。
        边界: 不改变 depth/node 上限，也不进入核心两两配对空间估算。
        """
        win = 20 if 20 in self.windows else (
            self.windows[0] if self.windows else G.DEFAULT_WINDOWS[0]
        )
        out: List[G.Node] = []
        for field in self.fields:
            base = G.field_node(field)
            for exponent in _POWER_EXPONENTS:
                out.append(G.op_node("Power", base, G.const_node(exponent)))
            mean = G.op_node("Mean", base, G.const_node(win))
            out.append(G.op_node("Greater", base, mean))
            out.append(G.op_node("Less", base, mean))
        return out

    def estimate_universe_size(self) -> Dict[str, int]:
        """解析法估算核心 level<=2 的唯一表达式数量（不构造节点，常数内存）。

        口径与 enumerate_universe 的核心两两构造规则一致（不含 P0 最小二元模板补充）：
            + 和 * 允许同序列（x+x、x*x 合法），- 和 / 仅不同序列；
            比较（Sum(Gt/Lt, w≥60) 形式）与 Corr 仅不同序列；
            Slope 只依赖单操作数（去重后为 lv1×窗口）；
            截面算子（仅 enable_cross_section=True 时）每个算子 × 每条一阶序列。

        出参:
            {level1, arith, cmp, corr, slope, cs, total}
        注意:
            cs 是"每条一阶序列都能挂到每个截面算子"的解析上界，与 arith/cmp 同样
            是理论上界（生成器侧对 CSNeutral 的 size-only 输入仍会提前回退），
            用途是让多重检验基数（n_eff/BHY 分母）不再漏算截面族，
            而不是承诺全部组合都合法。
        """
        lv1 = len(self._level1())
        pairs = lv1 * (lv1 + 1) // 2
        neq = pairs - lv1
        arith = pairs * 2 + neq * 2
        n_long_w = sum(1 for w in self.windows if w >= G._COMPARE_ACCUM_MIN_WINDOW)
        cmp_n = neq * 2 * n_long_w
        corr = neq * len(self.windows) * len(generator_operators("pair"))
        slope = lv1 * len(self.windows)
        # 截面族：开启时才占空间；关闭时恒为 0，与既有 level1/total 快照完全一致
        cs = lv1 * len(generator_operators("cross_section")) if self.enable_cross_section else 0
        total = lv1 + arith + cmp_n + corr + slope + cs
        return {"level1": lv1, "arith": arith, "cmp": cmp_n, "corr": corr,
                "slope": slope, "cs": cs, "total": total}

    def enumerate_universe(self, max_exprs: int = 200000,
                           with_level3: bool = False) -> List[G.Node]:
        """按深度递增枚举语法空间，规范化去重，确定性顺序。

        入参:
            max_exprs: 唯一表达式上限（触顶即停，用于空间测量与预算控制）
            with_level3: 是否枚举三阶（字段两两组合后再套算子），成本高但覆盖更广
        出参:
            Node 列表
        """
        seen: Set[str] = set()
        out: List[G.Node] = []

        # 家族配额：避免 Corr（组合数最多）把预算吃光，导致枚举结果全是同一类结构
        fams = ("arith", "cmp", "corr", "slope")
        cap = max(1, max_exprs // len(fams))
        counts = {f: 0 for f in fams}

        def push(node: G.Node, fam: Optional[str] = None, check: bool = True) -> bool:
            # 配额检查必须先于指纹与校验：该家族已满后仍对剩余全部候选对做
            # 指纹/校验是 O(全空间) 的纯浪费（实测 1.5M 候选对时卡数分钟）
            if fam is not None and counts[fam] >= cap:
                return True  # 该家族配额已满：跳过但仍继续扫其他家族
            fp = G.fingerprint(node)
            if fp in seen:
                return True
            if check and G.validate(node):
                return True
            if fam is not None:
                counts[fam] += 1
            seen.add(fp)
            out.append(node)
            return len(out) < max_exprs

        lv1 = self._level1()
        lv1_str = [G.to_qlib(n) for n in lv1]
        for node in lv1:
            if not push(node):
                return out

        # P0 二元算子最小模板覆盖：置于两两配对之前，预算较小时也能命中；
        # 这些有界模板不纳入 estimate_universe_size 的核心两两估算。
        for node in self._p0_binary_templates():
            if not push(node):
                return out

        # 二阶：两条一阶序列的二元运算 + 时序相关/斜率
        # [2026-12-17] 原先靠"一阶合法 ⇒ 二阶必然合规"跳过校验（check=False），
        #   但 grammar 的 Corr 季频直取 / Log 定义域 / 比较算子离散度等规则加入后
        #   这个前提已失效：实测 6000 条枚举里 2813 条（47%）过不了 validate
        #   （如 ($amount+$basic_eps_yoy) 量纲不一致、Gt($amount,$basic_eps_yoy)
        #   档位不足、Corr($amount,$basic_eps_yoy,5) 季频直取）。恢复校验，
        #   非法的直接不进候选，避免烧预算与污染账本。
        for i, a in enumerate(lv1):
            sa = lv1_str[i]
            for j in range(i, len(lv1)):
                b = lv1[j]
                sb = lv1_str[j]
                same = (sa == sb)
                for op in _ARITH:
                    if same and op in ("-", "/"):
                        continue
                    if not push(G.op_node(op, a, b), fam="arith", check=True):
                        return out
                if same:
                    continue  # 同序列比较恒为常数、自相关恒为 1，全属无效候选
                # 比较算子 Gt/Lt 只输出 0/1 两档，grammar 要求套 ≥60 日累加才合规
                # （_check_compare_discreteness）；直接产出 Gt(a,b) 会被 100% 判非法。
                # 因此 cmp 族的产物直接是"长窗累加后的宽度"：Sum(Gt(a,b), w)，w≥60。
                for op in ("Gt", "Lt"):
                    for w in self.windows:
                        if w < G._COMPARE_ACCUM_MIN_WINDOW:
                            continue
                        node_cmp = G.op_node("Sum", G.op_node(op, a, b), G.const_node(w))
                        if not push(node_cmp, fam="cmp", check=True):
                            return out
                for w in self.windows:
                    if not push(G.op_node("Corr", a, b, G.const_node(w)), fam="corr", check=True):
                        return out
            for w in self.windows:
                if not push(G.op_node("Slope", a, G.const_node(w)), fam="slope", check=True):
                    return out

        if with_level3:
            # 三阶：在二阶结果上再套一层单算子（成本约二阶的 10 倍）
            base = list(out)
            for node in base:
                for op in ("Mean", "Std", "Ref"):
                    for w in self.windows:
                        if not push(G.op_node(op, node, G.const_node(w))):
                            return out
        return out

#!/usr/bin/env python3
"""按家族批量补齐因子库缺失的预评估方向元数据。

[用途]
    三关准入的边际贡献门要求每个因子带"评估前方向"（`logic.expected_direction` +
    `logic.direction_source`），缺失即 fail-closed 记 `candidate_direction_missing`。
    本脚本把"方向判定"沉淀成可复核的规则表，为未写方向的因子生成草稿 CSV，
    经人工签字后再写回 YAML（只新增 logic 两行，不动任何表达式）。

[方向口径（先验，不是用 IC 反推）]
    统一采用 A 股 5 日标签下的「短周期反转先验」：
        因子值大 = 近期相对强势 / 情绪拥挤 / 风险暴露高 / 估值高 → 未来 5 日收益低 → negative
        因子值大 = 近期相对弱势（深跌、贴近支撑、远离高点）      → 未来 5 日收益高 → positive
    表达式外层带全局显式负号（`-1*` / `*-1`）时，说明原式已按反转定向 → 结论翻转。
    基本面家族另立口径：质量/成长 → positive；高估值/高杠杆/大规模 → negative。
    ⚠ 这是"假设集合"，允许后续被证伪；证伪方式是按家族的六关准入与逐年 IC 一致性检验。

[三条判定通道]
    T1 原型规则（滚动统计类 29 个命名原型 × 窗口变体）：按名称前缀映射到经济原型。
    T2 显式决策表（quality/value/risk/sentiment 共 57 条）：逐条写死后验与依据。
    T3 结构规则（国泰君安 Alpha 量价形态）：按表达式结构 token 判定，带全局负号翻转。
    三条通道都给不出结论的 → status=needs_review，绝不猜测、不写库。

[入参]
    --apply            真正写回 YAML（默认 dry-run，只出 CSV）
    --family a,b       只处理指定家族（momentum_price/quality/value/risk/sentiment/other）
    --names a,b        只处理指定因子名
    --out              草稿 CSV 路径（默认 factor_data/mining/direction_backfill_<日期>.csv）

[出参]
    CSV 列：name/family/category/direction/channel/rule/evidence/confidence/status/reason
    status 取值：applied（已写或可写）/ needs_review（缺依据，不写）
    console 打印各通道与各家族的计数，便于交叉核对。

[边界与异常]
    - 只处理 `logic.expected_direction` 缺失的因子；已有方向一律不动。
    - 结构规则识别到条件分支/幂运算/符号函数等符号不可判的结构时，一律转 needs_review。
    - YAML 按行插入，保留原有缩进与引号风格；写库前 dry-run 与 CSV 必须人工过一遍。

[示例]
    python scripts/mining/direction_backfill.py                    # 出草稿
    python scripts/mining/direction_backfill.py --apply --family momentum_price
"""
from __future__ import annotations

import argparse
import csv
import re
from datetime import date
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
LIB = ROOT / "factor_data" / "factor_library"
OUT_DIR = ROOT / "factor_data" / "mining"

SOURCE = "pre_evaluation_hypothesis"


# ── T1 原型规则：滚动统计 29 个原型 ──────────────────────────────
# prefix → (方向, 依据)；方向 None 表示经济含义中性与方向存在争议，转人工
ARCHETYPES = {
    "BETA": ("negative", "趋势斜率（值大=上涨趋势强）→ 5日反转回落"),
    "CNTD": ("negative", "涨跌天数差（值大=多头天数占优）→ 反转回落"),
    "CNTN": ("positive", "下跌天数占比（值大=空头占优=弱势）→ 反转向上"),
    "CNTP": ("negative", "上涨天数占比（值大=多头占优=强势）→ 反转回落"),
    "IMAX": ("positive", "最高价距今天数（值大=高点久远、近期未创新高=弱势）→ 反转向上"),
    "IMIN": ("negative", "最低价距今天数（值大=低点久远、近期未创新低=强势）→ 反转回落"),
    "IMXD": ("positive", "高低点极值距离差（值大=高点更远、低点更近=下行）→ 反转向上"),
    "MA":   ("positive", "均线/现价比（值大=现价低于均线=乖离向下）→ 反转向上"),
    "MAX":  ("positive", "区间最高/现价比（值大=现价远离高点=弱势）→ 反转向上"),
    "MIN":  ("positive", "区间最低/现价比（值大=现价贴近近期低点=弱势）→ 反转向上"),
    "QTLD": ("positive", "区间下分位/现价比（值大=现价跌破下轨=弱势）→ 反转向上"),
    "QTLU": ("positive", "区间上分位/现价比（值大=现价低于上轨=相对弱势）→ 反转向上"),
    "RANK": ("negative", "区间百分比排位（值大=接近区间高点=强势）→ 反转回落"),
    "RESI": ("negative", "趋势残差（值大=价格高于线性趋势上沿=超涨）→ 反转回落"),
    "ROC":  ("positive", "N日前收盘/现价比（值大=N日内下跌=弱势）→ 反转向上"),
    "RSQR": (None, "趋势线性度 R² 与涨跌方向无关，需人工判定"),
    "RSV":  ("negative", "KDJ 未成熟随机值（值大=收盘贴近区间高点=超买）→ 反转回落"),
    "STD":  ("negative", "价格波动率（值大=高波动折价）"),
    "SUMD": ("negative", "多空收益差占比（值大=多头收益占优=强势）→ 反转回落"),
    "SUMN": ("positive", "负收益绝对值占比（值大=空头砸盘=弱势）→ 反转向上"),
    "SUMP": ("negative", "正收益绝对值占比（值大=多头拉升=强势）→ 反转回落"),
    "VMA":  (None, "均量/当前量比：缩量的方向含义存在争议，需人工判定"),
    "VSTD": ("negative", "成交量波动率（值大=量能不稳=风险暴露高）"),
    "VSUMD": ("negative", "放缩量净差（值大=放量占优=拥挤）→ 反转回落"),
    "VSUMN": ("positive", "缩量占比（值大=缩量=关注度下降）→ 反转向上"),
    "VSUMP": ("negative", "放量占比（值大=放量=拥挤）→ 反转回落"),
    "WVMA": (None, "波动加权量均比：方向含义存在争议，需人工判定"),
    "CORR": ("negative", "量价相关（值大=量增价涨同步=拥挤）→ 反转回落"),
    "CORD": ("negative", "收益与成交量相关（值大=上涨伴随放量=拥挤）→ 反转回落"),
}


# ── T2 显式决策表：非量价家族 57 条 ─────────────────────────────
NAME_DECISIONS = {
    # quality / 成长：质量与成长溢价为正
    "current_ratio": ("positive", "流动比率高=偿债能力强"),
    "grossprofit_margin": ("positive", "毛利率高=定价权/壁垒"),
    "inv_turn": ("positive", "存货周转快=运营效率高"),
    "netprofit_margin": ("positive", "净利率高=盈利质量好"),
    "ocf_to_netprofit": ("positive", "经营现金流/净利润高=利润含金量高"),
    "roa_ttm": ("positive", "资产回报率高"),
    "roe_ttm": ("positive", "净资产回报率高（质量溢价核心）"),
    "basic_eps_yoy": ("positive", "每股收益同比增速高=成长"),
    "netprofit_yoy": ("positive", "净利润同比增速高=成长"),
    "tr_yoy": ("positive", "营收同比增速高=成长"),
    "dt_profit_growth_yoy": ("positive", "扣非净利润增速高=成长"),
    "gross_margin_chg_4q": ("positive", "毛利率环比改善=基本面拐点向上"),
    "accruals_sloan": ("negative", "应计利润占比高=盈余质量差（Sloan 应计异象）"),
    # value：估值指标越高越贵 → 折价；股息率与 EP 为便宜信号
    "dv_ttm": ("positive", "股息率高=低估值/现金回报"),
    "pb_lf": ("negative", "市净率高=估值贵（价值因子折价）"),
    "pb_mrq": ("negative", "市净率高=估值贵（价值因子折价）"),
    "pe_ttm": ("negative", "市盈率高=估值贵"),
    "ps_ttm": ("negative", "市销率高=估值贵"),
    "ep_ind_neutral": ("positive", "盈利收益率高=便宜（行业中性后）"),
    # risk：风险暴露与拥挤 → 折价；非流动性 → 溢价
    "beta": ("negative", "高 Beta 在 A 股长期折价（低 Beta 异象）"),
    "pledge_ratio": ("negative", "质押比例高=股权稳定性风险"),
    "shareholder_change": ("negative", "股东户数增长=筹码分散"),
    "illiquidity_amihud": ("positive", "Amihud 非流动性高=流动性溢价"),
    "amihud_illiq_20d": ("positive", "Amihud 非流动性高=流动性溢价"),
    "total_mv_log": ("negative", "总市值大=小市值溢价反向"),
    "turnover_chg_20d": ("negative", "换手率放大=炒作拥挤折价"),
    "list_age_days": ("negative", "上市时间久=次新股溢价反向"),
    "unlock_pressure_60d": ("negative", "解禁压力大=供给冲击"),
    # sentiment：资金真实净流入看多；情绪过热/杠杆/关注度拥挤看空
    "sent_mf_net_ratio": ("positive", "主力资金净流入占比高=资金真实买入"),
    "sent_elg_net_ratio": ("positive", "超大单净流入占比高=机构承接"),
    "sent_lg_net_ratio": ("positive", "大单净流入占比高=资金介入"),
    "sent_md_net_ratio": ("positive", "中单净流入占比高=承接意愿"),
    "sent_mf_strength_20d": ("positive", "主力资金强度持续为正=资金推动"),
    "sent_margin_chg_20d": ("negative", "融资余额快速上升=杠杆拥挤"),
    "rzye_chg_20d": ("negative", "融资余额快速上升=杠杆拥挤"),
    "sent_turnover_dev": ("negative", "换手率偏离均值向上=交易过热"),
    "sent_north_chg_20d": ("positive", "北向持股增加=外资增持"),
    "north_hold_chg_20d": ("positive", "北向持股增加=外资增持"),
    "volume_ratio_5d": ("negative", "量比抬升=短期放量拥挤"),
    "holder_num_chg_20d": ("negative", "股东户数增长=筹码分散"),
    "holder_num_trend_4q": ("negative", "股东户数趋势上行=筹码分散"),
    "lhb_count_20d": ("negative", "龙虎榜上榜频繁=游资炒作拥挤"),
    "lhb_org_net_rate": ("positive", "机构席位净买入占比高=机构参与"),
    "limit_up_height_20d": ("negative", "连板高度高=情绪过热"),
    "limit_seal_strength": ("negative", "封单/流通市值比高=情绪过热"),
    "hot_rank_chg_20d": ("negative", "热度排名上升=关注度拥挤"),
    "break_count_20d": ("negative", "炸板次数多=封板不稳/情绪退潮"),
    "limit_down_count_20d": ("positive", "跌停次数多=情绪冰点反转"),
    "hot_money_net_rate_20d": ("positive", "游资净买入占比高=资金承接"),
    "block_trade_premium_20d": ("negative", "大宗溢价成交=短期抢筹过热"),
    # momentum_price 非 GTJA 三条
    "long_momentum": ("negative", "60日涨幅（值大=中期强势）→ 5日反转回落"),
    "momentum_1m": ("negative", "20日涨幅（值大=月度强势）→ 5日反转回落"),
    "short_reversal": ("negative", "5日涨幅（值大=短期强势）→ 反转回落（与 meaning 负相关口径一致）"),
    # GTJA191 复合量价因子：原式已内置负号，按原研报"因子值越大越优"口径定向
    "Alpha42": (
        "positive",
        "GTJA191 原式 -1*RANK(STD(HIGH,10))*CORR(HIGH,VOLUME,10)：外层负号惩罚高波动，"
        "研报口径为因子值越大越优；顶层为乘积结构，结构规则无法唯一判定，故走显式决策表",
    ),
}


# ── T3 结构规则：GTJA Alpha 量价形态 ────────────────────────────
# 设计原则：只保留"值大语义可被结构唯一确定"的高精度规则；其余一律转人工，
# 宁可漏判也不写错方向（方向写错会让因子在组合里被反向使用）。
UNJUDGEABLE = (
    ("^", "含幂运算，符号不可判"),
    ("Pow(", "含幂运算，符号不可判"),
    ("Sign(", "含符号函数，符号不可判"),
    ("Eq(", "含条件分支，符号不可判"),
    ("If(", "含条件分支（涨跌方向被条件改变），符号不可判"),
    ("Greater(", "含分段取正，符号不可判"),
    ("SumIf(", "含条件求和，符号不可判"),
    ("Count(", "含条件计数，符号不可判"),
    ("Quantile(", "含分位比较，符号不可判"),
    ("FILTER(", "含条件过滤，符号不可判"),
    ("SMA(", "含递归平滑且权重口径与研报不一致，符号不可判"),
    ("Decaylinear(", "含线性衰减权重，符号不可判"),
    ("BANCHMARK", "含脏记号（拼写错误的基准变量），口径不可判"),
)

# (锚定正则, "值大"语义 → 方向, 依据)；均为"未翻转"基准语义。
# 全部用 ^…$ 锚定整条核心表达式，只接受"单一项"形态，避免把复合加减式误判。
struct_rules = [
    (r"^Corr\(.*\)$|^Cov\(.*\)$", "negative",
     "量价相关/协方差（值大=量价同步推进=拥挤）→ 反转回落"),
    (r"^Std\(.*\)$|^Ts_Std\(.*\)$", "negative", "波动类（值大=波动高=风险暴露）"),
    (r"^Mean\(\$amount,\d+\)$|^Mean\(\$volume,\d+\)$", "negative",
     "成交额/成交量规模（值大=大额大票=规模与拥挤折价）"),
    (r"^\$close-Mean\(\$close,\d+\)$|^Mean\(\$close,\d+\)/\$close$", "positive",
     "均线乖离（值大=现价低于均线=弱势）→ 反转向上"),
    (r"^\$low/\$close$|^\$low/Ref\(\$close,\d+\)$", "positive",
     "价格位置（值大=收盘贴近近期低点=弱势）→ 反转向上"),
    (r"^\$close-Ref\(\$close,\d+\)$", "negative", "收盘相对 N 日前（值大=近期上涨=强势）→ 反转回落"),
    (r"^\(\$close-\$open\)/\$open$", "negative", "日内收益（值大=当日强势）→ 反转回落"),
]


def _unwrap(expr: str) -> str:
    """剥掉最外层括号（仅当左右括号完全配对时），返回去空白的表达式。"""
    out = expr.strip()
    while out.startswith("(") and out.endswith(")"):
        depth = 0
        balanced = True
        for i, ch in enumerate(out):
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0 and i != len(out) - 1:
                    balanced = False
                    break
        if not balanced:
            break
        out = out[1:-1].strip()
    return out


def _strip_sign_preserving(core: str) -> str:
    """剥掉恒正缩放项（`*100` / `*$volume` / `/Mean($close,k)` / `/Ref($close,k)`），不改符号。"""
    out = core
    for _ in range(4):
        before = out
        out = re.sub(r"\*(?:\d+(?:\.\d+)?|\$volume|\$amount)$", "", out).strip()
        out = re.sub(r"/Ref\(\$close,\d+\)$", "", out).strip()
        out = re.sub(r"/Mean\(\$close,\d+\)$", "", out).strip()
        if out == before:
            break
    return _unwrap(out)


def _top_level_ops(expr: str) -> bool:
    """判断整条表达式是否为复合结构（顶层出现 +、-、*），用于保守拒判。"""
    depth = 0
    for i, ch in enumerate(expr):
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        elif depth == 0 and ch in "+-*":
            if i == 0 and ch == "-":
                continue  # 一元负号
            return True
    return False


def _flipped_and_core(expr: str) -> tuple[bool, str]:
    """识别整体负号与"体量因子"后缀，返回 (是否翻转, 核心表达式)。

    规则：
        1. 逐层剥外层括号；
        2. 首项为 `-1*` / `-1 ` 时记翻转并剥除；
        3. 尾部为 `*$volume` / `*$amount`（恒正体量因子）时剥除，不改变符号。
    """
    core = expr
    flipped = False
    for _ in range(4):
        core = _unwrap(core)
        if re.match(r"^-1\s*\*", core):
            flipped = not flipped
            core = core[3:].strip() if core[2] == "*" else core[2:].strip()
            continue
        if re.search(r"\*\s*(\$volume|\$amount)\s*$", core):
            core = re.sub(r"\*\s*(\$volume|\$amount)\s*$", "", core)
            continue
        break
    return flipped, _unwrap(core)


def _classify_expr(expr: str) -> tuple[str | None, str]:
    """对单条 qlib 表达式做结构判定，返回 (方向, 依据说明)。"""
    if not expr:
        return None, "表达式为空（ClickHouse 口径未给 qlib 段）"
    for token, why in UNJUDGEABLE:
        if token in expr:
            return None, why
    flipped, core = _flipped_and_core(expr)
    core = _strip_sign_preserving(core)
    for pattern, d, why in struct_rules:
        if re.search(pattern, core):
            out = d
            if flipped:
                out = "positive" if d == "negative" else "negative"
            return out, why + ("；整体负号 → 翻转" if flipped else "")
    if _top_level_ops(core):
        return None, "顶层为复合加减/乘积结构，符号不可唯一判定"
    return None, "结构规则未命中，需人工判定"


def _clean_expr(item: dict) -> str:
    """取 qlib 表达式；CH: 前缀（ClickHouse 口径）因子按原文去掉前缀后参与判定。"""
    expr = (item.get("expression") or {}).get("qlib") or ""
    if expr.startswith("CH:"):
        expr = expr[3:].strip()
    return re.sub(r"\s+", "", expr)


def classify(item: dict, family: str) -> tuple[str | None, str, str, str]:
    """返回 (方向, 通道, 规则, 依据)；方向为 None 表示需人工判定。"""
    name = item["name"]
    if name in NAME_DECISIONS:
        d, why = NAME_DECISIONS[name]
        return d, "T2-决策表", "name_decision", why

    category = item.get("category", "")
    if category == "滚动统计":
        prefix = re.sub(r"\d+$", "", name)
        if prefix in ARCHETYPES:
            d, why = ARCHETYPES[prefix]
            return d, "T1-原型规则", f"archetype:{prefix}", why
        return None, "T1-原型规则", "archetype:unknown", f"未登记原型 {prefix}"

    expr = _clean_expr(item)
    d, why = _classify_expr(expr)
    if d:
        return d, "T3-结构规则", "struct", why
    return None, "T3-结构规则", "no_match", why


def insert_logic_block(lines: list[str], start: int, direction: str, source: str) -> int:
    """在因子块内锚点键（meaning/usage_scenario/parameters/data_source）之前插入 logic 块。

    入参: lines 全文行列表；start 该因子 `- name: ` 行号；direction/source 方向与溯源。
    出参: 插入行数（0 表示跳过：已有 logic 段或找不到锚点）。
    边界: 只做文本插入，保留原文缩进与引号；不解析 YAML 结构，避免格式漂移。
    """
    end = start + 1
    while end < len(lines) and not lines[end].startswith("- name: "):
        end += 1
    anchor = None
    for key in ("  meaning:", "  usage_scenario:", "  parameters:", "  data_source:"):
        for i in range(start + 1, end):
            if lines[i].startswith(key):
                anchor = i
                break
        if anchor is not None:
            break
    if anchor is None:
        return 0
    for i in range(start + 1, anchor):
        if lines[i].startswith("  logic:"):
            return 0
    lines[anchor:anchor] = [
        "  logic:\n",
        f"    expected_direction: {direction}\n",
        f"    direction_source: {source}\n",
    ]
    return 3


def collect(families: set[str] | None, names: set[str] | None):
    """扫描因子库，返回待处理条目列表（已带方向的跳过）。"""
    rows = []
    for path in sorted(LIB.glob("*_factors.yaml")):
        family = path.name.replace("_factors.yaml", "")
        if families and family not in families:
            continue
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        for item in data.get("factors") or []:
            if (item.get("logic") or {}).get("expected_direction"):
                continue
            if names and item["name"] not in names:
                continue
            rows.append({"path": path, "family": family, "item": item})
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description="按家族批量补齐因子方向元数据")
    ap.add_argument("--apply", action="store_true", help="真正写回 YAML（默认 dry-run）")
    ap.add_argument("--family", default="", help="只处理指定家族，逗号分隔")
    ap.add_argument("--names", default="", help="只处理指定因子名，逗号分隔")
    ap.add_argument("--out", default="", help="草稿 CSV 输出路径")
    ap.add_argument("--from-csv", default="",
                    help="人工签字通道：读取既有 CSV 的 direction 列（优先于规则）")
    args = ap.parse_args()

    families = {x.strip() for x in args.family.split(",") if x.strip()} or None
    names = {x.strip() for x in args.names.split(",") if x.strip()} or None
    out = Path(args.out) if args.out else OUT_DIR / f"direction_backfill_{date.today():%Y%m%d}.csv"

    rows = collect(families, names)

    # 人工签字通道：直接采用既有 CSV 里人工填写的 direction（规则只作为参考列）
    manual: dict[str, str] = {}
    if args.from_csv:
        with Path(args.from_csv).open(encoding="utf-8-sig") as fh:
            for rec in csv.DictReader(fh):
                d = (rec.get("direction") or "").strip()
                if d in ("positive", "negative"):
                    manual[rec["name"]] = d

    records = []
    for r in rows:
        d, channel, rule, why = classify(r["item"], r["family"])
        if r["item"]["name"] in manual:
            d, channel, rule = manual[r["item"]["name"]], "T0-人工签字", "manual_signoff"
            why = f"人工签字确认方向（原规则建议 {rule}）"
        records.append({
            "name": r["item"]["name"],
            "family": r["family"],
            "category": r["item"].get("category", ""),
            "direction": d or "",
            "channel": channel,
            "rule": rule,
            "evidence": why,
            "confidence": "high" if channel == "T2-决策表" or rule.startswith(("archetype:", "struct:Corr", "struct:Cov")) else ("medium" if d else "low"),
            "status": ("applied" if args.apply else "ready") if d else "needs_review",
            "reason": "" if d else why,
        })

    applied = 0
    if args.apply:
        by_file: dict[Path, list] = {}
        for r, rec in zip(rows, records):
            if rec["direction"]:
                by_file.setdefault(r["path"], []).append((r["item"]["name"], rec["direction"]))
        for path, targets in by_file.items():
            lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
            hits = []
            for idx, line in enumerate(lines):
                if line.startswith("- name: "):
                    nm = line.split("- name: ", 1)[1].strip()
                    for target_name, direction in targets:
                        if nm == target_name:
                            hits.append((idx, direction))
            # 从后往前插入，避免行号漂移
            for idx, direction in reversed(hits):
                applied += insert_logic_block(lines, idx, direction, SOURCE)
            path.write_text("".join(lines), encoding="utf-8")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(records[0].keys()) if records else ["name"])
        writer.writeheader()
        writer.writerows(records)

    total = len(records)
    writable = sum(1 for r in records if r["direction"])
    review = total - writable
    print(f"待处理 {total} 条：可写 {writable}，需人工判定 {review}")
    print(f"写入行数 {applied}（{SOURCE}）" if args.apply else "dry-run：未写库，仅输出草稿")
    for channel in sorted({r["channel"] for r in records}):
        sub = [r for r in records if r["channel"] == channel]
        print(f"  {channel}: {sum(1 for r in sub if r['direction'])} 可写 / {len(sub)} 条")
    for family in sorted({r["family"] for r in records}):
        sub = [r for r in records if r["family"] == family]
        print(f"  {family}: {sum(1 for r in sub if r['direction'])} 可写 / {len(sub)} 条")
    print(f"草稿: {out}")
    if review:
        print("需人工判定样例:", [r["name"] for r in records if not r["direction"]][:12])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

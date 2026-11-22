"""
因子筛选：三级等级评定 + 注册表管理 + 候选池。

数据导出已拆分到 factor_store.link_factor_to_tier()，
这里只负责等级判定和状态管理，不做数据文件写入。
"""

import json
from datetime import datetime
from pathlib import Path
from typing import Optional
import numpy as np
import pandas as pd

from .config import EvalConfig, DEFAULT_CONFIG
from .factor_def import LifecycleStage
from .lifecycle import LifecycleManager


def calc_scenario_robustness(scenario_results: Optional[dict] = None,
                             direction_sign: float = 1.0) -> tuple:
    """计算场景稳健性得分 [0, 1]。

    评估因子在不同市场环境下的表现一致性：
      - 分市值一致性（大/中/小盘）
      - 牛熊市鲁棒性（牛市赚钱、熊市不亏钱）
      - 行业板块普适性（覆盖多少个板块）

    [2026-10-15 修复] 方向一致性按「与全期 IC 方向一致/相反」判定：
      负 IC 因子（反转信号）各市值组/板块 IC 同为负、熊市 IC 为负，均属方向一致（有效），
      不再被误判为「IC 为负→失效」或「方向不一致」。

    Args:
        scenario_results: 场景压力测试结果（市值/牛熊市/行业板块）
        direction_sign: 因子全期 IC 方向（+1 正向 / -1 负向反转），用于对齐判定

    Returns:
        (score_0_to_1, reasons_list)
    """
    if not scenario_results:
        return 0.5, ["场景压力测试数据不可用，未参与评分（默认 0.5 中性分）"]

    reasons = []
    penalties = []  # each element is a deduction ratio [0, 1]

    # 1. 分市值一致性（权重 40%）
    mc_df = scenario_results.get('market_cap_ic', pd.DataFrame())
    if isinstance(mc_df, pd.DataFrame) and not mc_df.empty and len(mc_df) >= 2:
        ic_signed = [float(r.get('ic_mean', 0)) for _, r in mc_df.iterrows()]
        # 与全期因子方向相反的市值组 → 方向不一致（负 IC 因子各市值组同为负 = 一致有效）
        has_inconsistent = any(v * direction_sign < 0 for v in ic_signed)
        if has_inconsistent:
            penalties.append(0.6)
            reasons.append("分市值检验中存在与因子方向相反的市值组（方向不一致）")
        else:
            abs_vals = [abs(v) for v in ic_signed]
            min_ic = min(abs_vals)
            max_ic = max(abs_vals)
            if max_ic > 1e-8:
                ratio = min_ic / max_ic
                if ratio > 0.5:
                    penalties.append(1.0)
                elif ratio > 0.3:
                    penalties.append(0.7)
                    reasons.append(f"分市值 IC 差异较大（最小/最大={ratio:.2f}），不同市值组表现存在分化")
                else:
                    penalties.append(0.4)
                    reasons.append(f"分市值 IC 差异大（最小/最大={ratio:.2f}），因子在不同市值股票上表现不一致")
            else:
                penalties.append(1.0)
    else:
        penalties.append(0.5)  # 无数据 → 中性
        reasons.append("分市值检验数据不可用")

    # 2. 牛熊市鲁棒性（权重 40%）
    #   - 熊市 IC 方向与全期相反 → 熊市失效
    #   - 熊市按因子方向的多空收益显著为负 → 排序稳定性差
    regime_df = scenario_results.get('market_regime', pd.DataFrame())
    if isinstance(regime_df, pd.DataFrame) and not regime_df.empty:
        bear_rows = regime_df[regime_df['regime'] == '熊市']
        bull_rows = regime_df[regime_df['regime'] == '牛市']
        if not bear_rows.empty:
            bear_ic = bear_rows['ic_mean'].mean()
            bear_dir_ic = bear_ic * direction_sign  # 对齐因子方向后的熊市 IC
            # 熊市 IC 方向校验
            if bear_dir_ic < 0:
                penalties.append(0.3)
                reasons.append(f"熊市因子 IC 方向与全期相反（{bear_ic:.4f}），因子在熊市完全失效")
            elif bear_dir_ic < 0.005:
                penalties.append(0.6)
                reasons.append(f"熊市因子 IC 接近零（{bear_ic:.4f}），因子在熊市无预测力")
            else:
                # 方向一致，但还要看熊市下按方向的多空收益
                # [2026-10-15 修复] scenario 表 ls_annual_return 已按该段 IC 方向对齐，直接使用
                if 'ls_annual_return' in bear_rows.columns:
                    bear_ls = bear_rows['ls_annual_return'].mean()
                    bear_ls_dir = bear_ls
                    if bear_ls_dir < -5:
                        penalties.append(0.5)
                        reasons.append(f"熊市 IC 方向为正（{bear_ic:.4f}）但多空收益为负（{bear_ls:.1f}%），排序稳定性差")
                    elif bear_ls_dir < 0:
                        penalties.append(0.7)
                    else:
                        penalties.append(1.0)
                else:
                    penalties.append(1.0)
        else:
            penalties.append(0.5)
            reasons.append("回测区间内无熊市时段数据")

        if not bull_rows.empty and not bear_rows.empty:
            bull_ic = bull_rows['ic_mean'].mean()
            bear_ic = bear_rows['ic_mean'].mean()
            # 方向对齐后比较熊/牛强度（负 IC 因子两段同负，比值仍为正）
            if bull_ic * direction_sign > 1e-8 and bear_ic / bull_ic < 0.3:
                reasons.append(f"熊市 IC/牛市 IC = {bear_ic/bull_ic:.2f}，因子过度依赖牛市行情")
    else:
        penalties.append(0.5)
        reasons.append("牛熊市分段检验数据不可用")

    # 3. 行业板块普适性（权重 20%）
    sector_df = scenario_results.get('industry_sector', pd.DataFrame())
    if isinstance(sector_df, pd.DataFrame) and not sector_df.empty and len(sector_df) >= 2:
        n_consistent = int((sector_df['ic_mean'] * direction_sign > 0).sum())
        n_total = len(sector_df)
        ratio = n_consistent / n_total
        if ratio >= 0.8:
            penalties.append(1.0)
        elif ratio >= 0.5:
            penalties.append(0.7)
            reasons.append(f"因子在 {n_consistent}/{n_total} 个板块方向一致，行业通用性一般")
        else:
            penalties.append(0.3)
            reasons.append(f"因子仅在 {n_consistent}/{n_total} 个板块方向有效，行业局限性强")
    else:
        penalties.append(0.5)
        reasons.append("行业板块检验数据不可用")

    score = float(np.mean(penalties)) if penalties else 0.5
    return round(score, 4), reasons


def calc_residual_independence(control_results: Optional[dict] = None,
                                ic_mean_original: float = 0.0) -> tuple:
    """计算残差独立性得分 [0, 1]。

    评估因子在剔除已知风险因子（行业/市值）后是否仍有独立预测能力：
      - 残差因子 IC 保留率
      - 双变量分组单调性

    注意：当数据缺失时返回 0.5（中性分）而非 1.0。

    Returns:
        (score_0_to_1, reasons_list)
    """
    if not control_results:
        return 0.5, ["控制变量对冲数据不可用，未参与评分（默认 0.5 中性分）"]

    reasons = []
    penalties = []

    # 1. 残差因子 IC 保留率（权重 60%）
    residual = control_results.get('residual', {})
    if residual:
        res_ic = abs(residual.get('residual_ic_stats', {}).get('ic_mean', 0))
        orig_ic = abs(ic_mean_original)
        if orig_ic > 1e-8:
            retention = res_ic / orig_ic
            if retention > 0.8:
                penalties.append(1.0)
            elif retention > 0.5:
                penalties.append(0.7)
                reasons.append(f"残差因子 IC 保留率 {retention:.0%}，市值/行业解释部分预测力")
            elif retention > 0.2:
                penalties.append(0.4)
                reasons.append(f"残差因子 IC 保留率仅 {retention:.0%}，因子与市值/行业高度相关")
            else:
                penalties.append(0.1)
                reasons.append(f"残差因子 IC 保留率 {retention:.0%}，因子收益几乎完全来自市值/行业暴露")
        else:
            penalties.append(1.0)
    else:
        penalties.append(0.5)
        reasons.append("残差因子检验数据不可用")

    # 2. 双变量分组单调性（权重 40%）
    bv_df = control_results.get('bivariate', pd.DataFrame())
    if isinstance(bv_df, pd.DataFrame) and not bv_df.empty and 'monotonicity' in bv_df.columns:
        mono = bv_df['monotonicity'].mean()
        if mono > 0.5:
            penalties.append(1.0)
        elif mono > 0:
            penalties.append(0.6)
            reasons.append(f"双变量分组单调性偏弱（{mono:.2f}），控制市值后因子区分度下降")
        else:
            penalties.append(0.2)
            reasons.append("双变量分组无单调性，控制市值后因子丧失预测力")
    else:
        penalties.append(0.5)
        reasons.append("双变量分组检验数据不可用")

    score = float(np.mean(penalties)) if penalties else 0.5
    return round(score, 4), reasons


def _classify_reasons(reasons: list, turnover_stats: dict = None,
                       decay_df=None, scenario_results=None) -> tuple:
    """将未达标项分为「核心缺陷」和「特征提示」两类。

    核心缺陷（红色）：影响因子有效性的根本问题 — 否决候选
    特征提示（灰色）：因子固有属性或数据限制 — 仅影响评分，不作为否决项

    Returns:
        (core_failures, characteristic_notes)
    """
    # 被认定为「特征提示」的 reason 前缀列表
    # 注：换手相关条目已在评分处区分——高换手+净超额为负归核心缺陷，
    #     仅高换手但净超额为正归特征提示，前缀匹配不再单独豁免换手。
    # [2026-11-20] 成本不可行（毛有效、扣费后为负、需平滑/降频）归特征提示，进观察队列而非否决；
    #     近期偏弱/边际走弱属时效属性，亦归特征提示，不做核心否决。
    characteristic_patterns = [
        "衰减", "数据不可用", "数据缺失",
        "需信号平滑", "需观察衰减", "近期 IC", "边际走弱", "边际走强",
        "换手率",  # 换手属交易成本属性；仅"高换手+净超额为负且毛收益不达标"才在评分处归核心缺陷
    ]
    core_failures = []
    characteristic_notes = []

    for r in reasons:
        is_char = any(p in r for p in characteristic_patterns)
        if is_char:
            characteristic_notes.append(r)
        else:
            core_failures.append(r)

    return core_failures, characteristic_notes


_RECOMMENDATIONS = {
    "core":      ("★★★ 强烈推荐", "可直接作为多因子核心底仓，纳入主模型"),
    "satellite": ("★★ 推荐", "可作为多因子卫星成分，推荐纳入候选池"),
    "watch":     ("★ 观察", "需进一步验证或改进，暂不推荐入库"),
    "reject":    ("不推荐", "因子无效或存在根本性缺陷，拒绝入库"),
}


def evaluate_qualification(ic_stats, ls_stats, config=None,
                           decay_df=None, turnover_stats=None,
                           coverage_pct=1.0,
                           scenario_results=None,
                           control_results=None,
                           recent_ic_stats=None,
                           recent_1y_ic_stats=None):  # 近1年 IC（近期有效性 + 拐点趋势）
    """综合评估因子等级，输出三级推荐（强烈推荐/推荐/观察/不推荐）。

    评分公式（满分100分，13 维，分「全段稳健性」与「近期有效性」两组）：
      全段稳健性（90 分）
        IC 均值        × 12  （基础预测力）
        ICIR           × 10  （预测稳定性，优先 NW 自相关修正口径）
        胜率           × 10  （方向正确率）
        多空年化净收益 × 10  （扣费后实际选股收益）
        多空夏普       × 6   （收益风险比）
        分层单调性     × 10  （分组排序区分度，秩相关口径，弱分层否决）
        IC 衰减速度    × 5   （信号持久性，特征提示不否决）
        换手率         × 6   （交易成本，高换手+净超额为负时否决）
        数据覆盖率     × 5   （样本代表性）
        场景稳健性     × 8   （跨市值/牛熊/行业的表现一致性）
        残差独立性     × 8   （剔除市值/行业后的纯因子预测力）
      近期有效性（10 分）
        近1年有效性    × 6   （当前市况下是否仍有效，避免长样本稀释近期起势因子）
        IC 边际趋势    × 4   （近1年 vs 全段 IC 强弱拐点：走强/走弱/平稳）
    满分 = 100

    双门槛准入（近2年 + 全样本 ICIR）：
      - 近2年 ICIR ≥ 0.3 **且** 全样本 ICIR ≥ 0.15 → 核心因子，高权重
      - 全样本 ICIR < 0.15 **但** 近2年 ICIR ≥ 0.3 → 辅助因子，低权重（satellite）
      - 仅近半年突然走强，长期为负 → 直接淘汰（reject）

    Returns:
        {"qualified": bool, "tier": str, "reasons": [str],
         "core_failures": [str], "characteristic_notes": [str],
         "scores": {str: float}, "composite_score": float,
         "recommendation": str, "recommendation_detail": str}
        tier: "core" | "satellite" | "watch" | "reject"
    """
    if config is None:
        config = DEFAULT_CONFIG

    reasons = []
    scores = {}

    # 1. IC 均值（权重 14）— 核心否决项
    # [2026-10-15 修复] 保留 IC 实际符号用于方向判定；评分/门槛用绝对值衡量强度
    ic_signed = float(ic_stats.get("ic_mean", 0))
    ic_abs = abs(ic_signed)
    direction_sign = 1.0 if ic_signed >= 0 else -1.0   # 负 IC 因子按反转方向评价
    scores["ic"] = min(ic_abs / config.ic_threshold, 1.0) if config.ic_threshold > 0 else 0
    if ic_abs < config.ic_threshold:
        reasons.append(f"IC {ic_abs:.4f} < {config.ic_threshold}")

    # 跨维度校验（多空收益已在 runner 层按 IC 方向构建：负 IC 因子做多低值组=反转信号）：
    #   此处直接评价“按信号正确方向使用”的多空净收益；仍显著为负 → 信号经济价值失效（真·方向矛盾）。
    ls_ret_raw = ls_stats.get("annual_return", 0)
    ls_aligned = ls_ret_raw
    if ic_abs > config.ic_threshold * 0.5 and ls_aligned < -2.0:
        ic_penalty = max(1.0 - abs(ls_aligned) / 30.0, 0.3)
        scores["ic"] = min(scores["ic"], ic_penalty)
        reasons.append(f"多空净年化 {ls_aligned:.1f}%（按因子方向）显著为负，信号经济价值失效")

    # 2. ICIR（权重 10）— 核心否决项；优先采用 NW 自相关修正后的 ICIR，口径更保守
    icir_raw = ic_stats.get("icir_nw", ic_stats.get("icir", 0))
    icir = abs(icir_raw)
    scores["icir"] = min(icir / config.icir_threshold, 1.0) if config.icir_threshold > 0 else 0
    if icir < config.icir_threshold:
        reasons.append(f"ICIR(NW) {icir:.4f} < {config.icir_threshold}")

    # 3. 胜率（权重 10）— 核心否决项
    wr = ic_stats.get("win_rate", 0)
    scores["win_rate"] = min(wr / config.win_rate_threshold, 1.0) if config.win_rate_threshold > 0 else 0
    if wr < config.win_rate_threshold:
        reasons.append(f"胜率 {wr:.2%} < {config.win_rate_threshold:.0%}")

    # 4. 多空年化净收益（权重 12）— 核心否决项（按 IC 方向对齐，已扣双边成本）
    threshold_ret = config.ls_annual_return_threshold * 100
    scores["ls_return"] = min(max(ls_aligned / threshold_ret, 0), 1.0) if threshold_ret > 0 else 0
    if ls_aligned < threshold_ret:
        reasons.append(f"多空净年化 {ls_aligned:.2f}% < {threshold_ret:.0f}%")

    # 5. 多空夏普（权重 8）— 核心否决项（扣费后口径）
    ls_sharpe_raw = ls_stats.get("sharpe", 0)
    ls_sharpe = ls_sharpe_raw
    scores["ls_sharpe"] = min(max(ls_sharpe / config.ls_sharpe_threshold, 0), 1.0) if config.ls_sharpe_threshold > 0 else 0
    if ls_sharpe < config.ls_sharpe_threshold:
        reasons.append(f"多空夏普 {ls_sharpe:.4f} < {config.ls_sharpe_threshold}")

    # 6. 分层单调性（权重 10）— 核心否决项：优先用 Spearman 秩相关口径
    mono_rank = float(ls_stats.get("monotonicity_rank", ic_stats.get("monotonicity_rank", 0.0)) or 0.0)
    mono_sign = float(ls_stats.get("monotonicity", ic_stats.get("monotonicity", 0.0)) or 0.0)
    # 负 IC 反转因子的单调方向与正序相反，秩相关取绝对值衡量排序规整度
    mono_abs = abs(mono_rank) if mono_rank != 0 else abs(mono_sign)
    scores["monotonicity"] = min(mono_abs, 1.0)
    if mono_abs < 0.3:
        reasons.append(f"分层单调性偏弱（秩相关 {mono_rank:.2f}），分组排序区分度不足，不满足核心因子要求")

    # 7. IC 衰减速度（权重 6）— 特征提示，不否决
    decay_score = 1.0
    if decay_df is not None and not decay_df.empty and len(decay_df) > 1:
        first_ic = abs(decay_df["ic_mean"].iloc[0])
        last_ic = abs(decay_df["ic_mean"].iloc[-1])
        if first_ic > 1e-8:
            decay_ratio = last_ic / first_ic
            decay_score = min(decay_ratio * 2, 1.0)
    scores["decay"] = decay_score
    # 仅当衰减得分极低时添加特征提示（不否决）
    if decay_score < 0.3:
        reasons.append(f"IC衰减偏快({decay_score:.2f})，属于因子策略属性，不影响入库判断")

    # 8. 换手率（权重 6）— 高换手且净超额为负时升级为核心缺陷
    turnover_score = 1.0
    avg_to = 0.0
    if turnover_stats:
        avg_to = turnover_stats.get("avg_turnover", 0)
        turnover_score = max(1.0 - avg_to * 2, 0.0)
    scores["turnover"] = turnover_score
    high_turnover = avg_to > 0.5
    # [2026-11-20] 成本不可行降级而非否决：毛收益有效但扣费后为负 → 标注"需平滑/降频"，
    # 归入特征提示进 watch 观察队列，不在核心缺陷里直接判死；仅高换手+毛净双无效才否决。
    gross_ret = ls_stats.get("annual_return_gross", np.nan)
    gross_valid = not (gross_ret is None or (isinstance(gross_ret, float) and np.isnan(gross_ret)))
    turnover_core_failure = False  # 高换手+净超额为负且毛收益不达标 → 核心缺陷
    if high_turnover and ls_aligned < 0:
        if gross_valid and gross_ret >= config.ls_annual_return_threshold * 100:
            reasons.append(f"高换手({avg_to:.2%})扣费后净超额为负({ls_aligned:.1f}%)，"
                           f"毛年化{gross_ret:.1f}%仍有效，需信号平滑/降频后再评估（非因子失效）")
        else:
            turnover_core_failure = True
            reasons.append(f"换手率偏高({avg_to:.2%})且扣费后净超额为负({ls_aligned:.1f}%)，交易成本侵蚀收益")
    elif turnover_score < 0.5:
        reasons.append(f"换手率偏高({avg_to:.2%})，属于因子策略属性，不影响入库判断")

    # 9. 数据覆盖率（权重 5）
    coverage_score = min(coverage_pct / 0.5, 1.0)
    scores["coverage"] = coverage_score
    if coverage_pct < 0.3:
        reasons.append(f"数据覆盖率仅{coverage_pct:.0%}, 样本不足")

    # ── 10. 场景稳健性（权重 8）──
    scenario_score, scenario_reasons = calc_scenario_robustness(scenario_results, direction_sign)
    scores["scenario_robustness"] = scenario_score
    reasons.extend(scenario_reasons)

    # ── 11. 残差独立性（权重 4）──
    independence_score, ind_reasons = calc_residual_independence(control_results, ic_abs)
    scores["residual_independence"] = independence_score
    reasons.extend(ind_reasons)

    # ── 12. 近1年有效性（权重 8）：当前市况下是否仍有效，避免长样本稀释近期起势因子 ──
    recent_1y_ic = recent_1y_ic_stats.get("ic_mean") if recent_1y_ic_stats else None
    recent_1y_icir = recent_1y_ic_stats.get("icir_nw", recent_1y_ic_stats.get("icir")) if recent_1y_ic_stats else None
    if recent_1y_ic is None:
        scores["recent_validity"] = 0.5  # 无近期数据 → 中性，不惩罚也不鼓励
        reasons.append("近1年 IC 数据不可用，近期有效性按中性 0.5 计")
    else:
        r1y_abs = abs(float(recent_1y_ic))
        r1y_icir = abs(float(recent_1y_icir or 0))
        # 近期 IC 强度 + 近期 ICIR 稳定性各占一半
        s_ic = min(r1y_abs / config.ic_threshold, 1.0) if config.ic_threshold > 0 else 0
        s_icir = min(r1y_icir / config.icir_threshold, 1.0) if config.icir_threshold > 0 else 0
        scores["recent_validity"] = round(0.6 * s_ic + 0.4 * s_icir, 4)
        if r1y_abs < config.ic_threshold * 0.5:
            reasons.append(f"近1年 IC {r1y_abs:.4f} 偏弱，因子当前市况适配度不足")

    # ── 13. IC 边际趋势（权重 6）：近1年 IC 相对全段走强/走弱/平稳 ──
    if recent_1y_ic is not None and ic_abs > 1e-8:
        ratio = abs(float(recent_1y_ic)) / ic_abs  # >1 近期走强，<1 走弱
        if ratio >= 1.2:
            scores["trend"] = 1.0
            reasons.append(f"IC 边际走强（近1年 |IC| 为全段 {ratio:.1f} 倍），拐点向上")
        elif ratio >= 0.8:
            scores["trend"] = 0.7
        elif ratio >= 0.4:
            scores["trend"] = 0.4
            reasons.append(f"IC 边际走弱（近1年 |IC| 为全段 {ratio:.1f} 倍），需观察衰减")
        else:
            scores["trend"] = 0.1
            reasons.append(f"IC 显著走弱（近1年 |IC| 仅全段 {ratio:.1f} 倍），因子近期接近失效")
    else:
        scores["trend"] = 0.5  # 数据不足中性

    # 加权总分（13 维，满分 100）
    weights = {
        "ic": 12, "icir": 10, "win_rate": 10,
        "ls_return": 10, "ls_sharpe": 6,
        "monotonicity": 10,
        "decay": 5, "turnover": 6, "coverage": 5,
        "scenario_robustness": 8,
        "residual_independence": 8,
        "recent_validity": 6, "trend": 4,
    }
    composite_score = round(sum(
        scores.get(k, 0) * w for k, w in weights.items()
    ), 2) if scores else 0

    # 将 reasons 分为「核心缺陷」和「特征提示」
    core_failures, characteristic_notes = _classify_reasons(
        reasons, turnover_stats, decay_df, scenario_results
    )
    # 高换手+净超额为负且毛收益不达标：换手条目强制归核心缺陷（覆盖前缀豁免）
    if turnover_core_failure:
        for r in reasons:
            if "换手率偏高" in r and r in characteristic_notes:
                characteristic_notes.remove(r)
                core_failures.append(r)

    # ── 双门槛准入（近2年 + 全样本 ICIR） ──
    # [Citadel Alpha Lab] 解决长短周期冲突，防止短命脉冲因子入库
    if recent_ic_stats is not None:
        recent_icir = abs(recent_ic_stats.get("icir_nw", recent_ic_stats.get("icir", 0)))
        full_icir = abs(ic_stats.get("icir_nw", ic_stats.get("icir", 0)))
        full_ic_mean = abs(ic_stats.get("ic_mean", 0))

        # 情形 2：仅近半年突然走强，长期为负 → 直接淘汰
        if full_ic_mean < 0.01 and recent_icir >= 0.3:
            # 检查全样本 IC 是否长期接近零或为负
            core_failures.append(f"全样本 IC 长期微弱 ({full_ic_mean:.4f})，仅近2年走强 (ICIR={recent_icir:.2f})，属行情脉冲，淘汰")
            composite_score = min(composite_score, config.watch_composite_min - 1)

        # 情形 1：全样本偏弱但近2年稳定 → 降级为辅助因子
        elif full_icir < 0.15 and recent_icir >= 0.3:
            core_failures.append(f"全样本 ICIR={full_icir:.2f} < 0.15，近2年 ICIR={recent_icir:.2f} ≥ 0.3，定位辅助因子、低权重")
            # 强制降级到 satellite（不高于 satellite）
            if composite_score >= config.satellite_composite_min:
                composite_score = config.satellite_composite_min - 1

        # 情形 3：双达标 → 加分鼓励
        elif full_icir >= 0.15 and recent_icir >= 0.3:
            characteristic_notes.append(f"双门槛达标：全样本 ICIR={full_icir:.2f} ≥ 0.15，近2年 ICIR={recent_icir:.2f} ≥ 0.3")
            composite_score = min(composite_score + 2, 100)

    # ── 等级判定：三档推荐 + watch 观察队列 ──
    n_core = len(core_failures)

    # [2026-11-20] 近期弱、全段底子尚可 → 分流 watch 观察，不直接 reject：
    # 全段 IC/ICIR 达标、无核心缺陷，仅近期有效性或边际趋势走弱，属时效观察对象，
    # 留待下一轮滚动重估；只有全段本身无效才落 reject。
    recent_weak_only = (
        n_core == 0 and composite_score < config.watch_composite_min
        and ic_abs >= config.ic_threshold
        and icir >= config.icir_threshold * 0.5
    )

    if n_core == 0 and composite_score >= 90:
        tier = "core"
    elif composite_score >= config.satellite_composite_min:
        tier = "satellite"
    elif composite_score >= config.watch_composite_min or recent_weak_only:
        tier = "watch"
        if recent_weak_only:
            characteristic_notes.append("全段底子尚可但近期偏弱，列入观察队列，待下一轮滚动重估")
    else:
        tier = "reject"

    # qualified=True 仅用于核心/卫星（推荐入库）
    qualified = tier in ("core", "satellite")
    rec_label, rec_detail = _RECOMMENDATIONS.get(tier, ("不推荐", ""))

    # 近期/趋势元信息（供报告展示与候选池标签挂载）
    meta_tags = []
    if recent_1y_ic is not None:
        meta_tags.append(f"近1年IC={recent_1y_ic:.4f}")
    if scores.get("trend") == 1.0:
        meta_tags.append("IC拐点向上")
    elif scores.get("trend") == 0.1:
        meta_tags.append("IC近期走弱")
    if gross_valid and gross_ret >= config.ls_annual_return_threshold * 100 and ls_aligned < 0:
        meta_tags.append("高换手待降频")

    return {
        "qualified": qualified,
        "tier": tier,
        "reasons": reasons,
        "core_failures": core_failures,
        "characteristic_notes": characteristic_notes,
        "scores": scores,
        "composite_score": composite_score,
        "recommendation": rec_label,
        "recommendation_detail": rec_detail,
        # [2026-10-15 新增] 因子方向与按方向对齐的多空收益（供报告展示统一口径）
        "direction_sign": direction_sign,
        "ls_aligned_annual_return": ls_aligned,
        # [2026-11-20] 近期有效性/趋势/成本标签
        "meta_tags": meta_tags,
        "recent_1y_ic": recent_1y_ic,
        "recent_1y_icir": recent_1y_icir,
        "trend_score": scores.get("trend"),
        "recent_validity_score": scores.get("recent_validity"),
    }


def update_factor_tier(name: str, tier: str, config: Optional[EvalConfig] = None):
    """
    更新因子等级引用（不复制数据，只写引用标记）。
    替代原 export_factor_by_status。

    实际数据写入由 factor_store.FactorStore.link_factor_to_tier() 完成。
    """
    from .factor_store import FactorStore
    cfg = config or DEFAULT_CONFIG
    store = FactorStore(cfg)
    return store.link_factor_to_tier(name, tier)


def update_factor_registry(registry_path, factor_name, eval_result, ic_stats, ls_stats,
                           lifecycle_manager=None):
    """更新因子注册表，记录评测结果、生命周期阶段。

    [2026-10-12 修复] registry.json 的 factors 为 list 结构（upgrade_meta 3.0 /
    lifecycle_audit 同源）；旧实现按 dict 写，评测时崩 'list' object has no attribute 'get'。
    现统一为 list：按 name 查找更新，不存在则追加。
    """
    path = Path(registry_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            registry = json.load(f)
    else:
        registry = {"factors": [], "last_updated": "", "version": "3.0"}

    factors = registry.get("factors")
    if isinstance(factors, dict):
        # 兼容旧 dict 结构：就地转换，后续统一 list
        factors = list(factors.values())
        registry["factors"] = factors
    elif factors is None:
        factors = []
        registry["factors"] = factors

    prev = next((e for e in factors if e.get("name") == factor_name), {})
    prev_lifecycle = prev.get("lifecycle_stage", "")
    tier = eval_result.get("tier", "archive")

    tier_to_stage = {
        "core": LifecycleStage.ACTIVE,
        "satellite": LifecycleStage.EXPLORATION,
        "archive": LifecycleStage.ARCHIVED,
    }
    new_stage = tier_to_stage.get(tier, LifecycleStage.EXPLORATION)

    vh = prev.get("version_history", [])
    vh.append({
        "eval_date": str(datetime.now()),
        "tier": tier,
        "composite_score": eval_result.get("composite_score", 0),
        "ic_mean": ic_stats.get("ic_mean"),
        "icir": ic_stats.get("icir"),
        "icir_nw": ic_stats.get("icir_nw"),
        "raw_ic_mean": ic_stats.get("raw_ic_mean"),
        "raw_icir_nw": ic_stats.get("raw_icir_nw"),
        "label_basis": ic_stats.get("label_basis"),
    })

    entry = {
        "name": factor_name,
        "tier": tier,
        "lifecycle_stage": new_stage,
        "version_history": vh,
        "composite_score": eval_result.get("composite_score", 0),
        "last_eval_date": str(datetime.now()),
        "ic_mean": ic_stats.get("ic_mean"),
        "icir": ic_stats.get("icir"),
        "icir_nw": ic_stats.get("icir_nw"),
        "win_rate": ic_stats.get("win_rate"),
        "raw_ic_mean": ic_stats.get("raw_ic_mean"),
        "raw_icir": ic_stats.get("raw_icir"),
        "raw_icir_nw": ic_stats.get("raw_icir_nw"),
        "label_basis": ic_stats.get("label_basis"),
        "ls_annual_return": ls_stats.get("annual_return"),
        "ls_sharpe": ls_stats.get("sharpe"),
        "ls_max_drawdown": ls_stats.get("max_drawdown"),
        "reasons": eval_result.get("reasons", []),
        "meta_tags": eval_result.get("meta_tags", []),
        "recent_1y_ic": eval_result.get("recent_1y_ic"),
        "trend_score": eval_result.get("trend_score"),
        "recent_validity_score": eval_result.get("recent_validity_score"),
    }
    idx = next((i for i, e in enumerate(factors) if e.get("name") == factor_name), None)
    if idx is not None:
        # 保留 registry 既有字段（family/source_file/data_range 等），合并评测字段
        entry = {**factors[idx], **entry}
        factors[idx] = entry
    else:
        factors.append(entry)
    registry["last_updated"] = str(datetime.now())

    with open(path, "w", encoding="utf-8") as f:
        json.dump(registry, f, ensure_ascii=False, indent=2)

    if lifecycle_manager and prev_lifecycle != new_stage:
        lifecycle_manager.transition(factor_name, prev_lifecycle or "none", new_stage,
                                      reason=f"等级={tier}, 评分={eval_result.get('composite_score', 0):.1f}")


def handle_candidate_pool_entry(factor_name, ic_stats, ls_stats, config=None):
    """候选池写入已收敛至 factor_screen.py --admit 单一通道（P0-1，2026-10-12 单脚本化）。

    evaluate() 只更新 registry.json 与 qualified_factors 分档，
    不再直接写候选池，避免旁路绕过三关准入（相关性/边际贡献/方向一致）
    导致无效因子混入训练因子池。

    如需入池，请执行：
      python scripts/training/factor_screen.py --factor {factor_name} --deep-eval --admit
    """
    import logging
    logger = logging.getLogger("factor_screen")
    ic_mean = ic_stats.get("ic_mean", 0)
    icir = ic_stats.get("icir", 0)
    logger.info(
        f"[{factor_name}] 评测完成 (IC={ic_mean:.4f}, ICIR={icir:.2f})。"
        f"候选池准入请执行 factor_screen.py --factor {factor_name} --deep-eval --admit"
    )
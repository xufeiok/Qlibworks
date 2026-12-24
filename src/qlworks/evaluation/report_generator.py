"""
单因子评测报告生成器：输出交互式 HTML 报告。
支持最新 8 维评分、行业中性 IC、多期持有收益分析等全部优化功能。
"""

import json
import base64
import io
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots


def _load_plotly_js() -> str:
    """使用 CDN 加载 Plotly.js，避免 3MB 内联脚本导致 IDE 预览卡死。

    使用 cdn.bootcdn.net（国内可用）替代 cdn.plot.ly（国内被墙）。
    """
    return '<script src="https://cdn.bootcdn.net/ajax/libs/plotly.js/2.27.0/plotly.min.js"></script>'


class FactorReportGenerator:
    """生成单因子测评 HTML 报告。"""

    def __init__(self, factor_name: str, output_dir: str,
                 eval_start: Optional[str] = None, eval_end: Optional[str] = None):
        self.factor_name = factor_name
        self.output_dir = Path(output_dir)
        self.eval_start = eval_start
        self.eval_end = eval_end
        self.output_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _fmt(val, fmt: str = ".4f") -> str:
        """安全格式化数值，NaN/Inf 替换为 'N/A'。"""
        import math
        if val is None or (isinstance(val, float) and (math.isnan(val) or math.isinf(val))):
            return 'N/A'
        try:
            return f'{val:{fmt}}'
        except (ValueError, TypeError):
            return str(val)

    @staticmethod
    def _fmt_pct(val) -> str:
        """安全格式化百分数。"""
        import math
        if val is None or (isinstance(val, float) and (math.isnan(val) or math.isinf(val))):
            return 'N/A'
        try:
            return f'{val:.2%}'
        except (ValueError, TypeError):
            return str(val)

    def _ic_plot(self, ic_series: pd.Series) -> str:
        """IC 时间序列（柱状图）+ 累计 IC（折线图）。

        始终使用 Bar 展示每日 IC，确保围绕 0 轴分布可见。
        所有 numpy 数组显式转为 Python list，避免 Plotly 6.5.0 的二进制序列化。
        """
        fig = make_subplots(
            rows=2, cols=1,
            shared_xaxes=True,
            vertical_spacing=0.08,
            subplot_titles=("每日 IC 值", "累计 IC"),
        )

        dates = ic_series.index
        if hasattr(dates, "str"):
            dates = [str(d)[:10] for d in dates]
        vals = ic_series.values.tolist()  # numpy → list

        # 始终使用 Bar，密集时自动压缩柱宽
        colors = ["red" if v > 0 else "green" for v in vals]
        fig.add_trace(
            go.Bar(x=dates, y=vals, name="IC",
                   marker_color=colors, marker_line_width=0),
            row=1, col=1,
        )
        fig.add_hline(y=0, line_dash="dash", line_color="gray", row=1, col=1)

        cumic = ic_series.cumsum().values.tolist()  # numpy → list
        fig.add_trace(
            go.Scatter(x=dates, y=cumic, mode="lines",
                       name="累计 IC", line=dict(color="navy", width=2)),
            row=2, col=1,
        )
        fig.add_hline(y=0, line_dash="dash", line_color="gray", row=2, col=1)

        fig.update_layout(height=500, margin=dict(l=40, r=40, t=40, b=40),
                          showlegend=False)
        fig.update_xaxes(tickangle=45, nticks=20)
        return fig.to_html(include_plotlyjs=False, full_html=False)

    def _group_plot(self, group_means: pd.Series) -> str:
        """分组收益率柱状图。"""
        fig = go.Figure()
        colors = px.colors.sequential.Blues[2:2 + max(len(group_means), 1)]
        vals_safe = []
        texts = []
        any_valid = False
        for v in group_means.values:
            import math as _m
            if hasattr(v, 'item'):
                v = v.item()
            if isinstance(v, float) and (_m.isnan(v) or _m.isinf(v)):
                vals_safe.append(0.0)
                texts.append('N/A')
            else:
                any_valid = True
                vals_safe.append(float(v) * 100)
                texts.append(f'{float(v) * 100:.4f}%')
        # 全部 NaN 也画图，但显示提示信息
        fig.add_annotation(
            xref="paper", yref="paper",
            x=0.5, y=0.5,
            text="数据不足（因子分层后各分组平均收益均为 NaN）" if not any_valid else "",
            showarrow=False, font=dict(size=14, color="#94a3b8"),
        )
        fig.add_trace(go.Bar(
            x=[f"Q{i+1}" for i in group_means.index],
            y=vals_safe,
            marker_color=colors,
            text=texts,
            textposition="outside",
        ))
        fig.update_layout(
            title="分层收益率",
            xaxis_title="分组",
            yaxis_title="平均收益率 (%)",
            height=400,
            margin=dict(l=40, r=40, t=40, b=40),
        )
        return fig.to_html(include_plotlyjs=False, full_html=False)

    def _long_short_plot(self, cum_series: pd.Series, ls_stats: dict) -> str:
        """多空组合净值曲线。"""
        fig = go.Figure()
        dates = cum_series.index
        if hasattr(dates, "str"):
            dates = [str(d)[:10] for d in dates]

        fig.add_trace(go.Scatter(
            x=dates, y=cum_series.values.tolist(), mode="lines",  # numpy→list
            name="多空净值", line=dict(color="darkorange", width=2),
            fill="tozeroy", fillcolor="rgba(255,165,0,0.1)",
        ))

        annotations = [
            f"年化收益: {self._fmt(ls_stats.get('annual_return', 'N/A'), '.2f')}%",
            f"夏普比率: {self._fmt(ls_stats.get('sharpe', 'N/A'), '.4f')}",
            f"最大回撤: {self._fmt(ls_stats.get('max_drawdown', 'N/A'), '.2f')}%",
        ]
        for i, ann in enumerate(annotations):
            fig.add_annotation(
                xref="paper", yref="paper",
                x=0.02, y=0.95 - i * 0.06,
                text=ann, showarrow=False,
                font=dict(size=12, color="darkorange"),
                bgcolor="rgba(255,255,255,0.8)",
            )

        fig.update_layout(
            title="多空组合净值",
            xaxis_title="日期", yaxis_title="净值",
            height=400, margin=dict(l=40, r=40, t=40, b=40),
        )
        return fig.to_html(include_plotlyjs=False, full_html=False)

    def _ic_dist_plot(self, ic_series: pd.Series) -> str:
        """IC 分布直方图。"""
        import math as _m
        vals = [v for v in ic_series.values if not (isinstance(v, float) and (_m.isnan(v) or _m.isinf(v)))]
        fig = go.Figure()
        if not vals:
            fig.add_annotation(
                xref="paper", yref="paper", x=0.5, y=0.5,
                text="IC 数据全部为 NaN/Inf，无法绘制分布图",
                showarrow=False, font=dict(size=14, color="#94a3b8"),
            )
        else:
            fig.add_trace(go.Histogram(
                x=vals, nbinsx=40,
                marker_color="steelblue", opacity=0.75,
            ))
        fig.add_vline(x=0, line_dash="dash", line_color="red")
        fig.update_layout(
            title="IC 分布",
            xaxis_title="IC 值", yaxis_title="频次",
            height=300, margin=dict(l=40, r=40, t=40, b=40),
        )
        return fig.to_html(include_plotlyjs=False, full_html=False)

    def _sub_period_plot(self, sp_df: pd.DataFrame) -> str:
        """子时段对比图。"""
        if sp_df.empty:
            return ""
        import math as _m
        fig = make_subplots(
            rows=1, cols=3,
            subplot_titles=("IC 均值", "ICIR", "多空年化收益 (%)"),
        )
        periods = sp_df["period"].tolist()
        for col_idx, metric in enumerate(["ic_mean", "icir", "ls_ann_ret"], 1):
            vals = []
            for v in sp_df[metric].values:
                vv = v.item() if hasattr(v, 'item') else v
                if isinstance(vv, float) and (_m.isnan(vv) or _m.isinf(vv)):
                    vals.append(0.0)
                else:
                    vals.append(float(vv))
            colors = ["green" if x > 0 else "red" for x in vals]
            fig.add_trace(
                go.Bar(x=periods, y=vals, marker_color=colors,
                       text=[f"{v:.4f}" for v in vals], textposition="outside"),
                row=1, col=col_idx,
            )
        fig.update_layout(
            height=350, margin=dict(l=40, r=40, t=40, b=40),
            showlegend=False,
        )
        return fig.to_html(include_plotlyjs=False, full_html=False)

    def _turnover_plot(self, turnover_stats: dict) -> str:
        """换手率分析柱状图。"""
        q_data = turnover_stats.get('monthly_turnover_by_q', {})
        if not q_data:
            return ''
        labels = sorted(q_data.keys())
        values = [q_data[k] for k in labels]
        fig = go.Figure()
        fig.add_trace(go.Bar(
            x=labels, y=values,
            marker_color='#f59e0b',
            text=[f'{v:.1%}' for v in values],
            textposition='outside',
        ))
        fig.update_layout(
            title='各分组的月均换手率',
            xaxis_title='分组', yaxis_title='月均换手率',
            height=350, margin=dict(l=40, r=40, t=40, b=40),
        )
        return fig.to_html(include_plotlyjs=False, full_html=False)

    def _decay_plot(self, decay_df: pd.DataFrame) -> str:
        """IC 衰减折线图。

        如果所有 IC 值都接近 0，会自动调整 y 轴范围使其可见。
        如果数据完全无效，显示提示文本。
        """
        import math as _m
        x = decay_df['horizon'].values
        ic_mean = [0.0 if (isinstance(v, float) and (_m.isnan(v) or _m.isinf(v))) else float(v) for v in decay_df['ic_mean'].values]
        icir = [0.0 if (isinstance(v, float) and (_m.isnan(v) or _m.isinf(v))) else float(v) for v in decay_df['icir'].values]

        fig = go.Figure()

        # 检查是否所有 IC 均为 0
        all_zero = all(abs(v) < 1e-10 for v in ic_mean) and all(abs(v) < 1e-10 for v in icir)
        if all_zero:
            fig.add_annotation(
                xref="paper", yref="paper", x=0.5, y=0.5,
                text="IC 衰减数据全部为 0（可能因持有期标签导致各 horizon IC 均失效）",
                showarrow=False, font=dict(size=14, color="#94a3b8"),
            )

        fig.add_trace(go.Scatter(
            x=x.tolist(), y=ic_mean,  # numpy→list
            mode='lines+markers', name='IC 均值',
            line=dict(color='#8b5cf6', width=2), marker=dict(size=8),
        ))
        fig.add_trace(go.Scatter(
            x=x.tolist(), y=icir,  # numpy→list
            mode='lines+markers', name='ICIR',
            line=dict(color='#f97316', width=2, dash='dash'), marker=dict(size=8),
            yaxis='y2',
        ))

        # 强制 y 轴包含数据范围
        y1_min, y1_max = min(ic_mean), max(ic_mean)
        y2_min, y2_max = min(icir), max(icir)
        if not all_zero:
            y1_pad = max(abs(y1_max - y1_min) * 0.2, 0.001) if y1_max != y1_min else 0.001
            y2_pad = max(abs(y2_max - y2_min) * 0.2, 0.001) if y2_max != y2_min else 0.001
            y1_range = [y1_min - y1_pad, y1_max + y1_pad]
            y2_range = [y2_min - y2_pad, y2_max + y2_pad]
        else:
            y1_range = [-0.01, 0.01]
            y2_range = [-0.01, 0.01]

        fig.update_layout(
            title='IC 衰减分析',
            xaxis_title='预测期（天）',
            xaxis=dict(tickmode='array', tickvals=x.tolist()),
            yaxis=dict(title='IC 均值', range=y1_range),
            yaxis2=dict(title='ICIR', overlaying='y', side='right', range=y2_range),
            height=350, margin=dict(l=40, r=40, t=40, b=40),
            legend=dict(x=0.02, y=0.98),
        )
        return fig.to_html(include_plotlyjs=False, full_html=False)

    def _hpr_plot(self, hpr_df: pd.DataFrame) -> str:
        """多期持有收益分析柱状图。"""
        if hpr_df.empty:
            return ''
        import math as _m
        safe_vals = []
        safe_texts = []
        any_valid = False
        for v in hpr_df['ls_return']:
            vv = v.item() if hasattr(v, 'item') else v
            if isinstance(vv, float) and (_m.isnan(vv) or _m.isinf(vv)):
                safe_vals.append(0.0)
                safe_texts.append('N/A')
            else:
                any_valid = True
                safe_vals.append(float(vv) * 100)
                safe_texts.append(f'{float(vv) * 100:.2f}%')
        fig = go.Figure()
        if not any_valid:
            fig.add_annotation(xref="paper", yref="paper", x=0.5, y=0.5,
                text="数据不足（各持有期收益均为 NaN）", showarrow=False,
                font=dict(size=14, color="#94a3b8"))
        fig.add_trace(go.Bar(
            x=[f'{h}日' for h in hpr_df['horizon']],
            y=safe_vals,
            marker_color='#10b981',
            text=safe_texts,
            textposition='outside',
            width=0.5,
        ))
        fig.update_layout(
            title='不同调仓周期的多空收益',
            xaxis_title='持有周期', yaxis_title='多空收益 (%)',
            height=300, margin=dict(l=40, r=40, t=40, b=40),
        )
        return fig.to_html(include_plotlyjs=False, full_html=False)

    def _decile_nav_plot(self, decile_nav: pd.DataFrame) -> str:
        """分层净值曲线：显示全部 10 条分位组的累计净值。

        这是判断因子是否「长期分化」、「阶段性失效」的核心图表。
        G1（因子最小）→ 橙色/红，G10（因子最大）→ 蓝/紫。

        如果分组数 < 2 或各组净值完全相同，显示提示信息。
        """
        if decile_nav.empty:
            return ''

        n_groups = len(decile_nav.columns)
        if n_groups < 2:
            return f'<div style="padding:20px;text-align:center;color:#94a3b8;">分层组数不足 ({n_groups} 组)，无法绘制净值曲线</div>'

        fig = go.Figure()

        # 日期索引转字符串（numpy → list）
        dates = decile_nav.index
        if hasattr(dates, "str"):
            dates = [str(d)[:10] for d in dates]
        else:
            dates = list(dates)

        # 10 种高区分度颜色
        colors = ['#d32f2f', '#f57c00', '#fbc02d', '#7cb342', '#388e3c',
                  '#1976d2', '#1565c0', '#6a1b9a', '#c2185b', '#e91e63']

        # 检查是否所有组终值几乎相同
        final_vals = decile_nav.iloc[-1].values
        val_range = float(final_vals.max() - final_vals.min())

        # 收集各组 y 数据为 Python list，避免 Plotly 二进制序列化
        y_data = {}
        for col in decile_nav.columns:
            y_data[col] = decile_nav[col].values.tolist()

        for i, col in enumerate(decile_nav.columns):
            is_top = (i >= n_groups - 2)
            is_bottom = (i <= 1)
            fig.add_trace(go.Scatter(
                x=dates,
                y=y_data[col],  # Python list
                mode='lines',
                name=col,
                line=dict(color=colors[i % len(colors)], width=3 if is_top or is_bottom else 1.5),
                opacity=0.95 if is_top or is_bottom else 0.7,
            ))

        # 标注首尾两组的终值
        last_date = dates[-1]
        for i, col in enumerate(decile_nav.columns):
            if i == 0 or i == n_groups - 1:
                val = float(decile_nav[col].iloc[-1])
                fig.add_annotation(
                    x=last_date, y=val,
                    text=f"{col}={val:.3f}",
                    showarrow=False, xanchor='left',
                    font=dict(size=10, color=colors[i], weight='bold'),
                )

        # 如果终值差异极小，添加说明
        note = ''
        if val_range < 0.01:
            note = ' [⚠ 各组终值差异极小，因子分层效果微弱]'

        fig.update_layout(
            title=f'分层净值曲线（十分位组累计净值，G1=最小  G10=最大）{note}',
            xaxis_title='日期', yaxis_title='累计净值',
            height=480, margin=dict(l=40, r=140, t=40, b=60),
            legend=dict(orientation='v', x=1.02, y=1, xanchor='left', yanchor='top',
                       font=dict(size=9), itemsizing='constant'),
            hovermode='x unified',
            hoverlabel=dict(font_size=10),
        )
        fig.update_xaxes(tickangle=45, nticks=15)
        return fig.to_html(include_plotlyjs=False, full_html=False)

    # ── 场景压力测试图表 ──

    def _market_cap_ic_plot(self, df: pd.DataFrame) -> str:
        """分市值 IC 柱状图：按市值分组（大/中/小盘），每个指标一张子图。"""
        if df.empty:
            return ''
        metrics = [
            ('ic_mean', 'IC 均值'),
            ('icir', 'ICIR'),
            ('ls_ann_ret', '多空年化%'),
            ('ls_sharpe', '夏普'),
        ]
        fig = make_subplots(rows=1, cols=4, subplot_titles=[m[1] for m in metrics])
        colors = ['#3b82f6', '#f59e0b', '#ef4444']
        for col_idx, (metric, _) in enumerate(metrics, 1):
            import math as _m
            vals = []
            for v in df[metric].values:
                if isinstance(v, float) and (_m.isnan(v) or _m.isinf(v)):
                    vals.append(0.0)
                else:
                    vals.append(float(v))
            fig.add_trace(go.Bar(
                x=df['bucket'].values.tolist(),
                y=vals,
                marker_color=colors[:len(df)],
                text=[f'{v:.4f}' for v in vals],
                textposition='outside',
            ), row=1, col=col_idx)
        fig.update_layout(
            title='分市值检验（大/中/小盘）',
            height=350, margin=dict(l=40, r=40, t=40, b=40),
            showlegend=False,
        )
        return fig.to_html(include_plotlyjs=False, full_html=False)

    def _regime_ic_plot(self, df: pd.DataFrame) -> str:
        """牛熊分段 IC 柱状图。"""
        if df.empty:
            return ''
        import math as _m
        regime_order = ['牛市', '震荡', '熊市']
        df_plot = df.copy()
        df_plot['regime_order'] = df_plot['regime'].apply(lambda x: regime_order.index(x) if x in regime_order else 99)
        df_plot = df_plot.sort_values('regime_order')
        fig = make_subplots(rows=1, cols=3, subplot_titles=('IC 均值', 'ICIR', '多空年化收益 (%)'))
        for col_idx, metric in enumerate(['ic_mean', 'icir', 'ls_ann_ret'], 1):
            colors = ['#22c55e' if r == '牛市' else '#f97316' if r == '震荡' else '#ef4444' for r in df_plot['regime']]
            vals = [0.0 if (isinstance(v, float) and (_m.isnan(v) or _m.isinf(v))) else float(v) for v in df_plot[metric].values]
            fig.add_trace(go.Bar(
                x=list(df_plot['regime']), y=vals,  # numpy→list
                marker_color=colors,
                text=[f'{v:.4f}' for v in vals],
                textposition='outside',
            ), row=1, col=col_idx)
        fig.update_layout(height=350, margin=dict(l=40, r=40, t=40, b=40), showlegend=False)
        return fig.to_html(include_plotlyjs=False, full_html=False)

    def _sector_ic_plot(self, df: pd.DataFrame) -> str:
        """分行业板块 IC 图。"""
        if df.empty:
            return ''
        import math as _m
        fig = make_subplots(rows=1, cols=3, subplot_titles=('IC 均值', 'ICIR', '多空年化收益 (%)'))
        colors = ['#6366f1', '#8b5cf6', '#a855f7', '#d946ef', '#ec4899']
        for col_idx, metric in enumerate(['ic_mean', 'icir', 'ls_ann_ret'], 1):
            marker_c = colors[:len(df)]
            vals = [0.0 if (isinstance(v, float) and (_m.isnan(v) or _m.isinf(v))) else float(v) for v in df[metric].values]
            fig.add_trace(go.Bar(
                x=df['sector'].values.tolist(), y=vals,
                marker_color=marker_c,
                text=[f'{v:.4f}' for v in vals],
                textposition='outside',
            ), row=1, col=col_idx)
        fig.update_layout(height=350, margin=dict(l=40, r=40, t=40, b=40), showlegend=False)
        return fig.to_html(include_plotlyjs=False, full_html=False)

    @staticmethod
    def _bivariate_layer_cols(df: pd.DataFrame) -> list:
        """提取因子层收益列 q0_mean..q{N-1}_mean，按层号排序（排除 qN_mean 别名）。"""
        cols = []
        for c in df.columns:
            if len(c) >= 3 and c[0] == 'q' and c[1].isdigit() and c.endswith('_mean'):
                cols.append(c)
        return sorted(cols, key=lambda c: int(c[1:-5]))

    def _bivariate_plot(self, df: pd.DataFrame) -> str:
        """市值 × 因子层 双变量分组热力图。

        行=市值组（从小到大），列=因子层（Q1 因子值最低 → Q5 最高），
        格值为该组合的标签平均收益（未年化、未扣费）。横向同一行即控制市值
        后因子自身的分层形态，可直接读出行内 Q1→Q5 是否单调。
        """
        if df.empty:
            return ''
        layer_cols = self._bivariate_layer_cols(df)
        if not layer_cols:
            return ''
        z = (df[layer_cols].apply(pd.to_numeric, errors='coerce')
             .fillna(0).values * 100).tolist()
        y_labels = [f'市值Q{int(g) + 1}' for g in df['primary_group']]
        x_labels = [f'因子Q{int(c[1:-5]) + 1}' for c in layer_cols]
        text = [[f'{v:.3f}%' for v in row] for row in z]
        fig = go.Figure(go.Heatmap(
            z=z, x=x_labels, y=y_labels,
            text=text, texttemplate='%{text}',
            colorscale='RdBu_r', zmid=0,
            colorbar=dict(title='平均收益(%)'),
            hovertemplate='%{y} × %{x}<br>%{text}<extra></extra>',
        ))
        fig.update_layout(
            title='双变量分组：市值 × 因子层 平均收益（先控市值，再按因子分层）',
            xaxis_title='因子分层（Q1 因子值最低 → Q5 最高）',
            yaxis_title='市值分组（从小到大）',
            height=350, margin=dict(l=40, r=40, t=40, b=40),
        )
        return fig.to_html(include_plotlyjs=False, full_html=False)

    # ── 结论速览：纯 Alpha / 有效环境 / 稳定性 / 成本 / 有效期 ──

    @staticmethod
    def _safe(v, default=np.nan):
        import math
        if v is None:
            return default
        if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
            return default
        return v

    # ── 经验基准分档（A 股截面因子、5 日持有；仅供参考，非系统硬阈值） ──
    @staticmethod
    def _grade(kind: str, value):
        """按行业经验区间给出 (档位文字, 颜色)。数值口径见 _metric_guide_section。"""
        import math
        if value is None or (isinstance(value, float) and (math.isnan(value) or math.isinf(value))):
            return ("数据不足", "#94a3b8")
        try:
            v = float(value)
        except (TypeError, ValueError):
            return ("数据不足", "#94a3b8")
        a = abs(v)
        if kind == "ic":
            if a < 0.02: return ("很弱/接近无效", "#94a3b8")
            if a < 0.03: return ("偏弱", "#d97706")
            if a < 0.05: return ("可用", "#f59e0b")
            if a < 0.08: return ("较好", "#059669")
            return ("强", "#047857")
        if kind == "icir_nw":
            if a < 0.5: return ("不足", "#dc2626")
            if a < 1.0: return ("偏弱", "#d97706")
            if a < 2.0: return ("良好", "#059669")
            return ("强", "#047857")
        if kind == "win_rate":
            if v < 0.50: return ("偏弱", "#dc2626")
            if v < 0.55: return ("中性", "#d97706")
            if v < 0.60: return ("偏好", "#059669")
            return ("稳定", "#047857")
        if kind == "mono_rank":
            if a < 0.2: return ("弱", "#dc2626")
            if a < 0.3: return ("一般", "#d97706")
            if a < 0.5: return ("较好", "#059669")
            return ("强", "#047857")
        if kind == "ls_sharpe":
            if v < 0.5: return ("弱", "#dc2626")
            if v < 1.0: return ("可接受", "#d97706")
            if v < 1.5: return ("良好", "#059669")
            return ("强", "#047857")
        if kind == "ls_ann":
            if v <= 0: return ("扣费后无超额", "#dc2626")
            if v < 5: return ("偏弱", "#d97706")
            if v < 10: return ("可接受", "#f59e0b")
            return ("较好", "#059669")
        if kind == "mdd":
            if a <= 10: return ("可控", "#059669")
            if a <= 20: return ("偏大", "#d97706")
            return ("偏大/差", "#dc2626")
        if kind == "turnover":
            if v < 0.20: return ("低换手", "#059669")
            if v < 0.40: return ("中等", "#d97706")
            return ("偏高(成本敏感)", "#dc2626")
        if kind == "half_life":
            if v <= 5: return ("短周期信号", "#d97706")
            if v <= 20: return ("中短周期", "#f59e0b")
            if v <= 60: return ("中长周期", "#059669")
            return ("信号持久", "#047857")
        return ("—", "#94a3b8")

    def _operator_guide_section(self, factor_expr: Optional[str]) -> str:
        """可折叠的“本因子用到哪些算子、每个怎么算”说明。

        入参:
            factor_expr: 因子表达式文本（qlib 风格）；None 或不可解析时返回空串。
        出参:
            HTML 片段；表达式不含算子或无释义时返回空串（不占版面）。
        边界:
            解析失败一律降级为空串，不让展示层影响报告主体生成；
            只展示表达式里真正出现的算子，未出现的算子不进表。
        注意:
            释义与求值同源（operator_spec.describe_operator），改口径只需改 spec。
        """
        expr = (factor_expr or "").strip()
        if not expr:
            return ""
        try:
            from qlworks.mining.operator_glossary import describe_expression
            items = describe_expression(expr)
        except Exception:
            return ""
        if not items:
            return ""
        rows = []
        for it in items:
            name = self._escape_html(str(it.get("name", "")))
            formula = self._escape_html(str(it.get("formula", "")))
            note = self._escape_html(str(it.get("note", "")))
            cost = it.get("complexity_cost", "")
            pool = self._escape_html(str(it.get("generator_group", "") or "—"))
            rows.append(
                f'<tr><td><code>{name}</code></td>'
                f'<td>{formula}</td><td>{note}</td>'
                f'<td style="text-align:center;">{pool}</td>'
                f'<td style="text-align:center;">{self._escape_html(str(cost))}</td></tr>'
            )
        return (
            '<details class="guide">'
            '<summary>🧮 本因子用到的算子（怎么算的）</summary>'
            f'<div style="margin-top:6px;font-size:12px;color:#64748b;">'
            f'因子表达式：<code>{self._escape_html(expr)}</code>　|　'
            f'共 {len(items)} 个算子，口径与本系统求值实现一致；'
            '全量算子见 docs/算子说明书.md。</div>'
            '<table class="bench-table" style="margin-top:6px;">'
            '<thead><tr><th>算子</th><th>计算方式</th><th>口径与注意</th>'
            '<th>采样池</th><th>成本</th></tr></thead><tbody>'
            + "".join(rows) +
            '</tbody></table></details>'
        )

    @staticmethod
    def _escape_html(text: str) -> str:
        """转义 HTML 特殊字符，避免表达式或说明里的符号破坏表格结构。"""
        return (text.replace("&", "&amp;").replace("<", "&lt;")
                .replace(">", "&gt;").replace('"', "&quot;"))

    def _metric_guide_section(self, label_expr: Optional[str],
                              eval_period: Optional[dict],
                              preprocess_info: Optional[dict]) -> str:
        """顶部可折叠的“指标口径与计算方式”说明，公式与源码实现保持一致。"""
        label_txt = label_expr if label_expr else "N/A"
        period_txt = "N/A"
        if eval_period:
            period_txt = f"{eval_period.get('start', 'N/A')} ~ {eval_period.get('end', 'N/A')}"
        prep = "；".join(f"{k}={v}" for k, v in (preprocess_info or {}).items()) or "N/A"

        groups = [
            ("标签与样本", [
                ("标签（预测目标）", f"{label_txt}，即 T+1 开盘买入、持有至 T+5 收盘的 5 日收益。IC 主口径在行业+市值中性化后的残差标签上计算，原始收益 IC 仅作参考并列。"),
                ("截面与频率", "每个交易日横截面上对全部可交易股票计算因子值与未来收益的相关性，再把日 IC 跨交易日汇总为均值/波动等统计量。"),
                ("样本预处理", f"{prep}（去极值 / 标准化 / 中性化方式）。"),
            ]),
            ("IC 类指标", [
                ("IC（RankIC）", "每日截面因子排名与收益排名的 Spearman 秩相关（先各自排序再算 Pearson 相关）；报告 IC 均值为日 IC 序列的算术平均。取值 [-1,1]，绝对值越大预测力越强。"),
                ("IC 标准差", "日 IC 序列的样本标准差，衡量预测力的日间波动，越小越稳定。"),
                ("ICIR（年化）", "IC 均值 / IC 标准差 × √252（日频年化因子 252）；未修正自相关，5 日重叠标签下会系统性偏高。"),
                ("ICIR_NW（自相关修正）", "用 Newey-West HAC 稳健标准误替换普通标准差后再年化，修正重叠标签自相关造成的高估，更保守、更可信，是稳定性主参考。"),
                ("IC 胜率", "IC 与因子方向同号的交易日占比：正因子统计 IC>0，负向反转因子统计 IC<0。"),
                ("IC > 0 占比", "IC 为正的交易日比例（不随因子方向翻转）。"),
                ("t 统计量", "单样本 t 检验，判断日 IC 均值是否显著异于 0；|t|>2 约对应 p<0.05。"),
            ]),
            ("分层与多空", [
                ("单调性得分(符号)", "逐日比较相邻分组收益的涨跌方向，方向一致天数占比的均值，[-1,1]；只看方向、不看差值大小。"),
                ("单调性秩相关", "分组序号与各组平均收益的 Spearman 秩相关，[-1,1]，对组间收益差值大小敏感；±1 为严格单调，0 为无排序规律。"),
                ("多空年化收益", "最高组(Q10) 减最低组(Q1) 的日收益，转日频等效后 ×252；毛口径未扣费，净口径已扣双边滑点+冲击成本。"),
                ("年化波动", "日频等效多空收益标准差 × √252。"),
                ("夏普比率", "年化收益 / 年化波动；净夏普基于扣费后收益，毛夏普为未扣费理论值。"),
                ("最大回撤", "累计净值相对历史峰值的最大回落幅度（负值，单位 %）。"),
            ]),
            ("风险与稳定性", [
                ("VaR (95%/99%)", "多空日收益分布的 5%/1% 分位数，正常/极端情景下的最大单日损失；负值代表亏损。"),
                ("CVaR (95%/99%)", "超过 VaR 的尾部交易日平均损失，比 VaR 更能反映极端尾部风险。"),
                ("IC 半衰期", "IC 序列自相关系数衰减到 50% 所需的交易日数；越短信号衰减越快、调仓需越频繁。"),
                ("滚动 ICIR", "252 日滚动窗口内 IC 均值/标准差年化；均值衡量持续强度，标准差衡量时序稳定性（越低越稳）。"),
                ("换手率", "月内组合成分股相对上月的变更比例（Jaccard 距离）均值；越高交易成本侵蚀越多。"),
            ]),
        ]

        parts = [f'<details class="guide" open>',
                 '<summary>📖 指标口径与计算方式（回顾每个指标怎么算的）</summary>',
                 f'<div style="margin-top:6px;font-size:12px;color:#64748b;">评测区间：{period_txt}　|　下方公式与本系统源码实现一致；经验档位见各模块“怎么看”提示。</div>',
                 '<div class="guide-grid">']
        for gname, items in groups:
            parts.append(f'<div><div style="font-weight:700;color:#1a365d;margin:6px 0 2px;">{gname}</div>')
            for name, desc in items:
                parts.append(f'<div class="guide-item"><span class="g-name">{name}</span>：<span class="g-formula">{desc}</span></div>')
            parts.append('</div>')
        parts.append('</div></details>')
        return "".join(parts)

    def _benchmark_table(self, ic_stats: dict, ls_stats: dict,
                         turnover_stats: Optional[dict],
                         thresholds_info: Optional[dict]) -> str:
        """核心指标“本因子值 / 经验档位 / 系统判定线”对照表。"""
        th = thresholds_info or {}
        def _line(key, default):
            return th.get(key, default)
        # ls_ret 兼容小数比率(0.10)与百分数(10)两种传入口径
        _ls_ret_line = _line('ls_ret', 10)
        _ls_ret_line = _ls_ret_line * 100 if abs(_ls_ret_line) <= 1 else _ls_ret_line

        ic_mean = ic_stats.get("ic_mean")
        icir_nw = ic_stats.get("icir_nw") or ic_stats.get("icir")
        win_rate = ic_stats.get("win_rate")
        mono_rank = ic_stats.get("monotonicity_rank")
        ls_ann = ls_stats.get("annual_return")
        ls_sharpe = ls_stats.get("sharpe")
        mdd = ls_stats.get("max_drawdown")
        turnover = (turnover_stats or {}).get("avg_turnover")

        rows = [
            ("IC 均值(主口径)", self._fmt(ic_mean, ".4f"), "ic", ic_mean,
             f"系统线 |IC|≥{_line('ic', 0.05)}（WorldQuant 交易价值线）"),
            ("ICIR_NW", self._fmt(icir_nw, ".4f"), "icir_nw", icir_nw,
             f"系统线 ≥{_line('icir', 1.0)}（AQR 最低可接受）；准入样本外 ≥0.5"),
            ("IC 胜率", self._fmt_pct(win_rate), "win_rate", win_rate,
             f"系统线 ≥{_line('win_rate', 0.55):.0%}"),
            ("单调性秩相关", self._fmt(mono_rank, ".4f"), "mono_rank", mono_rank,
             "参考线 |ρ|≥0.3 分层较好，≥0.5 强单调"),
            ("多空净年化收益", f"{self._fmt(ls_ann, '.2f')}%", "ls_ann", ls_ann,
             f"系统线 ≥{_ls_ret_line:.0f}%"),
            ("多空夏普(净)", self._fmt(ls_sharpe, ".4f"), "ls_sharpe", ls_sharpe,
             f"系统线 ≥{_line('ls_sharpe', 1.0)}"),
            ("最大回撤", f"{self._fmt(mdd, '.2f')}%", "mdd", mdd,
             "参考：绝对值越小越好；多空组合一般 -10% 内可控"),
            ("平均换手率", self._fmt_pct(turnover), "turnover", turnover,
             "参考：月均 <20% 低、20%~40% 中、>40% 成本敏感"),
        ]

        html = ['<div class="bench" style="background:#f8fafc;border-left-color:#94a3b8;">',
                '<b>关键指标基准对照</b>（经验档位为 A 股截面因子通用参考，随股票池/周期/成本变化；“系统判定线”为本报告入库硬阈值）',
                '<table class="bench-table" style="margin-top:8px;"><tr><th>指标</th><th>本因子</th><th>经验档位</th><th>系统判定线 / 参考</th></tr>']
        for name, val, kind, raw, line in rows:
            grade, color = self._grade(kind, raw)
            html.append(
                f'<tr><td>{name}</td><td><strong>{val}</strong></td>'
                f'<td><span class="grade-pill" style="background:{color}1a;color:{color};">{grade}</span></td>'
                f'<td style="color:#64748b;">{line}</td></tr>')
        html.append('</table></div>')
        return "".join(html)

    def _build_verdict(self, ic_stats, ls_stats, scenario_results, control_results,
                       ic_half_life, rolling_ic_stability, hpr_df, decay_df,
                       turnover_stats=None):
        """汇总四块结论，返回结论卡片行列表。

        每条结论均基于本报告已算出的指标，阈值在注释中标注；数据缺失时明确写
        "数据不足"，不做无依据推断。
        """
        ic_mean = self._safe(ic_stats.get("ic_mean"), 0.0) or 0.0
        icir_nw = self._safe(ic_stats.get("icir_nw") or ic_stats.get("icir"), 0.0) or 0.0
        win_rate = self._safe(ic_stats.get("win_rate"), 0.0) or 0.0
        rank_mono = self._safe(ls_stats.get("monotonicity_rank"), 0.0) or 0.0
        net_ret = self._safe(ls_stats.get("annual_return"), 0.0) or 0.0
        gross_ret = self._safe(ls_stats.get("annual_return_gross"), net_ret) or net_ret
        net_sharpe = self._safe(ls_stats.get("sharpe"), 0.0) or 0.0
        mdd = self._safe(ls_stats.get("max_drawdown"), 0.0) or 0.0
        turnover = self._safe((turnover_stats or {}).get("avg_turnover"), np.nan)

        # 1) 纯 Alpha：残差因子（剔除市值+行业后）是否仍有独立预测力
        residual = (control_results or {}).get("residual", {}) or {}
        res_ic = self._safe(
            (residual.get("residual_ic_stats") or residual.get("ic_stats") or {}).get("ic_mean"),
            np.nan)
        res_ls_raw = self._safe(
            (residual.get("residual_ls_stats") or residual.get("ls_stats") or {}).get("annual_return"),
            np.nan)
        # 负 IC 因子按信号正确方向（反转）对齐多空收益，便于阅读
        _ic_dir = 1.0 if (ic_mean or 0) >= 0 else -1.0
        res_ls = res_ls_raw if np.isnan(res_ls_raw) else res_ls_raw * _ic_dir
        if not np.isnan(res_ic):
            if abs(res_ic) >= 0.02:
                alpha_tag, alpha_color = "独立 Alpha 较强", "#059669"
                alpha_note = (f"剔除市值/行业后残差 IC={res_ic:.4f}（|IC|={abs(res_ic):.4f}）、"
                              f"按信号方向多空年化 {res_ls:.2f}%，收益主要来自因子本身而非风格暴露。")
            elif abs(res_ic) >= 0.01:
                alpha_tag, alpha_color = "部分独立 Alpha", "#d97706"
                alpha_note = (f"剔除市值/行业后残差 IC={res_ic:.4f}（|IC|={abs(res_ic):.4f}）、"
                              f"按信号方向多空年化 {res_ls:.2f}%，存在独立预测力，但仍含部分风格成分。")
            else:
                alpha_tag, alpha_color = "非纯 Alpha（偏风格暴露）", "#dc2626"
                alpha_note = (f"剔除市值/行业后残差 IC={res_ic:.4f}，分层收益多由市值/行业等风格解释，"
                              "需与风格因子搭配或进一步中性化。")
        else:
            alpha_tag, alpha_color, alpha_note = "数据不足", "#94a3b8", "缺少市值/行业控制变量数据，无法判定纯 Alpha 属性。"

        # 2) 有效环境：分市值 / 牛熊 / 行业三段，统计有效占比
        def _env_lines(df, bucket_col):
            if df is None or df.empty:
                return None, 0, 0
            valid = df[df["ic_mean"].notna()] if "ic_mean" in df.columns else df
            n = len(valid)
            if n == 0:
                return None, 0, 0
            eff = int((valid["ic_mean"].abs() >= 0.02).sum())
            rows = []
            for _, r in valid.iterrows():
                label = str(r[bucket_col])
                # 牛熊分段带 period 时段，避免同名"熊市/震荡"重复混淆
                if "period" in r and pd.notna(r.get("period")):
                    label = f"{label}({str(r['period'])[:7]})"
                rows.append(f"{label}: IC={r['ic_mean']:.4f} / 多空 {r.get('ls_ann_ret', np.nan):.2f}%")
            return rows, eff, n

        env_parts = []
        env_ok, env_total = 0, 0
        cap_rows, c_eff, c_n = _env_lines((scenario_results or {}).get("market_cap_ic"), "bucket")
        if cap_rows:
            env_parts.append("**分市值**：" + "；".join(cap_rows))
            env_ok += c_eff; env_total += c_n
        reg_rows, r_eff, r_n = _env_lines((scenario_results or {}).get("market_regime"), "regime")
        if reg_rows:
            env_parts.append("**牛熊/震荡**：" + "；".join(reg_rows))
            env_ok += r_eff; env_total += r_n
        sec_df = (scenario_results or {}).get("industry_sector")
        if sec_df is not None and not sec_df.empty:
            s_valid = sec_df[sec_df["ic_mean"].notna()]
            s_eff = int((s_valid["ic_mean"].abs() >= 0.02).sum())
            env_parts.append(f"**行业板块**：{len(s_valid)} 个板块中 {s_eff} 个 IC 达标")
            env_ok += s_eff; env_total += len(s_valid)
        if env_total == 0:
            env_tag, env_color, env_note = "数据不足", "#94a3b8", "缺少场景分段数据，无法判断有效环境。"
        else:
            ratio = env_ok / env_total
            if ratio >= 0.75:
                env_tag, env_color = "环境普适性较好", "#059669"
            elif ratio >= 0.5:
                env_tag, env_color = "部分环境有效", "#d97706"
            else:
                env_tag, env_color = "环境依赖较强", "#dc2626"
            env_note = f"{env_ok}/{env_total} 个分段环境 IC 达标（|IC|≥0.02）。" + " ".join(env_parts)

        # 3) 稳定性：ICIR-NW / 胜率 / 秩相关单调性 / 滚动 ICIR 波动
        rs = rolling_ic_stability or {}
        rs_std = self._safe(rs.get("rolling_icir_std"), np.nan)
        has_ic = bool(ic_stats) and ic_stats.get("ic_mean") is not None
        stab_signals = []
        if not has_ic:
            stab_tag, stab_color, stab_note = "数据不足", "#94a3b8", "缺少 IC 统计数据，无法判断稳定性。"
        else:
            if abs(icir_nw) >= 1.0:
                stab_signals.append("ICIR-NW 达标")
            elif abs(icir_nw) >= 0.5:
                stab_signals.append("ICIR-NW 偏弱")
            else:
                stab_signals.append("ICIR-NW 不足")
            stab_signals.append(f"IC 胜率 {win_rate:.0%}")
            stab_signals.append(f"分层秩相关 {rank_mono:.2f}")
            if not np.isnan(rs_std):
                stab_signals.append(f"滚动 ICIR 波动 {rs_std:.2f}")
            strong = abs(icir_nw) >= 1.0 and win_rate >= 0.55 and abs(rank_mono) >= 0.3
            weak = abs(icir_nw) < 0.5 or win_rate < 0.5 or abs(rank_mono) < 0.2
            if strong:
                stab_tag, stab_color = "较稳定", "#059669"
            elif weak:
                stab_tag, stab_color = "稳定性偏弱", "#dc2626"
            else:
                stab_tag, stab_color = "稳定性一般", "#d97706"
            stab_note = "；".join(stab_signals) + "。"

        # 4) 代价：净/毛收益差（交易成本侵蚀）+ 换手 + 回撤
        cost_drag = gross_ret - net_ret
        turnover_txt = "N/A" if np.isnan(turnover) else f"{turnover:.1%}"
        has_ls = bool(ls_stats) and ls_stats.get("annual_return") is not None
        if not has_ls:
            cost_tag, cost_color, cost_note = "数据不足", "#94a3b8", "缺少多空收益数据，无法评估成本与回撤。"
        else:
            cost_parts = [
                f"毛年化 {gross_ret:.2f}% → 净年化 {net_ret:.2f}%（成本侵蚀 {cost_drag:.2f}pct）",
                f"净夏普 {net_sharpe:.2f}", f"最大回撤 {mdd:.2f}%", f"平均换手 {turnover_txt}",
            ]
            if net_ret <= 0:
                cost_tag, cost_color = "扣费后无超额", "#dc2626"
            elif gross_ret > 0 and cost_drag > gross_ret * 0.3:
                cost_tag, cost_color = "成本侵蚀偏高", "#d97706"
            else:
                cost_tag, cost_color = "成本可接受", "#059669"
            cost_note = "；".join(cost_parts) + "。"

        # 5) 有效期：IC 半衰期 + 衰减保留率 + 最佳调仓周期
        hl = ic_half_life or {}
        hl_days = hl.get("half_life_days")
        life_parts = []
        if hl_days is not None:
            life_parts.append(f"IC 半衰期约 {hl_days} 个交易日")
        if hpr_df is not None and not hpr_df.empty and hpr_df["ls_return"].notna().any():
            best_h = int(hpr_df.loc[hpr_df["ls_return"].abs().idxmax(), "horizon"])
            life_parts.append(f"最佳调仓周期约 {best_h} 日")
        if decay_df is not None and not decay_df.empty and len(decay_df) > 1:
            keep = abs(decay_df["ic_mean"].iloc[-1]) / max(abs(decay_df["ic_mean"].iloc[0]), 1e-8)
            life_parts.append(f"远期 IC 保留率 {keep:.0%}")
        if hl_days is None and not life_parts:
            life_tag, life_color, life_note = "数据不足", "#94a3b8", "缺少衰减/半衰期数据。"
        else:
            if hl_days is not None and hl_days <= 10:
                life_tag, life_color = "短周期信号", "#d97706"
            elif hl_days is not None and hl_days >= 30:
                life_tag, life_color = "信号较持久", "#059669"
            else:
                life_tag, life_color = "中短周期", "#d97706"
            life_note = "；".join(life_parts) + "。"

        rows = [
            ("纯 Alpha 属性", alpha_tag, alpha_color, alpha_note),
            ("有效环境", env_tag, env_color, env_note),
            ("稳定性", stab_tag, stab_color, stab_note),
            ("成本与回撤", cost_tag, cost_color, cost_note),
            ("信号有效期", life_tag, life_color, life_note),
        ]
        return rows

    def _verdict_section(self, rows) -> str:
        if not rows:
            return ""
        html = """<div class="section">
  <h2>结论速览（纯 Alpha / 有效环境 / 稳定性 / 成本 / 有效期）</h2>
  <div style="display:grid;grid-template-columns:repeat(auto-fill,minmax(300px,1fr));gap:12px;">"""
        for label, tag, color, note in rows:
            html += f"""<div style="background:#f8fafc;border-left:4px solid {color};border-radius:8px;padding:14px;">
      <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:6px;">
        <span style="font-size:13px;color:#64748b;">{label}</span>
        <span style="font-weight:700;color:{color};">{tag}</span>
      </div>
      <div style="font-size:12.5px;color:#475569;line-height:1.6;">{note}</div>
    </div>"""
        html += """</div>
  <p style="margin-top:10px;font-size:12px;color:#94a3b8;">判定阈值：纯 Alpha 残差 |IC|≥0.02 强 / ≥0.01 部分；环境有效分段 |IC|≥0.02；稳定性 ICIR-NW≥1.0、胜率≥55%、秩相关≥0.3；成本以扣费后净超额与成本侵蚀占比为准。所有结论仅基于本报告样本区间与当前股票池。</p>
</div>"""
        return html

    def _residual_summary_section(self, result: dict) -> str:
        """残差因子评测摘要。"""
        ic_s = result.get('residual_ic_stats', {})
        ls_s = result.get('residual_ls_stats', {})
        if not ic_s or 'ic_mean' not in ic_s:
            return ''
        control_cols = result.get('control_cols', [])
        html = f'''<div class="section">
  <h2>控制变量对冲二：残差因子评测</h2>
  <div style="padding:6px 0;">
    <p style="color:#64748b;font-size:13px;">
      控制变量: {" + ".join(control_cols)} — 每日截面回归取残差，剔除已知风险因子干扰，确认因子本源收益
    </p>
  </div>
  <table>
    <tr><th>指标</th><th>残差因子值</th></tr>
    <tr><td>IC 均值</td><td>{ic_s.get("ic_mean", 0):.6f}</td></tr>
    <tr><td>ICIR</td><td>{ic_s.get("icir", 0):.4f}</td></tr>
    <tr><td>胜率</td><td>{ic_s.get("win_rate", 0):.2%}</td></tr>
    <tr><td>多空年化收益</td><td>{ls_s.get("annual_return", 0):.2f}%</td></tr>
    <tr><td>多空夏普</td><td>{ls_s.get("sharpe", 0):.4f}</td></tr>
    <tr><td>单调性</td><td>{ls_s.get("monotonicity", 0):.4f}</td></tr>
  </table>
  <div class="bench"><b>怎么看：</b>剔除市值/行业后，|残差 IC|≥0.02 为独立 Alpha 较强、≥0.01 部分独立、&lt;0.01 说明分层收益多由风格暴露解释。残差多空仍为正，才代表收益来自因子本身而非市值/行业 Beta。<span class="ref">（经验参考）</span></div>
</div>'''
        return html

    def _size_neutral_section(self, result: dict) -> str:
        """规模分组检验（市值分布验证）。"""
        factor_stats = result.get('cap_group_factor_stats')
        cap_ic = result.get('cap_group_ic')
        if factor_stats is None or factor_stats.empty:
            return ''

        html = '<div class="section">\n  <h2>控制变量对冲三：规模分组检验（市值中性化验证）</h2>'
        html += '<div style="padding:6px 0;"><p style="color:#64748b;font-size:13px;">按市值分5组，查看因子均值分布——理想情况：各组因子均值接近0，验证中性化是否到位，避免分层收益只是市值带来的。</p></div>'
        html += '<table><tr><th>市值组</th><th>因子均值</th><th>因子标准差</th><th>标签均值</th><th>样本数</th></tr>'
        for _, row in factor_stats.iterrows():
            html += f'<tr><td>{row["cap_group"]}</td><td>{row["factor_mean"]:.6f}</td><td>{row["factor_std"]:.6f}</td><td>{row["label_mean"]:.6f}</td><td>{int(row["count"])}</td></tr>'
        html += '</table>'

        if cap_ic is not None and not cap_ic.empty:
            html += '<div style="margin-top:12px;"><table><tr><th>市值组</th><th>IC 均值</th><th>ICIR</th><th>有效天数</th></tr>'
            for _, row in cap_ic.iterrows():
                html += f'<tr><td>{row["cap_group"]}</td><td>{row["ic_mean"]:.6f}</td><td>{row["icir"]:.4f}</td><td>{int(row["n_days"])}</td></tr>'
            html += '</table></div>'

        html += '</div>'
        return html

    def generate(
        self,
        ic_stats: dict,
        group_means: pd.Series,
        ls_stats: dict,
        robustness_df: pd.DataFrame,
        preprocess_info: Optional[dict] = None,
        qual_status: bool = False,
        thresholds_info: Optional[dict] = None,
        eval_period: Optional[dict] = None,
        label_expr: Optional[str] = None,
        decay_df: Optional[pd.DataFrame] = None,
        turnover_stats: Optional[dict] = None,
        qual_result: Optional[dict] = None,
        hpr_df: Optional[pd.DataFrame] = None,
        decile_nav: Optional[pd.DataFrame] = None,
        scenario_results: Optional[dict] = None,
        control_results: Optional[dict] = None,
        # 新增：时序统计检验、风险分析、边际检验
        statistical_tests: Optional[dict] = None,
        ic_half_life: Optional[dict] = None,
        rolling_ic_stability: Optional[dict] = None,
        risk_metrics: Optional[dict] = None,
        q1_q10_significance: Optional[dict] = None,
        factor_expr: Optional[str] = None,
    ) -> str:
        """生成完整 HTML 报告。"""
        ic_series = ic_stats.get("ic_series", pd.Series())
        ls_cum = ls_stats.get("cumulative", pd.Series())

        # ── 诊断信息（HTML 注释，不展示） ──
        _diag_lines = []
        _diag_lines.append(f"decile_nav: shape={decile_nav.shape if decile_nav is not None else 'None'}, cols={list(decile_nav.columns) if decile_nav is not None and not decile_nav.empty else '[]'}")
        _diag_lines.append(f"decay_df: shape={decay_df.shape if decay_df is not None else 'None'}, ic_mean={decay_df['ic_mean'].tolist() if decay_df is not None and not decay_df.empty else '[]'}")
        _diag_lines.append(f"ic_series: len={len(ic_series)}, mean={ic_series.mean():.6f}, first_5={ic_series.head(5).tolist() if not ic_series.empty else '[]'}")
        _diag_lines.append(f"circ_mv_in_data: {(decile_nav is not None and 'circ_mv' in str(decile_nav.columns)) if False else 'N/A'}")
        html_debug = "<!--\n" + "\n".join(_diag_lines) + "\n-->"

        tier = (qual_result or {}).get("tier", "N/A")
        composite_score = (qual_result or {}).get("composite_score", 0)
        reasons = (qual_result or {}).get("reasons", [])
        core_failures = (qual_result or {}).get("core_failures", [])
        characteristic_notes = (qual_result or {}).get("characteristic_notes", [])
        recommendation = (qual_result or {}).get("recommendation", "N/A")
        recommendation_detail = (qual_result or {}).get("recommendation_detail", "")
        dim_scores = (qual_result or {}).get("scores", {})

        # 构建核心指标（主口径：中性化残差标签；原始收益 IC 作参考并列）
        _basis = ic_stats.get("label_basis", "raw")
        _ic_title = "IC 均值(中性化)" if _basis == "neutralized" else "IC 均值"
        summary_rows = [
            (_ic_title, f"{ic_stats.get('ic_mean', 0):.6f}"),
            ("IC 标准差", f"{ic_stats.get('ic_std', 0):.6f}"),
            ("ICIR（年化）", f"{ic_stats.get('icir', 0):.4f}"),
            ("ICIR_NW（自相关修正）", f"{ic_stats.get('icir_nw', 0):.4f}"),
            ("IC 胜率", f"{ic_stats.get('win_rate', 0):.2%}"),
            ("IC > 0 占比", f"{ic_stats.get('ic_positive_ratio', 0):.2%}"),
            ("t 统计量", f"{ic_stats.get('t_stat', 0):.4f}"),
            ("单调性得分(符号)", f"{ic_stats.get('monotonicity', 0):.4f}"),
            ("单调性秩相关", f"{ic_stats.get('monotonicity_rank', 0):.4f}"),
        ]

        # 原始收益口径参考列（衡量因子对未剥离风格 beta 的原始收益预测力）
        if ic_stats.get("raw_ic_mean") is not None:
            summary_rows.append(("IC 均值(原始收益·参考)", f"{ic_stats['raw_ic_mean']:.6f}"))
            summary_rows.append(("ICIR_NW(原始·参考)", f"{ic_stats.get('raw_icir_nw', 0):.4f}"))

        # 行业中性 IC
        ind_ic = ic_stats.get("industry_ic_mean")
        if ind_ic is not None:
            summary_rows.append(("行业中性 IC", f"{ind_ic:.6f}"))
            summary_rows.append(("行业中性 ICIR", f"{ic_stats.get('industry_icir', 0):.4f}"))

        # [2026-10-15 修复] 多空已在 runner 层按因子方向构建（负 IC 因子为反转后多空），
        # 摘要卡直接展示按方向多空，与评分/判定/稳健性表口径统一；负向因子加 * 标注并附脚注说明。
        _dir_sign = float((qual_result or {}).get("direction_sign", 1.0))
        _ls_ann = ls_stats.get("annual_return", 0)
        _ls_ann_vol = ls_stats.get("annual_vol", 0)
        _ls_sharpe_disp = ls_stats.get("sharpe", 0)
        _ls_mdd = ls_stats.get("max_drawdown", 0)
        _dir_mark = " *" if _dir_sign < 0 else ""

        _ls_ann_gross = ls_stats.get("annual_return_gross", _ls_ann)
        _ls_sharpe_gross = ls_stats.get("sharpe_gross", _ls_sharpe_disp)
        summary_rows += [
            ("多空净年化收益" + _dir_mark, f"{_ls_ann:.2f}%"),
            ("多空毛年化收益" + _dir_mark, f"{_ls_ann_gross:.2f}%"),
            ("多空年化波动", f"{_ls_ann_vol:.2f}%"),
            ("多空夏普(净)", f"{_ls_sharpe_disp:.4f}"),
            ("多空夏普(毛)", f"{_ls_sharpe_gross:.4f}"),
            ("多空最大回撤", f"{_ls_mdd:.2f}%"),
        ]

        if preprocess_info:
            for k, v in preprocess_info.items():
                summary_rows.append((k, str(v)))

        summary_rows.append(("综合评分", f"{composite_score:.1f}"))
        summary_rows.append(("等级", tier))
        summary_rows.append(("推荐结论", recommendation))

        # 结论速览：纯 Alpha / 有效环境 / 稳定性 / 成本 / 有效期
        verdict_rows = self._build_verdict(
            ic_stats, ls_stats, scenario_results, control_results,
            ic_half_life, rolling_ic_stability, hpr_df, decay_df,
            turnover_stats=turnover_stats,
        )

        # 开始组装 HTML
        html = f"""<!DOCTYPE html>
<!-- DIAGNOSTICS BELOW -->
{html_debug}
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>单因子评测报告 — {self.factor_name}</title>
{_load_plotly_js()}
<style>
* {{ margin: 0; padding: 0; box-sizing: border-box; }}
body {{ font-family: -apple-system, 'Segoe UI', 'PingFang SC', 'Microsoft YaHei', sans-serif; background: #f5f7fa; color: #333; padding: 20px; }}
.header {{ background: linear-gradient(135deg, #1a365d 0%, #2563eb 100%); color: white; padding: 30px 40px; border-radius: 12px; margin-bottom: 24px; }}
.header h1 {{ font-size: 28px; margin-bottom: 8px; }}
.header .subtitle {{ opacity: 0.85; font-size: 14px; }}
.section {{ background: white; border-radius: 10px; padding: 24px; margin-bottom: 20px; box-shadow: 0 1px 3px rgba(0,0,0,0.08); }}
.section h2 {{ font-size: 18px; color: #1a365d; margin-bottom: 16px; padding-bottom: 8px; border-bottom: 2px solid #e2e8f0; }}
table {{ width: 100%; border-collapse: collapse; }}
th, td {{ padding: 10px 14px; text-align: left; border-bottom: 1px solid #e2e8f0; }}
th {{ background: #f8fafc; font-weight: 600; color: #475569; font-size: 13px; }}
td {{ font-size: 14px; }}
.summary-grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(200px, 1fr)); gap: 12px; }}
.summary-item {{ background: #f8fafc; border-radius: 8px; padding: 14px; text-align: center; }}
.summary-item .label {{ font-size: 12px; color: #94a3b8; margin-bottom: 4px; }}
.summary-item .value {{ font-size: 20px; font-weight: 700; color: #1e293b; }}
.summary-item .value.pass {{ color: #059669; }}
.summary-item .value.fail {{ color: #dc2626; }}
.chart-container {{ margin-top: 16px; }}
.status-badge {{ display: inline-block; padding: 4px 12px; border-radius: 20px; font-size: 13px; font-weight: 600; }}
.status-badge.core {{ background: #d1fae5; color: #065f46; }}
.status-badge.satellite {{ background: #fef3c7; color: #92400e; }}
.status-badge.watch {{ background: #e2e8f0; color: #64748b; }}
.status-badge.reject {{ background: #fee2e2; color: #991b1b; }}
.recommend-tag {{ display: inline-block; padding: 2px 10px; border-radius: 12px; font-size: 12px; font-weight: 600; }}
.recommend-tag.strong {{ background: #d1fae5; color: #065f46; }}
.recommend-tag.ok {{ background: #fef3c7; color: #92400e; }}
.recommend-tag.watch {{ background: #f1f5f9; color: #64748b; }}
.recommend-tag.reject {{ background: #fee2e2; color: #991b1b; }}
.footer {{ text-align: center; color: #94a3b8; font-size: 12px; padding: 20px; }}
.score-bar {{ height: 8px; border-radius: 4px; margin-top: 4px; }}
.bench {{ margin-top:12px; padding:10px 14px; background:#f0f9ff; border-left:3px solid #38bdf8; border-radius:6px; font-size:12.5px; color:#475569; line-height:1.7; }}
.bench b {{ color:#1e293b; }}
.bench .ref {{ color:#94a3b8; }}
details.guide {{ background:#f8fafc; border:1px solid #e2e8f0; border-radius:10px; padding:14px 18px; margin-bottom:20px; }}
details.guide summary {{ cursor:pointer; font-weight:600; color:#1a365d; font-size:15px; }}
.guide-grid {{ display:grid; grid-template-columns:repeat(auto-fill,minmax(330px,1fr)); gap:10px 24px; margin-top:10px; }}
.guide-item {{ font-size:12.5px; line-height:1.6; }}
.guide-item .g-name {{ font-weight:600; color:#334155; }}
.guide-item .g-formula {{ color:#64748b; }}
.grade-pill {{ display:inline-block; padding:1px 9px; border-radius:10px; font-size:11px; font-weight:600; }}
table.bench-table td, table.bench-table th {{ font-size:12.5px; }}
</style>
</head>
<body>

<div class="header">
  <h1>单因子评测报告</h1>
  <div class="subtitle">
    因子名称: <strong>{self.factor_name}</strong> &nbsp;|&nbsp;
    生成时间: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M')} &nbsp;|&nbsp;
    等级: <span class="status-badge {tier}">{tier}</span>
    &nbsp;|&nbsp; 推荐: <span class="recommend-tag {'strong' if tier=='core' else 'ok' if tier=='satellite' else 'watch' if tier=='watch' else 'reject'}">{recommendation}</span>
  </div>
  <div class="header-meta" style="margin-top:12px;font-size:13px;opacity:0.9;display:flex;flex-wrap:wrap;gap:8px 20px;">
    <span>评测区间: {eval_period.get("start", "N/A") if eval_period else "N/A"} ~ {eval_period.get("end", "N/A") if eval_period else "N/A"}</span>
    <span>标签计算: {label_expr if label_expr else "N/A"}</span>
    <span>评分体系: 10 维综合评分 + 时序统计检验 + IC 质量 + 尾部风险 + 显著性检验</span>
    <span style="color:#fef3c7;">{recommendation_detail}</span>
  </div>
</div>"""

        # 指标口径与计算方式（可折叠，公式与源码一致）
        html += self._metric_guide_section(label_expr, eval_period, preprocess_info)

        # 本因子用到哪些算子、每个怎么算（与 operator_spec 释义同源，可折叠）
        html += self._operator_guide_section(factor_expr)

        # 核心指标卡片
        html += """<div class="section">
  <h2>核心指标概览</h2>
  <div class="summary-grid">"""
        for label, val in summary_rows:
            css = ""
            if label == "等级":
                css = "pass" if val in ("core", "satellite") else "fail" if val == "reject" else ""
            elif label == "推荐结论":
                css = "pass" if "推荐" in val and "不" not in val else "fail" if "不推荐" in val else ""
            html += f"""    <div class="summary-item"><div class="label">{label}</div><div class="value {css}">{val}</div></div>"""
        html += """  </div>
"""
        # 关键指标基准对照（本因子值 / 经验档位 / 系统判定线）
        html += self._benchmark_table(ic_stats, ls_stats, turnover_stats, thresholds_info)
        html += """
  <p style="margin-top:8px;font-size:12px;color:#888;">* 负 IC 因子（反转信号）的多空收益/夏普按反转方向展示（即按信号正确方向使用的收益），其余指标为原始口径。净口径已扣除双边交易成本（入场+出场+冲击），毛口径为未扣费理论价差。</p>
</div>
"""

        # 结论速览板块（紧随核心指标卡）
        html += self._verdict_section(verdict_rows)

        # 13 维评分详情（全段稳健性 90 + 近期有效性 10）
        if dim_scores:
            html += """<div class="section">
  <h2>13 维评分详情（满分 100）</h2>
  <div style="display:grid;grid-template-columns:repeat(auto-fill,minmax(280px,1fr));gap:12px;">"""
            dim_names = {
                "ic": ("IC 均值", 12), "icir": ("ICIR 稳定性(NW)", 10),
                "win_rate": ("胜率", 10), "ls_return": ("多空净收益", 10),
                "ls_sharpe": ("多空夏普", 6), "monotonicity": ("分层单调性", 10),
                "decay": ("IC 衰减", 5), "turnover": ("换手率", 6), "coverage": ("覆盖率", 5),
                "scenario_robustness": ("场景稳健性*", 8),
                "residual_independence": ("残差独立性*", 8),
                "recent_validity": ("近1年有效性#", 6),
                "trend": ("IC 边际趋势#", 4),
            }
            bar_colors = {"ic": "#2563eb", "icir": "#7c3aed", "win_rate": "#059669",
                          "ls_return": "#d97706", "ls_sharpe": "#dc2626",
                          "monotonicity": "#0891b2",
                          "decay": "#8b5cf6", "turnover": "#f59e0b", "coverage": "#0ea5e9",
                          "scenario_robustness": "#06b6d4", "residual_independence": "#14b8a6",
                          "recent_validity": "#2563eb", "trend": "#7c3aed"}
            for k, (label, weight) in dim_names.items():
                sc = dim_scores.get(k, 0)
                score_pct = sc * 100
                color = bar_colors.get(k, "#94a3b8")
                star = "*" if k in ("scenario_robustness", "residual_independence") else ""
                hash_tag = "#" if k in ("recent_validity", "trend") else ""
                # 检测是否因数据缺失导致的默认中性分
                is_default = (k in ("scenario_robustness", "residual_independence",
                                    "recent_validity", "trend") and abs(sc - 0.5) < 0.01)
                badge = '<span style="font-size:11px;color:#f59e0b;margin-left:4px;">⚠️ 无数据</span>' if is_default else ""
                bar_color = "#d1d5db" if is_default else color
                weighted = sc * weight
                html += f"""<div style="background:#f8fafc;border-radius:8px;padding:12px;">
      <div style="display:flex;justify-content:space-between;font-size:13px;">
        <span>{label}{star}{hash_tag}{badge}</span>
        <span><strong>{weighted:.2f}</strong> / {weight} 分 <span style="color:#94a3b8;font-size:11px;">(归一分 {sc:.2f} × {weight}%)</span></span>
      </div>
      <div style="background:#e2e8f0;border-radius:4px;height:6px;margin-top:6px;">
        <div style="background:{bar_color};width:{score_pct:.0f}%;height:6px;border-radius:4px;"></div>
      </div>
    </div>"""
            html += f"""</div>
    <div style="margin-top:12px;font-size:13px;color:#64748b;padding:8px 12px;background:#f0f9ff;border-radius:8px;">
      <strong>* 风格维度</strong>：场景稳健性 = 跨市值/牛熊/行业的表现一致性打分；残差独立性 = 剔除市值/行业干扰后纯因子预测力。<br>
      <strong># 近期维度</strong>：近1年有效性 = 当前市况下 IC/ICIR 强弱；IC 边际趋势 = 近1年 |IC| 相对全段的拐点（走强/平稳/走弱）。<br>
      ⚠️ <strong>无数据</strong> = 因输入数据不完整（缺少市值/行业/板块等信息），该维度使用 0.5 中性分替代实际评分。<br>
      <strong>判定标准</strong>：core = 0 项不达标；satellite = 综合分 ≥ {thresholds_info.get("satellite_min", 40) if thresholds_info else 40}；archive = 其余。
    </div>
    <div style="margin-top:8px;font-size:14px;text-align:center;padding:10px;background:#f0fdf4;border-radius:8px;">
      <strong>综合评分: {composite_score:.1f} / 100</strong> &nbsp;|&nbsp; 等级: <span class="status-badge {tier}">{tier}</span>
    </div>
  </div>"""

        # ── 时序统计检验板块（ADF + KPSS + Ljung-Box） ──
        if statistical_tests:
            adf = statistical_tests.get("adf", {})
            kpss_res = statistical_tests.get("kpss", {})
            lb = statistical_tests.get("ljungbox", {})
            verdict = statistical_tests.get("stationarity_verdict", "N/A")
            html += f"""<div class="section">
  <h2>时序统计检验</h2>
  <div style="padding:6px 0;"><p style="color:#64748b;font-size:13px;">
    因子截面均值的时序分析。ADF + KPSS 联合判定序列平稳性；Ljung-Box 检验是否存在自相关结构（白噪声检验）。
    对反转因子：稳定平稳 + 非白噪声 → 因子存在可预测的自相关结构。
  </p></div>
  <table>
    <tr><th>检验</th><th>统计量</th><th>P 值</th><th>结论</th></tr>
    <tr>
      <td>ADF 单位根检验</td>
      <td>{adf.get("adf_stat", "N/A")}</td>
      <td>{adf.get("p_value", "N/A")}</td>
      <td><span style="color:{'#059669' if adf.get('is_stationary') else '#dc2626'};">{'平稳' if adf.get('is_stationary') else '非平稳'}</span></td>
    </tr>
    <tr>
      <td>KPSS 平稳性检验</td>
      <td>{kpss_res.get("kpss_stat", "N/A")}</td>
      <td>{kpss_res.get("p_value", "N/A")}</td>
      <td><span style="color:{'#059669' if kpss_res.get('is_stationary') else '#dc2626'};">{'平稳' if kpss_res.get('is_stationary') else '非平稳'}</span></td>
    </tr>
    <tr>
      <td>Ljung-Box 白噪声检验</td>
      <td>{lb.get("lb_stat", "N/A")}</td>
      <td>{lb.get("lb_pvalue", "N/A")}</td>
      <td><span style="color:{'#dc2626' if not lb.get('is_white_noise') else '#059669'};">{'非白噪声（有自相关结构）' if not lb.get('is_white_noise') else '白噪声'}</span></td>
    </tr>
    <tr>
      <td colspan="4" style="text-align:center;font-weight:600;">
        综合平稳性判定: <span style="color:{'#059669' if verdict in ('平稳',) else '#d97706'};">{verdict}</span>
        &nbsp;|&nbsp; 样本量: {adf.get("n_obs", 0)} 个交易日
      </td>
    </tr>
  </table>
</div>"""

        # ── IC 半衰期 + 滚动 IC 稳定性 ──
        if ic_half_life or rolling_ic_stability:
            hl = ic_half_life or {}
            rs = rolling_ic_stability or {}
            hl_days = hl.get("half_life_days")
            hl_display = f"{hl_days} 天" if hl_days is not None else "N/A"
            hl_color = "#059669" if (hl_days and hl_days <= 60) else "#d97706" if hl_days else "#94a3b8"
            html += f"""<div class="section">
  <h2>IC 质量分析</h2>
  <table>
    <tr><th>指标</th><th>数值</th><th>说明</th></tr>
    <tr>
      <td>IC 半衰期</td>
      <td style="color:{hl_color};font-weight:600;">{hl_display}</td>
      <td>IC 自相关衰减到 50% 所需天数。越短 → 调仓频率需越高；越长 → 信号越持久</td>
    </tr>
    <tr>
      <td>IC 衰减率 (lag-1 ACF)</td>
      <td>{hl.get("decay_rate", "N/A")}</td>
      <td>IC 序列的一阶自相关系数</td>
    </tr>
    <tr>
      <td>滚动 ICIR 均值</td>
      <td>{rs.get("rolling_icir_mean", "N/A")}</td>
      <td>252 日滚动 ICIR 的均值（越高越好）</td>
    </tr>
    <tr>
      <td>滚动 ICIR 标准差</td>
      <td style="color:{(rs.get('rolling_icir_std') or 0) < 2 and '#059669' or (rs.get('rolling_icir_std') or 0) < 4 and '#d97706' or '#dc2626'};">{rs.get("rolling_icir_std", "N/A")}</td>
      <td>滚动 ICIR 的标准差（越低越稳定）</td>
    </tr>
    <tr>
      <td>滚动 IC 波动率</td>
      <td>{rs.get("ic_rolling_vol", "N/A")}</td>
      <td>滚动窗口内 IC 标准差的均值</td>
    </tr>
  </table>
  <div class="bench"><b>怎么看：</b>半衰期 ≤5 日为短周期信号（需高频调仓）、5~20 日中短、20~60 日中长、&gt;60 日信号持久。滚动 ICIR 均值越高越好；其标准差 &lt;2 较稳、2~4 一般、&gt;4 时序波动偏大。<span class="ref">（经验参考）</span></div>
</div>"""

        # ── VaR/CVaR 尾部风险 ──
        if risk_metrics:
            var_95 = risk_metrics.get("var_95", 0)
            cvar_95 = risk_metrics.get("cvar_95", 0)
            var_99 = risk_metrics.get("var_99", 0)
            cvar_99 = risk_metrics.get("cvar_99", 0)
            mdd = risk_metrics.get("max_drawdown", 0)
            mdd_dur = risk_metrics.get("max_drawdown_duration", 0)
            html += f"""<div class="section">
  <h2>尾部风险分析</h2>
  <div style="padding:6px 0;"><p style="color:#64748b;font-size:13px;">
    多空组合日收益的风险度量。VaR 衡量正常市场下的最大损失；CVaR 衡量极端情况下的平均损失。
  </p></div>
  <table>
    <tr><th>指标</th><th>数值</th></tr>
    <tr><td>VaR (95%)</td><td>{var_95:.6f}</td></tr>
    <tr><td>CVaR (95%)</td><td>{cvar_95:.6f}</td></tr>
    <tr><td>VaR (99%)</td><td>{var_99:.6f}</td></tr>
    <tr><td>CVaR (99%)</td><td>{cvar_99:.6f}</td></tr>
    <tr><td>最大回撤</td><td style="color:#dc2626;">{mdd:.2%}</td></tr>
    <tr><td>最长回撤持续期</td><td>{mdd_dur} 个交易日</td></tr>
    <tr><td colspan="2" style="text-align:center;font-size:12px;color:#94a3b8;">参考: VaR/CVaR 为负值代表损失；正值代表收益（多空组合整体为正时）</td></tr>
  </table>
  <div class="bench"><b>怎么看：</b>VaR 是正常/极端情景下的单日最大损失分位数，CVaR 是越过 VaR 后的尾部平均损失——CVaR 比 VaR 更负，说明尾部更厚、极端日亏损更重。多空组合日 VaR95 一般在 -2% 以内较可控；回撤持续期越长，修复等待越久。<span class="ref">（经验参考）</span></div>
</div>"""

        # ── Q1 vs Q10 差异显著性 ──
        if q1_q10_significance:
            t_sig = q1_q10_significance.get("t_significant", False)
            mw_sig = q1_q10_significance.get("mw_significant", False)
            t_p = q1_q10_significance.get("t_pvalue", 1)
            mw_p = q1_q10_significance.get("mw_pvalue", 1)
            diff = q1_q10_significance.get("diff_mean", 0)
            html += f"""<div class="section">
  <h2>Q1 vs Q10 差异显著性检验</h2>
  <div style="padding:6px 0;"><p style="color:#64748b;font-size:13px;">
    Q1（最低因子分组）与 Q10（最高因子分组）的收益差异是否统计上显著。
    若两种检验都显著 → 因子的分层能力不只是随机噪声。
  </p></div>
  <table>
    <tr><th>检验方法</th><th>统计量</th><th>P 值</th><th>是否显著</th></tr>
    <tr>
      <td>Welch's t-test（均值差异）</td>
      <td>{q1_q10_significance.get("t_stat", "N/A")}</td>
      <td>{t_p}</td>
      <td><span style="color:{'#059669' if t_sig else '#94a3b8'};">{'显著 (p<0.05)' if t_sig else '不显著'}</span></td>
    </tr>
    <tr>
      <td>Mann-Whitney U 检验（非参数）</td>
      <td>{q1_q10_significance.get("mw_stat", "N/A")}</td>
      <td>{mw_p}</td>
      <td><span style="color:{'#059669' if mw_sig else '#94a3b8'};">{'显著 (p<0.05)' if mw_sig else '不显著'}</span></td>
    </tr>
    <tr>
      <td colspan="4" style="text-align:center;">
        Q1 均值: {q1_q10_significance.get("q1_mean", 0):.6f} &nbsp;|&nbsp;
        Q10 均值: {q1_q10_significance.get("q10_mean", 0):.6f} &nbsp;|&nbsp;
        Q1 - Q10 差异: <span style="color:{'#059669' if diff < 0 else '#dc2626'};font-weight:600;">{diff:.6f}</span>
        &nbsp;|&nbsp; Q1 样本: {q1_q10_significance.get("q1_n", 0)} &nbsp; Q10 样本: {q1_q10_significance.get("q10_n", 0)}
      </td>
    </tr>
  </table>
  <div class="bench"><b>怎么看：</b>p&lt;0.05 视为组间收益差异统计显著；t 检验（参数）与 Mann-Whitney U（非参数）都显著，分层能力才较可靠；仅一种显著或都不显著，可能是随机噪声，需结合 IC 与单调性综合判断。<span class="ref">（经验参考）</span></div>
</div>"""

        # IC 分析
        if not ic_series.empty:
            html += f"""<div class="section">
  <h2>IC 分析</h2>
  <div class="chart-container">{self._ic_plot(ic_series)}</div>
  <div class="chart-container" style="display:inline-block;width:48%">{self._ic_dist_plot(ic_series)}</div>
  <div class="bench"><b>怎么看：</b>经验上 |IC| &lt;0.02 很弱、0.02~0.03 偏弱、0.03~0.05 可用、0.05~0.08 较好、≥0.08 强。正因子看累计 IC 是否稳步上行、日 IC 是否多数在 0 轴上方；IC 日间波动越小、胜率越高，信号越稳。<span class="ref">（经验参考，非硬阈值）</span></div>
"""

        # 分层收益率
        if not group_means.empty:
            safe_vals = [0 if (isinstance(v, float) and (np.isnan(v) or np.isinf(v))) else v for v in group_means.values]
            group_str = f"""
  <div class="chart-container" style="display:inline-block;width:55%">{self._group_plot(group_means)}</div>
  <div style="display:inline-block;width:42%;vertical-align:top;padding-left:20px">
    <h3 style="font-size:14px;color:#475569;margin-bottom:8px">多空组合统计</h3>
    <table>
      <tr><th>指标</th><th>数值</th></tr>
      <tr><td>净年化收益率</td><td>{self._fmt(ls_stats.get('annual_return', 'N/A'), '.2f')}%</td></tr>
      <tr><td>毛年化收益率</td><td>{self._fmt(ls_stats.get('annual_return_gross', 'N/A'), '.2f')}%</td></tr>
      <tr><td>年化波动率</td><td>{self._fmt(ls_stats.get('annual_vol', 'N/A'), '.2f')}%</td></tr>
      <tr><td>夏普比率(净)</td><td>{self._fmt(ls_stats.get('sharpe', 'N/A'), '.4f')}</td></tr>
      <tr><td>最大回撤</td><td>{self._fmt(ls_stats.get('max_drawdown', 'N/A'), '.2f')}%</td></tr>
      <tr><td>单调性(符号/秩相关)</td><td>{self._fmt(ls_stats.get('monotonicity', 'N/A'), '.4f')} / {self._fmt(ls_stats.get('monotonicity_rank', 'N/A'), '.4f')}</td></tr>
    </table>
    <div class="bench" style="margin-top:10px;"><b>怎么看：</b>多空夏普(净) &lt;0.5 弱、0.5~1.0 可接受、1.0~1.5 良好、≥1.5 强；净年化 ≤0 说明扣费后无超额。单调性秩相关 |ρ|≥0.3 分层尚可、≥0.5 强单调，接近 0 表示各组收益排序混乱。<span class="ref">（经验参考）</span></div>
  </div>
</div>"""
            html += group_str
        else:
            html += "</div>"

        # 多空净值
        if not ls_cum.empty:
            html += f"""<div class="section">
  <h2>多空组合净值曲线</h2>
  <div class="chart-container">{self._long_short_plot(ls_cum, ls_stats)}</div>
</div>"""

        # 分层净值曲线（10条分位组累计净值）
        if decile_nav is not None and not decile_nav.empty:
            html += f"""<div class="section">
  <h2>分层净值曲线</h2>
  <div style="padding:6px 0;">
    <p style="color:#64748b;font-size:13px;">
      十分位分组累计净值，G1=因子值最小组合，G10=因子值最大组合。
      理想状态：G10 >> G1 长期分化，且曲线走势平稳；若某段所有组交织在一起，说明因子阶段性失效。
    </p>
  </div>
  <div class="chart-container">{self._decile_nav_plot(decile_nav)}</div>
</div>"""

        # 换手率
        if turnover_stats and turnover_stats.get('monthly_turnover_by_q'):
            html += f"""<div class="section">
  <h2>换手率分析</h2>
  <div class="chart-container">{self._turnover_plot(turnover_stats)}</div>
  <div style="margin-top:8px;font-size:13px;color:#64748b;">
    平均换手率: {turnover_stats.get('avg_turnover', 0):.2%} &nbsp;|&nbsp;
    最高分组换手率: {turnover_stats.get('max_turnover', 0):.2%}
  </div>
  <div class="bench"><b>怎么看：</b>月均换手 &lt;20% 低、20%~40% 中等、&gt;40% 偏高。高换手会被双边滑点与冲击成本侵蚀，必须结合净年化/净夏普判断是否可行；毛收益很高但净收益被成本吃掉，属成本不可行。<span class="ref">（经验参考）</span></div>
</div>"""

        # IC 衰减
        if decay_df is not None and not decay_df.empty:
            html += f"""<div class="section">
  <h2>IC 衰减分析</h2>
  <div class="chart-container">{self._decay_plot(decay_df)}</div>"""
            if len(decay_df) > 1:
                decay_ratio = abs(decay_df["ic_mean"].iloc[-1]) / max(abs(decay_df["ic_mean"].iloc[0]), 1e-8)
                html += f"""  <div style="margin-top:8px;font-size:13px;color:#64748b;">
    60日 IC 保留率: {decay_ratio:.1%} (1日 IC={abs(decay_df['ic_mean'].iloc[0]):.6f}, {decay_df['horizon'].iloc[-1]}日 IC={abs(decay_df['ic_mean'].iloc[-1]):.6f})
  </div>"""
            html += """  <div class="bench"><b>怎么看：</b>远期 IC 保留率越高信号越持久：&gt;50% 偏持久、20%~50% 中等、&lt;20% 衰减较快。衰减曲线快速下行的因子只适合短周期调仓；各 horizon IC 同号，方向才稳定。<span class="ref">（经验参考）</span></div>
"""
            html += "</div>"

        # 多期持有收益
        if hpr_df is not None and not hpr_df.empty:
            if hpr_df["ls_return"].notna().any() and (hpr_df["ls_return"].abs() > 0).any():
                best_horizon = hpr_df.loc[hpr_df["ls_return"].abs().idxmax(), "horizon"]
            else:
                best_horizon = 5
            # 动态定位最高分位列：hpr_df 的最高组列名为 q{quantiles-1}_mean（如 quantiles=10 → q9_mean）
            q_cols = [c for c in hpr_df.columns
                      if str(c).startswith("q") and str(c).endswith("_mean") and str(c)[1:-5].isdigit()]
            qN_col = max(q_cols, key=lambda c: int(str(c)[1:-5])) if q_cols else "qN_mean"
            qN_label = f"Q{int(str(qN_col)[1:-5]) + 1}收益" if q_cols else "QN收益"
            html += f"""<div class="section">
  <h2>多期持有收益分析</h2>
  <div class="chart-container">{self._hpr_plot(hpr_df)}</div>
  <div style="margin-top:8px;font-size:13px;color:#64748b;">
    最佳调仓周期: <strong>{int(best_horizon)} 日</strong> &nbsp;|&nbsp;
  </div>
  <div class="bench"><b>怎么看：</b>最佳调仓周期取多空收益绝对值最大的持有期。短周期（1~5 日）占优说明信号衰减快、需高频调仓，要重点盯换手与成本；长周期（20 日以上）占优更适合低频配置，容量通常更好。各持有期单调性为正且多空收益不转负为佳。<span class="ref">（经验参考）</span></div>
  <div style="margin-top:12px">
    <table><tr><th>持有期</th><th>Q1收益</th><th>{qN_label}</th><th>多空收益</th><th>单调性</th></tr>"""
            def _safe_pct(v):
                import math as _m
                if v is None:
                    return 'N/A'
                if hasattr(v, 'item'):
                    v = v.item()
                if isinstance(v, float) and (_m.isnan(v) or _m.isinf(v)):
                    return 'N/A'
                return f'{float(v) * 100:.4f}%'
            for _, row in hpr_df.iterrows():
                ls = _safe_pct(row.get("ls_return", 0))
                q0 = _safe_pct(row.get("q0_mean", 0))
                q5 = _safe_pct(row.get(qN_col, 0))
                html += f"<tr><td>{int(row['horizon'])}日</td><td>{q0}</td><td>{q5}</td><td>{ls}</td><td>{row.get('monotonicity',0):.4f}</td></tr>"
            html += """</table>
  </div>
</div>"""

        # 稳健性检验
        if isinstance(robustness_df, pd.DataFrame) and not robustness_df.empty:
            html += f"""<div class="section">
  <h2>稳健性检验（子时段）</h2>
  <div class="chart-container">{self._sub_period_plot(robustness_df)}</div>
  <div class="bench"><b>怎么看：</b>理想情况下各子时段 IC 同号、ICIR 不转负、多空年化不深度为负。多数时段 |IC|≥0.02 视为跨期稳健；若只在个别时段有效、其余失效，属环境依赖型因子，组合中需搭配其他风格因子对冲。<span class="ref">（经验参考）</span></div>
  <div style="margin-top:16px">
    <table><tr>"""
            for col in robustness_df.columns:
                html += f"<th>{col}</th>"
            html += "</tr>"
            for _, row in robustness_df.iterrows():
                html += "<tr>"
                for val in row:
                    html += f"<td>{val if not isinstance(val, float) else f'{val:.4f}'}</td>"
                html += "</tr>"
            html += """</table>
  </div>
</div>"""

        # ── 场景压力测试：分市值IC ──
        if scenario_results:
            mc_df = scenario_results.get('market_cap_ic', pd.DataFrame())
            if isinstance(mc_df, pd.DataFrame) and not mc_df.empty:
                html += f'''<div class="section">
  <h2>场景压力测试一：分市值分组检验</h2>
  <div style="padding:6px 0;"><p style="color:#64748b;font-size:13px;">检验因子在大盘/中盘/小盘股中是否都有效，避免因子仅在小盘生效、大盘完全失效。</p></div>
  <div class="bench"><b>怎么看（场景通用）：</b>理想因子在大/中/小盘、牛/震荡/熊、各板块 IC 同号且不转负、多空不深度为负。若仅单一类环境有效、其余失效，属环境依赖型，组合中需搭配其他风格因子；分段 |IC|≥0.02 记为该环境有效。<span class="ref">（经验参考）</span></div>
  <div class="chart-container">{self._market_cap_ic_plot(mc_df)}</div>
  <div style="margin-top:12px">
    <table><tr><th>市值组</th><th>IC均值</th><th>ICIR</th><th>胜率</th><th>多空年化%</th><th>夏普</th><th>最大回撤%</th><th>单调性</th><th>天数</th></tr>'''
                for _, row in mc_df.iterrows():
                    html += f'<tr><td>{row["bucket"]}</td><td>{row["ic_mean"]:.6f}</td><td>{row["icir"]:.4f}</td><td>{row["win_rate"]:.2%}</td><td>{row["ls_ann_ret"]:.2f}</td><td>{row["ls_sharpe"]:.4f}</td><td>{row["max_drawdown"]:.2f}</td><td>{row["monotonicity"]:.4f}</td><td>{int(row["n_days"])}</td></tr>'''
                html += '</table></div></div>'

            regime_df = scenario_results.get('market_regime', pd.DataFrame())
            if isinstance(regime_df, pd.DataFrame) and not regime_df.empty:
                html += f'''<div class="section">
  <h2>场景压力测试二：牛熊/震荡市分段检验</h2>
  <div style="padding:6px 0;"><p style="color:#64748b;font-size:13px;">很多因子只在牛市有效，熊市持续回撤。按沪深300实际走势分段独立测算IC、分层收益。</p></div>
  <div class="chart-container">{self._regime_ic_plot(regime_df)}</div>
  <div style="margin-top:12px">
    <table><tr><th>行情</th><th>时段</th><th>IC均值</th><th>ICIR</th><th>胜率</th><th>多空年化%</th><th>夏普</th><th>最大回撤%</th><th>单调性</th><th>天数</th></tr>'''
                for _, row in regime_df.iterrows():
                    html += f'<tr><td>{row["regime"]}</td><td>{row.get("period","")}</td><td>{row["ic_mean"]:.6f}</td><td>{row["icir"]:.4f}</td><td>{row["win_rate"]:.2%}</td><td>{row["ls_ann_ret"]:.2f}</td><td>{row["ls_sharpe"]:.4f}</td><td>{row["max_drawdown"]:.2f}</td><td>{row["monotonicity"]:.4f}</td><td>{int(row["n_days"])}</td></tr>'''
                html += '</table></div></div>'

            sector_df = scenario_results.get('industry_sector', pd.DataFrame())
            if isinstance(sector_df, pd.DataFrame) and not sector_df.empty:
                html += f'''<div class="section">
  <h2>场景压力测试三：分行业板块检验</h2>
  <div style="padding:6px 0;"><p style="color:#64748b;font-size:13px;">周期/消费/制造/金融/科技五大板块独立评测，验证因子是否全行业通用。</p></div>
  <div class="chart-container">{self._sector_ic_plot(sector_df)}</div>
  <div style="margin-top:12px">
    <table><tr><th>板块</th><th>IC均值</th><th>ICIR</th><th>胜率</th><th>多空年化%</th><th>夏普</th><th>最大回撤%</th><th>单调性</th><th>股票数</th></tr>'''
                for _, row in sector_df.iterrows():
                    html += f'<tr><td>{row["sector"]}</td><td>{row["ic_mean"]:.6f}</td><td>{row["icir"]:.4f}</td><td>{row["win_rate"]:.2%}</td><td>{row["ls_ann_ret"]:.2f}</td><td>{row["ls_sharpe"]:.4f}</td><td>{row["max_drawdown"]:.2f}</td><td>{row["monotonicity"]:.4f}</td><td>{int(row.get("n_stocks",0))}</td></tr>'''
                html += '</table></div></div>'

        # ── 控制变量对冲 ──
        if control_results:
            bv_df = control_results.get('bivariate', pd.DataFrame())
            if isinstance(bv_df, pd.DataFrame) and not bv_df.empty:
                layer_cols = self._bivariate_layer_cols(bv_df)
                layer_head = ''.join(f'<th>因子Q{int(c[1:-5]) + 1}</th>' for c in layer_cols)
                html += f'''<div class="section">
  <h2>控制变量对冲一：双变量分组（剔除市值干扰）</h2>
  <div style="padding:6px 0;"><p style="color:#64748b;font-size:13px;">先按市值分5组，再在每个市值组内按因子分5组，检验因子在控制市值后是否仍有独立预测力。格内为该（市值组, 因子层）组合的标签平均收益（未年化、未扣费）；横向读同一市值组内因子 Q1→Q5 是否单调，即剔除市值后的分层力。</p></div>
  <div class="chart-container">{self._bivariate_plot(bv_df)}</div>
  <div style="margin-top:12px">
    <table><tr><th>市值组</th>{layer_head}<th>组内多空收益</th><th>天数</th></tr>'''
                for _, row in bv_df.iterrows():
                    layer_cells = ''.join(f'<td>{float(row[c]):.6f}</td>' for c in layer_cols)
                    html += f'<tr><td>Q{int(row["primary_group"]) + 1}</td>{layer_cells}<td>{float(row["ls_return"]):.6f}</td><td>{int(row["n_days"])}</td></tr>'
                html += '</table></div></div>'

            residual_res = control_results.get('residual', {})
            if residual_res:
                html += self._residual_summary_section(residual_res)

            size_res = control_results.get('size_neutral', {})
            if size_res:
                html += self._size_neutral_section(size_res)

        # 等级判定详情
        if reasons:
            html += f"""<div class="section">
  <h2>等级判定详情</h2>
  <div style="margin-top:8px;">
    <p>
      <strong>等级: {tier}</strong> （综合评分: {composite_score:.1f}）&nbsp;|&nbsp;
      推荐: <span class="recommend-tag {'strong' if tier=='core' else 'ok' if tier=='satellite' else 'watch' if tier=='watch' else 'reject'}">{recommendation}</span>
      &nbsp;—&nbsp; {recommendation_detail}
    </p>"""
            if core_failures:
                html += f"""    <p style="margin-top:10px;color:#dc2626;font-weight:600;">🔴 核心缺陷（否决项）:</p>
    <ul style="margin-left:20px;color:#dc2626;">"""
                for r in core_failures:
                    html += f"<li style='margin-top:4px;'>{r}</li>"
                html += """</ul>"""
            if characteristic_notes:
                html += f"""    <p style="margin-top:10px;color:#94a3b8;font-weight:600;">⚪ 特征提示（不影响入库判断）:</p>
    <ul style="margin-left:20px;color:#94a3b8;">"""
                for r in characteristic_notes:
                    html += f"<li style='margin-top:4px;'>{r}</li>"
                html += """</ul>"""
            if not core_failures and not characteristic_notes:
                html += """    <p style="margin-top:8px;color:#059669;font-weight:600;">✓ 所有维度均达标，无否决项</p>"""
            html += """
  </div>
</div>"""

        html += f"""<div class="footer">
  单因子评测系统 · Qlibworks · 报告自动生成
</div>
</body>
</html>"""
        return html

    def save(self, html_content: str) -> str:
        """保存 HTML 报告到文件（文件名含因子名+评测时间段+时间戳）。

        写完后自动归档同一因子的旧时间戳报告到
        factor_data/reports/_archive/<tier>/（不删除），主目录只保留最新一份，
        避免崩溃重跑/补评造成同因子多份报告混淆。
        """
        safe_name = self.factor_name.replace("/", "_").replace("\\", "_").replace(" ", "_")
        period = ""
        if self.eval_start or self.eval_end:
            s = (self.eval_start or "")[:10]
            e = (self.eval_end or "")[:10]
            period = f"_{s}_{e}"
        ts = pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")
        path = self.output_dir / f"{safe_name}{period}_{ts}.html"
        path.write_text(html_content, encoding="utf-8")
        try:
            from .report_archive import archive_previous_reports, factor_report_key

            archive_previous_reports(
                self.output_dir,
                keep_path=path,
                key_func=lambda name: factor_report_key(name, safe_name),
            )
        except Exception as exc:  # noqa: BLE001
            # 归档是清理动作，失败不得影响报告落盘结果
            print(f"[报告归档] 归档跳过（{safe_name}）: {exc}")
        return str(path)

    def export_summary_csv(self, ic_stats: dict, ls_stats: dict, qual_status: bool, path: str,
                           qual_result: Optional[dict] = None):
        """导出评测摘要 CSV。"""
        rows = []
        base = {
            "factor": self.factor_name,
            "ic_mean": ic_stats.get("ic_mean", 0),
            "icir": ic_stats.get("icir", 0),
            "icir_nw": ic_stats.get("icir_nw", 0),
            "win_rate": ic_stats.get("win_rate", 0),
            "label_basis": ic_stats.get("label_basis"),
            "raw_ic_mean": ic_stats.get("raw_ic_mean"),
            "raw_icir_nw": ic_stats.get("raw_icir_nw"),
            "monotonicity": ic_stats.get("monotonicity", 0),
            "monotonicity_rank": ic_stats.get("monotonicity_rank", 0),
            "ls_annual_return_net": ls_stats.get("annual_return", 0),
            "ls_annual_return_gross": ls_stats.get("annual_return_gross", 0),
            "ls_sharpe": ls_stats.get("sharpe", 0),
            "ls_max_drawdown": ls_stats.get("max_drawdown", 0),
            "recent_1y_ic": (qual_result or {}).get("recent_1y_ic"),
            "trend_score": (qual_result or {}).get("trend_score"),
            "recent_validity_score": (qual_result or {}).get("recent_validity_score"),
            "qualified": qual_status,
        }
        rows.append(base)
        df = pd.DataFrame(rows)
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if out_path.exists():
            existing = pd.read_csv(out_path)
            df = pd.concat([existing, df], ignore_index=True)
            df = df.drop_duplicates(subset=["factor"], keep="last")
        df.to_csv(out_path, index=False, encoding="utf-8-sig")
        return out_path

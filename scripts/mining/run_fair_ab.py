# -*- coding: utf-8 -*-
"""GP / 随机 / 模板生成器公平离线 A/B 入口。

默认跑确定性合成面板验证公平预算与报告契约；--lite-panel 读本地 LiteEval 缓存面板
做只读真实对照，--panel-file/--label-file 可在缓存键漂移时显式复用旧面板。
两种模式都不得据此宣称 GP 优越。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from qlworks.mining.experiment_ab import run_fair_ab  # noqa: E402
from qlworks.output_safety import is_safe_output_path  # noqa: E402


def _quiet_pandas_all_nan_warning() -> None:
    """屏蔽滚动窗口整段 NaN 的 RuntimeWarning，降低日志噪音。

    入参: 无。
    出参: 无。
    边界:
        仅过滤 pandas rolling 的 "All-NaN slice encountered"；该告警源于候选在截取
        窗口内整窗缺值（正常现象，由覆盖率门在指标层拦截），不影响数值结论。
    注意:
        不要放宽到全部 RuntimeWarning，避免掩盖真正的问题。
    """
    import warnings

    warnings.filterwarnings(
        "ignore",
        message="All-NaN slice encountered",
        category=RuntimeWarning,
        module=r"pandas\.core\.window\.rolling",
    )


def _json_default(value: Any):
    """支持 numpy 标量/数组的 JSON 序列化。"""
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return None if not np.isfinite(float(value)) else float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"JSON 不支持类型: {type(value).__name__}")


def _synthetic_panel():
    """构造确定性小面板，不读取任何生产数据。"""
    rng = np.random.default_rng(91)
    dates = pd.bdate_range("2020-01-02", periods=80)
    stocks = [f"S{i:02d}" for i in range(24)]
    alpha = np.linspace(-1.0, 1.0, len(stocks))
    close = np.exp(
        np.cumsum(
            0.004 * alpha[None, :] + rng.normal(0, 0.003, (len(dates), len(stocks))),
            axis=0,
        )
    ) * 10.0
    volume = np.exp(rng.normal(15.0, 0.2, close.shape))
    amount = close * volume
    label = 0.01 * np.tile(alpha, (len(dates), 1)) + rng.normal(
        0, 0.002, close.shape
    )
    panel = {
        "$close": pd.DataFrame(close, index=dates, columns=stocks),
        "$volume": pd.DataFrame(volume, index=dates, columns=stocks),
        "$amount": pd.DataFrame(amount, index=dates, columns=stocks),
    }
    label_s = pd.Series(
        label.T.reshape(-1),
        index=pd.MultiIndex.from_product(
            [stocks, dates], names=["instrument", "datetime"]
        ),
        name="LABEL_1D",
    ).sort_index()
    return panel, label_s


def _write_json(path: Path, payload: dict) -> None:
    """原子写 JSON，避免输出截断。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name, suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(
                payload,
                handle,
                ensure_ascii=False,
                indent=2,
                default=_json_default,
            )
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    except Exception:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _output_allowed(path: Path) -> bool:
    """拒绝写入生产数据目录，保持离线 A/B 与生产状态隔离。"""
    return is_safe_output_path(path, repo_root=ROOT)


def _cache_candidates(lite, kind: str) -> str:
    """列出同 (股票数, 种子) 的现存缓存文件，用于定位 sample_sig 漂移。

    入参:
        lite: 已构造的 LiteEval（只读其 cache_dir / n / seed）。
        kind: "panel" 或 "label"，决定文件名前缀。
    出参:
        多行文本摘要（文件名 + 体积）；无候选时返回一行明确说明。
    边界:
        目录不可读时按"无候选"处理，不抛出，仅用于拼装报错文案。
    """
    pattern = f"{kind}_{int(lite.n)}_*_s{int(lite.seed)}_*.parquet"
    try:
        files = sorted(lite.cache_dir.glob(pattern))
    except OSError:
        files = []
    if not files:
        return f"  （{lite.cache_dir} 下没有匹配 {pattern} 的缓存）"
    return "\n".join(f"  {p.name}  ({p.stat().st_size / 1e6:.1f}MB)" for p in files)


def _read_panel_wide(path: Path) -> dict[str, pd.DataFrame]:
    """读取 LiteEval 长表面板（index=(datetime, instrument)）并转为字段宽表。

    入参:
        path: 面板 parquet 路径。
    出参:
        字段名 -> 宽表（index=datetime, columns=instrument）。
    边界:
        非多层索引或缺 instrument 轴时抛出 ValueError，避免静默读成整表 NaN。
    注意:
        与 lite_eval._load_cache 的 slow path 使用同一装配口径。
    """
    long = pd.read_parquet(path)
    names = list(long.index.names or [])
    if not isinstance(long.index, pd.MultiIndex) or "instrument" not in names:
        raise ValueError(f"面板文件缺少 (datetime, instrument) 多层索引: {path}")
    return {str(col): long[col].unstack("instrument").sort_index() for col in long.columns}


def _resolve_cache_paths(lite, *, panel_file, label_file, horizon: int):
    """解析面板/标签路径：显式优先，其次按 sample_sig 反推配对标签。

    入参:
        lite: 已构造的 LiteEval（只读其 cache_dir/n/start/end/seed 与默认路径）。
        panel_file/label_file: CLI 显式路径（可为空）。
        horizon: 标签周期，决定默认标签前缀（label_ / label{N}d_）。
    出参:
        (panel_path, label_path)。
    边界:
        显式面板与默认缓存键签名不一致时，按面板文件名末尾的 sample_sig 反推同名标签；
        反推不到则保留默认标签路径，由调用方报错提示候选。
    注意:
        该函数只做路径推断，不校验文件存在性。
    """
    panel_path = Path(panel_file) if panel_file else lite._panel_path()  # noqa: SLF001
    if label_file:
        return panel_path, Path(label_file)
    label_path = lite._label_path(int(horizon))  # noqa: SLF001
    if panel_file and not label_path.exists():
        sig = panel_path.stem.rsplit("_", 1)[-1]
        prefix = "label_" if int(horizon) == 5 else f"label{int(horizon)}d_"
        paired = lite.cache_dir / (
            f"{prefix}{lite.n}_{lite.start}_{lite.end}_s{int(lite.seed)}_{sig}.parquet"
        )
        if paired.exists():
            label_path = paired
    return panel_path, label_path


def _load_lite_panel(
    *,
    n_instruments: int,
    start: str,
    end: str,
    panel_seed: int,
    horizon: int,
    max_stocks: int = 0,
    max_dates: int = 0,
    panel_file: str | Path | None = None,
    label_file: str | Path | None = None,
):
    """从本地 LiteEval 缓存加载受控研究面板（只读，不写生产账本）。

    入参:
        n_instruments/start/end/panel_seed: 与 LiteEval 缓存键一致的面板参数。
        horizon: 标签周期。
        max_stocks/max_dates: 可选截取规模，便于先做轻量快速 A/B；0 表示不截取。
        panel_file/label_file: 显式指定面板与标签 parquet；给定时跳过缓存键匹配。
    出参:
        (panel, label_series, meta_dict)。
    边界:
        不调用 qlib 初始化重建缓存；缓存缺失时 fail-closed，并在报错中列出同
        (股票数, 种子) 的现存缓存、当前字段集与 sample 签名，避免签名漂移被误读成种子写错。
    注意:
        显式路径属人工确认路径：跳过 sample_sig 校验，须自行确认字段集与数据快照一致。
        装配口径与 lite_eval._load_cache 的 slow path 相同（长表 unstack 成字段宽表）。
    """
    from qlworks.mining.lite_eval import LiteEval

    lite = LiteEval(
        n_instruments=int(n_instruments),
        start=str(start),
        end=str(end),
        seed=int(panel_seed),
    )
    panel_path, label_path = _resolve_cache_paths(
        lite, panel_file=panel_file, label_file=label_file, horizon=int(horizon)
    )
    if not panel_path.exists():
        raise FileNotFoundError(
            f"未找到本地 LiteEval 缓存面板: {panel_path}\n"
            f"当前缓存键需要 sample_sig={lite._sample_sig()}（字段集签名 {lite._fields_sig()}）。\n"  # noqa: SLF001
            f"同 (n={lite.n}, seed={lite.seed}) 现存面板：\n{_cache_candidates(lite, 'panel')}\n"
            "可选处理：①用 --end 换到已有缓存的时间区间；②用 --panel-file 显式指定现存面板；"
            "③按当前区间重建缓存（需 qlib 行情，耗时较长）。"
        )
    if not label_path.exists():
        raise FileNotFoundError(
            f"未找到本地 LiteEval 缓存标签: {label_path}\n"
            f"标签须与面板同区间、同 sample_sig；现存标签：\n{_cache_candidates(lite, 'label')}"
        )
    if panel_file or label_file:
        print(
            f"[fair-ab] 使用显式缓存 panel={panel_path.name} label={label_path.name}（已跳过缓存键匹配）",
            file=sys.stderr,
        )

    panel = _read_panel_wide(panel_path)
    missing = [f for f in ("$close", "$volume") if f not in panel]
    if missing:
        raise ValueError(f"面板缺少必需字段 {missing}: {panel_path}")
    lab = pd.read_parquet(label_path).iloc[:, 0]
    if lab.index.names != ["instrument", "datetime"]:
        lab = lab.swaplevel().sort_index()
    wide_label = lab.astype(float).unstack("instrument").sort_index()
    # 列序统一按代码排序：与 lite_eval 标签 memmap 快路径口径一致，
    # 否则 --max-stocks 截取会命中不同的股票子集，导致与旧口径不可比。
    wide_label = wide_label.reindex(columns=sorted(wide_label.columns))
    if wide_label.empty:
        raise ValueError(f"标签宽表为空: {label_path}")

    idx = wide_label.index
    cols = wide_label.columns
    if max_dates and max_dates > 0:
        idx = idx[-int(max_dates):]
    if max_stocks and max_stocks > 0:
        cols = cols[:int(max_stocks)]

    panel_out: dict[str, pd.DataFrame] = {}
    for field, frame in panel.items():
        if field.startswith("$sw_"):
            continue
        panel_out[field] = frame.reindex(index=idx, columns=cols)
    label_sub = wide_label.reindex(index=idx, columns=cols)
    label_s = label_sub.stack().swaplevel().sort_index().rename(f"LABEL_{int(horizon)}D")
    label_s.index.names = ["instrument", "datetime"]
    meta = {
        "data_source": "lite_eval_panel",
        "panel_file": panel_path.name,
        "label_file": label_path.name,
        "explicit_panel": bool(panel_file),
        "n_instruments": int(len(cols)),
        "n_dates": int(len(idx)),
        "start": str(idx[0])[:10] if len(idx) else "",
        "end": str(idx[-1])[:10] if len(idx) else "",
        "panel_seed": int(panel_seed),
        "horizon": int(horizon),
    }
    return panel_out, label_s, meta


def main(argv=None) -> int:
    """CLI 入口；必须显式指定 --demo 或 --lite-panel，避免静默误跑。"""
    from qlworks.pipeline_config import MINING_END_DATE, MINING_START_DATE

    _quiet_pandas_all_nan_warning()
    parser = argparse.ArgumentParser(description="GP/随机/模板公平离线 A/B")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--demo", action="store_true", help="运行确定性合成面板离线对照")
    mode.add_argument("--lite-panel", action="store_true", help="读取本地 LiteEval 缓存面板做只读 A/B")
    parser.add_argument("--n-instruments", type=int, default=800, help="--lite-panel 缓存股票数")
    parser.add_argument("--panel-seed", type=int, default=7, help="--lite-panel 缓存种子")
    parser.add_argument(
        "--panel-file",
        default="",
        help="--lite-panel 显式面板 parquet（跳过缓存键匹配，用于缓存签名漂移时复用旧面板）",
    )
    parser.add_argument(
        "--label-file",
        default="",
        help="--lite-panel 显式标签 parquet（缺省时按面板 sample_sig 反推配对标签）",
    )
    parser.add_argument("--start", default=MINING_START_DATE, help="--lite-panel 起始日")
    parser.add_argument("--end", default=MINING_END_DATE, help="--lite-panel 结束日")
    parser.add_argument("--horizon", type=int, default=5, help="--lite-panel 标签周期（5/20）")
    parser.add_argument("--max-stocks", type=int, default=120, help="--lite-panel 截取股票数（0=全量）")
    parser.add_argument("--max-dates", type=int, default=250, help="--lite-panel 截取最近交易日数（0=全量）")
    parser.add_argument("--seeds", default="7,11", help="逗号分隔随机种子")
    parser.add_argument("--candidates", type=int, default=6, help="每种子候选数")
    parser.add_argument("--deep-eval-budget", type=int, default=3, help="每种子深评预算")
    parser.add_argument("--max-generations", type=int, default=2)
    parser.add_argument("--population-size", type=int, default=8)
    parser.add_argument("--cost-bps", type=float, default=25.0)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument(
        "--admission-mode",
        choices=("absolute", "quantile"),
        default="absolute",
        help="准入裁决口径：absolute=逐条过绝对阈值；quantile=过可交易底线后按最短板比率取分位",
    )
    parser.add_argument(
        "--admission-quantile",
        type=float,
        default=0.10,
        help="--admission-mode quantile 的分位比例（0~1]，每批深评按此比例准入",
    )
    parser.add_argument("--output", required=True, help="JSON 报告输出路径")
    args = parser.parse_args(argv)
    if not args.demo and not args.lite_panel:
        print(
            "[fair-ab] 请显式指定 --demo（合成面板）或 --lite-panel（本地缓存面板）",
            file=sys.stderr,
        )
        return 2
    output = Path(args.output)
    if not _output_allowed(output):
        print(f"[fair-ab] 拒绝写入生产数据目录: {output}", file=sys.stderr)
        return 2
    try:
        seeds = tuple(int(x.strip()) for x in args.seeds.split(",") if x.strip())
        if args.lite_panel:
            panel, label, data_meta = _load_lite_panel(
                n_instruments=args.n_instruments,
                start=args.start,
                end=args.end,
                panel_seed=args.panel_seed,
                horizon=args.horizon,
                max_stocks=args.max_stocks,
                max_dates=args.max_dates,
                panel_file=(args.panel_file or None),
                label_file=(args.label_file or None),
            )
            notes = [
                "基于本地 LiteEval 只读缓存面板的离线对照，未写入生产账本或仓库",
                "跨多周期与全市场重复验证前，不得据此宣称 GP 全面优于随机/模板",
            ]
        else:
            panel, label = _synthetic_panel()
            data_meta = {"data_source": "synthetic_demo"}
            notes = [
                "真实数据重复 A/B 需在受控研究环境完成",
                "未经真实重复实验不得宣称 GP 更优",
            ]
        report = run_fair_ab(
            panel,
            label,
            n_candidates=args.candidates,
            deep_eval_budget=args.deep_eval_budget,
            seeds=seeds,
            cost_bps=args.cost_bps,
            top_k=args.top_k,
            max_generations=args.max_generations,
            population_size=args.population_size,
            admission_mode=args.admission_mode,
            admission_quantile=args.admission_quantile,
            data_scope=(
                "offline_real_panel_ab" if args.lite_panel else "offline_synthetic_ab"
            ),
        )
        report["data_meta"] = data_meta
        report["external_acceptance"] = notes
        _write_json(output, report)
    except Exception as exc:  # noqa: BLE001
        print(f"[fair-ab] 失败: {exc}", file=sys.stderr)
        return 2
    print(f"[fair-ab] 已生成: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

# -*- coding: utf-8 -*-
"""GP / 随机 / 模板生成器公平离线 A/B 入口。

当前只运行确定性合成面板，用于验证公平预算与报告契约；真实数据重复实验需在
受控生产环境另行执行，不能用本脚本结果宣称 GP 优越。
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


def main(argv=None) -> int:
    """CLI 入口；未显式 --demo 时 fail-closed。"""
    parser = argparse.ArgumentParser(description="GP/随机/模板公平离线 A/B")
    parser.add_argument("--demo", action="store_true", help="运行确定性合成面板离线对照")
    parser.add_argument("--seeds", default="7,11", help="逗号分隔随机种子")
    parser.add_argument("--candidates", type=int, default=6, help="每种子候选数")
    parser.add_argument("--deep-eval-budget", type=int, default=3, help="每种子深评预算")
    parser.add_argument("--max-generations", type=int, default=2)
    parser.add_argument("--population-size", type=int, default=8)
    parser.add_argument("--cost-bps", type=float, default=25.0)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--output", required=True, help="JSON 报告输出路径")
    args = parser.parse_args(argv)
    if not args.demo:
        print(
            "[fair-ab] 当前仅支持显式 --demo 离线合成对照，避免伪造真实实验结果",
            file=sys.stderr,
        )
        return 2
    output = Path(args.output)
    if not _output_allowed(output):
        print(f"[fair-ab] 拒绝写入生产数据目录: {output}", file=sys.stderr)
        return 2
    try:
        seeds = tuple(int(x.strip()) for x in args.seeds.split(",") if x.strip())
        panel, label = _synthetic_panel()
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
        )
        report["external_acceptance"] = [
            "真实数据重复 A/B 需在受控研究环境完成",
            "未经真实重复实验不得宣称 GP 更优",
        ]
        _write_json(output, report)
    except Exception as exc:  # noqa: BLE001
        print(f"[fair-ab] 失败: {exc}", file=sys.stderr)
        return 2
    print(f"[fair-ab] 已生成: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

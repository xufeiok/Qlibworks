"""面板轮换复核判据自测（不依赖 qlib 数据，毫秒级）。

背景：mine_factors.py 的 --verify-panels 会在辅助抽样面板上复算候选因子，
要求"方向一致 + 强度不崩塌 + 前后段同号"三条同时满足才放行。
真实批次里候选往往全过，淘汰路径不会被触发，所以这里用合成 IC 序列
把三条判据的淘汰路径逐一钉死，避免判据写错却长期静默放行。

运行：
    python scripts/mining/selftest_panel_verify.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "mining"))

import mine_factors as MF  # noqa: E402
from qlworks.mining import grammar as G  # noqa: E402


class _FakeEval:
    """只提供 _panel_consistency 用到的两个接口，避免加载真实面板。"""

    def __init__(self, daily: pd.DataFrame):
        self._daily = daily
        # 复核函数会先 G.evaluate(node, panel) 求宽表，这里给一个同形状的占位面板，
        # 使求值路径真实走通（_daily_ic_wide 被替换为直接返回合成序列）。
        self.panel = {"$close": pd.DataFrame(
            1.0, index=daily.index, columns=["000001.sz", "600000.sh"])}

    def _daily_ic_wide(self, wides):
        return self._daily


def _daily_frame(front_ic: float, back_ic: float,
                 front_days: int = 750, back_days: int = 250) -> pd.DataFrame:
    """构造真正跨过切分日(2016-12-31)的逐日 IC 序列。

    前段固定落在 2014-01-01 起的工作日、后段落在 2017-01-02 起，
    这样"前段/后段"划分才有意义——早期的等分写法会让全部日期落在
    切分日之前，后段恒为空，跨时段判据永远不触发（自测会假通过）。
    """
    idx_front = pd.bdate_range("2014-01-01", periods=front_days)
    idx_back = pd.bdate_range("2017-01-02", periods=back_days)
    idx = idx_front.append(idx_back)
    vals = np.concatenate([np.full(front_days, front_ic), np.full(back_days, back_ic)])
    return pd.DataFrame({"F": vals}, index=idx)


def _run(name: str, daily: pd.DataFrame, main_ic: float, keep: float,
         expect_ok: bool, expect_kw: str = "") -> bool:
    node = G.field_node("$close")
    ev = _FakeEval(daily)
    res = MF._panel_consistency(ev, [("F", node)], "2016-12-31", keep, {"F": main_ic})
    info = res["F"]
    ok = bool(info["ok"])
    hit = (expect_kw in info["why"]) if expect_kw else True
    passed = (ok == expect_ok) and hit
    flag = "✅" if passed else "❌"
    print(f"  {flag} {name:<22} ok={ok!s:<5} why={info['why'] or '-'}")
    return passed


def main() -> int:
    print("=" * 72)
    print("  面板轮换复核判据自测（方向 / 强度 / 跨时段三条）")
    print("=" * 72)

    cases = []
    # 1) 全条满足：aux 与 main 同号、强度够、前后段同号 → 放行
    cases.append(_run("正常对照", _daily_frame(0.03, 0.03), main_ic=0.03,
                      keep=0.5, expect_ok=True))
    # 2) 方向反转：aux 为正、main 为负 → 必须拒
    cases.append(_run("方向反转", _daily_frame(0.03, 0.03), main_ic=-0.03,
                      keep=0.5, expect_ok=False, expect_kw="方向反转"))
    # 3) 强度衰减：aux=0.010 仅为 main=0.030 的 33% < 50% → 必须拒
    cases.append(_run("强度衰减", _daily_frame(0.01, 0.01), main_ic=0.03,
                      keep=0.5, expect_ok=False, expect_kw="强度衰减"))
    # 4) 跨时段反向：前段 +0.05(750天)、后段 -0.02(250天)，
    #    全期均值 ≈ +0.0325 仍与 main=0.03 同号、强度也够，
    #    但前后段反号 → 必须由第三条判据单独拦下（不被方向/强度判据抢先）。
    cases.append(_run("跨时段反向", _daily_frame(0.05, -0.02), main_ic=0.03,
                      keep=0.5, expect_ok=False, expect_kw="跨时段反向"))
    # 5) 强度刚好过线：aux=0.016/0.030=53% > 50% → 放行（边界不能误杀）
    cases.append(_run("强度边界放行", _daily_frame(0.016, 0.016), main_ic=0.03,
                      keep=0.5, expect_ok=True))
    # 6) 有效日不足：样本 < 60 天 → 交调用方降级（ok=False）
    cases.append(_run("有效日不足", _daily_frame(0.03, 0.03, front_days=20, back_days=20),
                      main_ic=0.03, keep=0.5, expect_ok=False, expect_kw="有效日不足"))

    total, ok_n = len(cases), sum(cases)
    print("-" * 72)
    print(f"  结果: {ok_n}/{total} 通过")
    return 0 if ok_n == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
"""
费率单一真源测试

验证 A 股原始费率（印花税/佣金/滑点）只在 qlworks.pipeline_config 定义一次，
qlworks.config 与回测脚本、backtest 运行器均派生自它，且数值口径与原有实现逐位一致。
"""
import re
import unittest
from pathlib import Path

from qlworks import config as cfg
from qlworks.pipeline_config import (
    A_SHARE_COMMISSION,
    A_SHARE_SLIPPAGE,
    A_SHARE_STAMP_DUTY,
    COST_MODEL_VERSION,
    DEFAULT_COST_MODEL,
    TransactionCostModel,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


class TestCostModelSingleSource(unittest.TestCase):
    def test_config_rates_derive_from_single_source(self):
        """config 的三角色费率必须等于 pipeline_config 的真源常量。"""
        self.assertAlmostEqual(cfg.STAMP_DUTY, A_SHARE_STAMP_DUTY, places=12)
        self.assertAlmostEqual(cfg.COMMISSION, A_SHARE_COMMISSION, places=12)
        self.assertAlmostEqual(cfg.SLIPPAGE, A_SHARE_SLIPPAGE, places=12)

    def test_from_a_share_rates_matches_backtrader_round_trip(self):
        """多头单腿往返 31bp：2*佣金 + 印花税 + 2*滑点。"""
        model = TransactionCostModel.from_a_share_rates()
        expected_bp = (2 * cfg.COMMISSION + cfg.STAMP_DUTY + 2 * cfg.SLIPPAGE) * 1e4
        self.assertAlmostEqual(model.round_trip_per_leg_bps, expected_bp, places=9)
        self.assertAlmostEqual(model.round_trip_per_leg_bps, 31.0, places=9)

    def test_long_only_cost_rate_full_turnover(self):
        """满换手（全卖 + 全买）成本率 = 31bp = 0.0031。"""
        model = TransactionCostModel.from_a_share_rates()
        self.assertAlmostEqual(model.long_only_cost_rate(1.0, 1.0), 0.0031, places=12)
        self.assertAlmostEqual(model.long_only_cost_rate(0.0, 0.0), 0.0, places=12)
        self.assertAlmostEqual(model.long_only_cost_rate(1.0, 0.0), 0.0013, places=12)

    def test_research_default_cost_model_unchanged(self):
        """研究口径（多空 25bp）保持不变，实验身份版本号不变。"""
        self.assertAlmostEqual(DEFAULT_COST_MODEL.round_trip_per_leg_bps, 25.0, places=9)
        self.assertEqual(COST_MODEL_VERSION, "16b9d2bfad9c")

    def test_no_hardcoded_rates_in_backtest_scripts(self):
        """回测脚本不得再出现硬编码费率字面量（防止口径再次分裂）。"""
        targets = [
            REPO_ROOT / "scripts" / "backtest" / "tree.py",
            REPO_ROOT / "src" / "qlworks" / "backtest" / "bt_runner.py",
        ]
        patterns = [
            r"set_slippage_perc\s*=\s*0\.001",
            r"STAMP_DUTY\s*=\s*0\.0005",
            r"COMMISSION\s*=\s*0\.0003",
        ]
        for path in targets:
            text = path.read_text(encoding="utf-8")
            for pattern in patterns:
                self.assertIsNone(
                    re.search(pattern, text),
                    msg=f"{path.name} 仍存在硬编码费率：{pattern}",
                )


if __name__ == "__main__":
    unittest.main()

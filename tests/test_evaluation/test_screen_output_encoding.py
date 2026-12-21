"""screen_factors._Tee 的 Windows 控制台编码回归测试。"""

from __future__ import annotations

import io
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))


def test_tee_replaces_unencodable_terminal_chars_but_keeps_log_text():
    """GBK 终端遇到 ✓/✗ 不得中断，UTF-8 日志仍需保留原始字符。"""
    raw = io.BytesIO()
    terminal = io.TextIOWrapper(raw, encoding="gbk", errors="strict")
    log_stream = io.StringIO()
    from qlworks.evaluation.screen_output import _Tee

    tee = _Tee(terminal, log_stream)
    tee.write("准入 ✓\n")
    terminal.flush()

    assert "准入 ?" in raw.getvalue().decode("gbk")
    assert log_stream.getvalue() == "准入 ✓\n"

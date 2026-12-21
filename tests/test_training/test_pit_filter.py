"""训练预测 PIT 过滤测试。"""

from pathlib import Path

import pandas as pd
import pytest

from qlworks.training.pit import filter_predictions_by_pit


def _build_qlib_dirs(root: Path) -> Path:
    inst_dir = root / "instruments"
    inst_dir.mkdir(parents=True)
    (inst_dir / "main_board.txt").write_text(
        "\n".join([
            "000001.SZ\t2020-01-01\t9999-12-31",
            "000002.SZ\t2020-01-01\t2021-01-10",
            "000003.SZ\t2021-01-01\t9999-12-31",
        ]) + "\n",
        encoding="utf-8",
    )
    (inst_dir / "all.txt").write_text(
        "\n".join([
            "000001.SZ\t2010-01-01\t9999-12-31",
            "000002.SZ\t2010-01-01\t2021-01-10",
            "000003.SZ\t2010-01-01\t9999-12-31",
        ]) + "\n",
        encoding="utf-8",
    )
    return root


@pytest.mark.parametrize(
    "level_order",
    [("instrument", "datetime"), ("datetime", "instrument")],
)
def test_filter_predictions_by_pit_supports_any_level_order(tmp_path, level_order):
    """PIT 过滤应按层级名取值，兼容两种 MultiIndex 顺序并正确处理退市。"""
    qlib_root = _build_qlib_dirs(tmp_path)
    rows = [
        ("000001.SZ", "2020-01-02", 1.0),
        ("000002.SZ", "2021-01-08", 2.0),
        ("000002.SZ", "2021-01-11", 3.0),
        ("000003.SZ", "2020-01-02", 4.0),
        ("000003.SZ", "2021-01-04", 5.0),
        ("000999.SZ", "2021-01-04", 6.0),
    ]
    tuples = []
    for inst, date, _ in rows:
        values = {"instrument": inst, "datetime": pd.Timestamp(date)}
        tuples.append(tuple(values[name] for name in level_order))
    index = pd.MultiIndex.from_tuples(tuples, names=list(level_order))
    predictions = pd.DataFrame({"score": [r[2] for r in rows]}, index=index)

    filtered = filter_predictions_by_pit(predictions, "main_board", qlib_root)

    assert filtered.index.names == list(level_order)
    assert len(filtered) == 3
    assert filtered["score"].tolist() == [1.0, 2.0, 5.0]
    assert filtered.index.get_level_values("instrument").tolist() == [
        "000001.sz",
        "000002.sz",
        "000003.sz",
    ]

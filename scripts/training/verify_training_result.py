"""质量闸门效果验证"""
import csv, glob, json
from collections import defaultdict

# 选股结果按“类别/脚本/生成时间”收纳，这里取最近一次运行
_candidates = sorted(glob.glob("e:/Quant/Qlibworks/outputs/selection_results/train_from_selected/*/score_tree_selected.csv"))
if not _candidates:
    raise FileNotFoundError("未找到 score_tree_selected.csv，请先运行 train_from_selected.py")
score_path = _candidates[-1]
rows = list(csv.DictReader(open(score_path)))
date_rows = defaultdict(list)
for r in rows:
    date_rows[r["datetime"]].append(r)
dates = sorted(date_rows.keys())
anomaly_included = "2024-10-10" in date_rows
year_stats = {}
for d in dates:
    y = d[:4]
    year_stats.setdefault(y, {"dates": set(), "rows": 0})
    year_stats[y]["dates"].add(d)
    year_stats[y]["rows"] += len(date_rows[d])
result = {
    "total_rows": len(rows), "date_count": len(dates),
    "date_range": {"first": dates[0], "last": dates[-1]},
    "anomaly_date_20241010_included": anomaly_included,
    "year_stats": {y: {"dates": sorted(s["dates"]), "count": len(s["dates"]), "rows": s["rows"]} for y, s in sorted(year_stats.items())},
}
open("e:/Quant/Qlibworks/runtime/diagnostics/training_verify.json","w").write(json.dumps(result, ensure_ascii=False, indent=2))
print("OK:", json.dumps(result, ensure_ascii=False))

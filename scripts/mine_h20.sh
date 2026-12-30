# -*- coding: utf-8 -*-
# h20 全家族定向挖掘驱动：3 批 template × 12000，统一标签周期 20 日。
# 背景：h20 同口径回测 +29.82%（h5 -4.13%），此前 template 批仅 quality/value
# 家族默认走 h20，momentum/sentiment 表达式全部按 h5 评估后淘汰——本脚本
# 用 --label-horizon 20 把全家族重标 h20 重新快筛。
# 每批后循环 promote_pending --limit 6 --run --admit 直到 to_warehouse=0（上限 20 轮），
# 再跑增量审计；用法：bash scripts/mine_h20.sh（日志 runtime/logs/mine_h20_<ts>.log）
set -u
cd /e/Quant/Qlibworks
export PYTHONPATH=src
export PYTHONUTF8=1
PY=E:/Conda_env/Qlib_env/python.exe

count_pending() {
  "$PY" - <<'SQL'
import sqlite3
db = sqlite3.connect("file:factor_data/mining/trials.db?mode=ro", uri=True)
print(db.execute("SELECT COUNT(*) FROM trials WHERE verdict='to_warehouse'").fetchone()[0])
SQL
}

drain() {
  local tag="$1"
  mkdir -p "factor_data/mining/_runs/$(date +%Y%m%d)"
  for i in $(seq 1 20); do
    n=$(count_pending)
    echo "[$tag] 深评轮 $i：to_warehouse=$n"
    [ "$n" -eq 0 ] && return 0
    "$PY" scripts/mining/promote_pending.py --limit 6 --run --admit \
      > "factor_data/mining/_runs/$(date +%Y%m%d)/promote_h20_${tag}_r${i}.log" 2>&1
  done
  echo "[$tag] 达到 20 轮上限，剩余 to_warehouse=$(count_pending)"
}

for b in 1 2 3; do
  echo "===== h20 批 $b 开始 $(date +%H:%M:%S) ====="
  "$PY" scripts/mining/mine_factors.py --engine template --budget 12000 --label-horizon 20
  drain "B$b"
  "$PY" scripts/mining/audit_admitted_factors.py --incremental --quarantine-failed
  echo "[$b] 结束 $(date +%H:%M:%S)"
done

echo "===== 汇总 ====="
"$PY" - <<'PYEOF'
import sqlite3
db = sqlite3.connect("file:factor_data/mining/trials.db?mode=ro", uri=True)
rows = db.execute("SELECT verdict, COUNT(*) FROM trials GROUP BY verdict").fetchall()
print(dict(rows))
print("alpha 池:", db.execute(
    "SELECT COUNT(*) FROM factor_assets WHERE status='admitted'").fetchone()[0])
print("h20 试次:", db.execute(
    "SELECT COUNT(*) FROM trials WHERE horizon=20").fetchone()[0])
PYEOF

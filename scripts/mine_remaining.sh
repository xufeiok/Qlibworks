# -*- coding: utf-8 -*-
# 挖掘剩余空间执行驱动：阶段A 复活池 + 阶段B template 定向挖。
# 阶段 A：mine_factors 附带 --revive-deferred 900（不占 budget），附 2000 条 random 快筛；
# 阶段 B：5 批 --engine template --budget 12000 顺序推进模板宇宙头部。
# 每批挖掘后循环 promote_pending --limit 6 --run --admit 直到 to_warehouse=0（上限 20 轮），末尾跑增量审计。
# 用法：bash scripts/mine_remaining.sh  （后台长时间任务，日志 runtime/logs/mine_remaining_YYYYMMDD.log）
set -u
cd /e/Quant/Qlibworks
export PYTHONPATH=src PYTHONUTF8=1
PY=E:/Conda_env/Qlib_env/python.exe
LOG=runtime/logs/mine_remaining_$(date +%Y%m%d_%H%M%S).log
mkdir -p runtime/logs

count_pending() {
    $PY - "$@" <<'EOF'
import sqlite3
db = sqlite3.connect('file:factor_data/mining/trials.db?mode=ro', uri=True)
print(db.execute("select count(*) from trials where verdict='to_warehouse'").fetchone()[0])
EOF
}

drain() {
    # 循环深评，每轮放行 6 条，直到清零或达上限
    local tag=$1
    for i in $(seq 1 20); do
        n=$(count_pending)
        echo "[$tag] 深评轮 $i：to_warehouse=$n"
        [ "$n" -eq 0 ] && break
        $PY scripts/mining/promote_pending.py --limit 6 --run --admit >> "$LOG" 2>&1 \
            || { echo "[$tag] promote 失败 rc=$?，中止"; return 1; }
    done
    $PY scripts/mining/audit_admitted_factors.py --incremental --quarantine-failed >> "$LOG" 2>&1 \
        || echo "[$tag] audit 失败（不中止）"
}

echo "===== 阶段A：复活池 900 条 =====" | tee -a "$LOG"
$PY scripts/mining/mine_factors.py --budget 2000 --revive-deferred 900 \
    >> "$LOG" 2>&1 || echo "[A] mine rc=$?（继续深评已有积压）"
drain A || exit 1

echo "===== 阶段B：template 定向挖 5 批 × 12000 =====" | tee -a "$LOG"
for b in 1 2 3 4 5; do
    echo "[B$b] 开始 $(date +%H:%M:%S)" | tee -a "$LOG"
    $PY scripts/mining/mine_factors.py --engine template --budget 12000 \
        >> "$LOG" 2>&1 || echo "[B$b] mine rc=$?"
    drain "B$b" || exit 1
    echo "[B$b] 结束 $(date +%H:%M:%S)" | tee -a "$LOG"
done

echo "===== 汇总 =====" | tee -a "$LOG"
$PY - <<'EOF' | tee -a "$LOG"
import sqlite3
from collections import Counter
db = sqlite3.connect('file:factor_data/mining/trials.db?mode=ro', uri=True)
print(dict(Counter(r[0] for r in db.execute('select verdict from trials'))))
print('alpha 池:', db.execute("select count(*) from factor_assets where status='admitted' and family!='risk'").fetchone()[0])
EOF
echo "全部完成 $(date)" | tee -a "$LOG"

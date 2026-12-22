"""P0-2/P0-1 单元验证：多重检验门换算、风控隔离留档、入池存档。

只调用 factor_screen.py 里新增的三个函数，不跑评测主流程。
[P1-6 2026-12-17] 全部落盘副作用改到临时目录，绝不改写正式
mining_admitted.yaml / mining_risk_candidates.json（此前会刷新 M_D9D1045C 的 admitted_at）。
"""
import importlib.util
import json
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "training"))

spec = importlib.util.spec_from_file_location("fs", ROOT / "scripts" / "training" / "factor_screen.py")
fs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fs)

from qlworks.mining import bridge  # noqa: E402

_TMP = Path(tempfile.mkdtemp(prefix="selftest_p0_"))
fs.PROJECT_ROOT = _TMP                    # _stash_risk_candidate 走此常量
bridge._project_root = lambda: _TMP       # _archive_admitted→upsert_admitted 无 path 时走此函数
_PROD_FILES = [ROOT / "factor_data" / "factor_library" / "mining_admitted.yaml",
               ROOT / "factor_data" / "registry" / "mining_risk_candidates.json"]
_prod_mt = [p.stat().st_mtime_ns if p.exists() else None for p in _PROD_FILES]

T_CRIT = 3.27
print(f"Bonferroni 临界 = {T_CRIT}\n")

cases = [
    ("M_1F34B8C3", 2.9592, 1455, True, "深评实测：应过（t≈7.11）"),
    ("M_D9D1045C", -5.7018, 1455, True, "深评实测：应过（t≈-13.70）"),
    ("M_FAKE0001", 0.40, 1455, False, "年化 ICIR 0.40 → t≈0.96，应拦"),
    ("M_FAKE0002", 1.10, 1455, False, "年化 ICIR 1.10 → t≈2.64，未过 3.27 应拦"),
    ("M_FAKE0003", 1.50, 1455, True, "年化 ICIR 1.50 → t≈3.61，应过"),
    ("quality_roe_x", None, 0, True, "非 M_ 存量因子不受该门约束"),
]

allok = True
for name, icir, n, expect, note in cases:
    rec = {"name": name, "icir_nw": icir,
           "result": {"ic_stats": {"ic_series": [0.0] * n}} if n else None}
    ok, t, nn = fs._mining_t_gate(rec, T_CRIT)
    flag = "OK " if ok == expect else "FAIL"
    if ok != expect:
        allok = False
    print(f"[{flag}] {name:12s} icir_nw={icir} → t={t:+.2f} n={nn} 期望={'过' if expect else '拦'}  | {note}")

# 账本未接入时仍保留 |t|≥2 兜底：icir_nw=0.70 → t≈1.68 < 2.0，应被拦
rec = {"name": "M_FAKE0004", "icir_nw": 0.70, "result": {"ic_stats": {"ic_series": [0.0] * 1455}}}
ok, t, _ = fs._mining_t_gate(rec, 0.0)
print(f"[{'OK ' if (not ok) else 'FAIL'}] 兜底 floor：icir_nw=0.70 (t≈{t:.2f}) 在 t_crit=0 时应被 |t|≥2 拦住")
allok &= (not ok)

# 边界：icir_nw=0.85 → t≈2.04 略高于 2.0，应放行（验证 floor 不是一味从严）
rec = {"name": "M_FAKE0005", "icir_nw": 0.85, "result": {"ic_stats": {"ic_series": [0.0] * 1455}}}
ok, t, _ = fs._mining_t_gate(rec, 0.0)
print(f"[{'OK ' if ok else 'FAIL'}] 兜底边界：icir_nw=0.85 (t≈{t:.2f}) 应放行")
allok &= ok

print("\n=== 风控隔离留档 ===")
rec = {"name": "M_D9D1045C", "ic_mean": -0.038036, "icir_nw": -5.7018,
       "factor_info": {"expression": {"qlib": "Corr((Slope($amount, 5) + ($high * $volume)), $total_mv, 10)"}}}
fs._stash_risk_candidate(rec, -13.70, T_CRIT)
p = _TMP / "factor_data" / "registry" / "mining_risk_candidates.json"
data = json.loads(p.read_text(encoding="utf-8"))
hit = [f for f in data["factors"] if f["name"] == "M_D9D1045C"]
print(f"[{'OK ' if hit else 'FAIL'}] 临时目录留档条目数={len(data['factors'])}，"
      f"M_D9D1045C {'已留档' if hit else '缺失'}，t={hit[0]['t_stat'] if hit else None}")
allok &= bool(hit)

print("\n=== 入池存档（幂等性） ===")
rec = {"name": "M_D9D1045C", "ic_mean": -0.038036, "icir_nw": -5.7018, "tier": "satellite",
       "factor_info": {"category": "risk",
                       "expression": {"qlib": "Corr((Slope($amount, 5) + ($high * $volume)), $total_mv, 10)"}}}
fs._archive_admitted(rec, "M_D9D1045C")
fs._archive_admitted(rec, "M_D9D1045C")   # 重复调用不应产生副本
adm = bridge.load_admitted()
names = [f["name"] for f in adm["factors"]]
dup = len(names) != len(set(names))
print(f"[{'OK ' if not dup else 'FAIL'}] 临时目录 admitted 共 {len(names)} 条，重复={dup}：{names}")
allok &= not dup

# 生产文件必须零改动
_mt_now = [p.stat().st_mtime_ns if p.exists() else None for p in _PROD_FILES]
_leak = _mt_now != _prod_mt
print(f"[{'OK ' if not _leak else 'FAIL'}] 正式 mining_admitted.yaml / mining_risk_candidates.json 未被改写")
allok &= not _leak

shutil.rmtree(_TMP, ignore_errors=True)
print("\n" + ("全部通过" if allok else "存在 FAIL，需修正"))
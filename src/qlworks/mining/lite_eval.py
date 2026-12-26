"""lite_eval.py — 抽样快筛（Lite Evaluation）。

[定位]
    全量面板约 3489 只 × 3000+ 交易日，1 万条候选全量跑不现实。
    本模块用"分层抽样面板 + 常驻内存 + 周频 IC"把候选从万级压到百级，
    只让通过者进入 warehouse 全量计算与 A/B/C 三段评估。

[能力]
    prepare()               构建或加载抽样面板与标签（带 parquet 缓存）
    evaluate_node(node)     单表达式求值，返回 (instrument, datetime) Series
    evaluate_batch(nodes)   批量求值并计算周频指标，返回 (metrics, weekly_ic)

[口径说明 — 必须与 A 段一致的部分]
    1) 标签：pipeline_config.LABEL_EXPR → 可交易性过滤 → DK_L（行业+市值中性化
       + 截面分位化），直接复用 label_pipeline，不自行重算。
    2) IC：逐日截面 Spearman → 日历 W-FRI 分组有效日均值 → 周频 IC。
       与 scripts/training/factor_screen.py、deep_eval 共用 weekly_ic 工具。
    3) ICIR：周频 IC 均值 / Newey-West 修正后的样本标准差
       （5 日重叠标签会让原生 std 虚高 √5，必须用 NW）。

[口径说明 — 因子侧正交（2026-12-16 起）]
    早期快筛完全不做因子侧中性化，代价是快筛 IC 系统性含行业/市值暴露。
    实测 34 条已入库因子：quality 族做"行业内去均值 + 剔除 log(市值)"后
    IC 保留率中位数仅 0.448（9 条里 7 条低于 0.5），而 momentum_price 族
    反而升到 0.973——污染是家族特异的，不能一刀切。
    因此 _exposure_metrics_wide 现在同时输出两套口径：
        resid_*  只剔除 log(收盘价)，专抓"低价股伪装"（P0-4 起就有）
        indmv_*  先按 $sw_l1 行业内去均值、再剔除 log(流通市值)
    后者供 quality/value 家族的 IC 判定使用，前者作结构门。
    注意 $sw_l1 是类别编码，只进"中性化"不进"算术"——generator 仍拿不到它。

[口径说明 — 刻意简化的部分]
    不做因子侧 Ridge 全量中性化。抽样面板 800 只 × 3000 日约 3159 个截面，
    5000 条候选就是 1580 万次拟合，工程上不可行。行业内去均值 + 市值偏相关
    是它的向量化近似（纯矩阵运算，无拟合），只用于 quality/value 的判定口径，
    其余家族仍用裸 IC 排序——量价族正交后 IC 反而变强，用裸 IC 不产生污染。
    另外，Spearman IC 对任何单调变换不变，去极值/标准化对 IC 无影响，
    故快筛直接跳过预处理，省下的时间用于扩大候选规模。
"""

from __future__ import annotations

import os
import json
import re
import sys
import hashlib
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from qlworks.evaluation.weekly_ic import (
    WEEKLY_IC_VERSION,
    aggregate_weekly_ic,
    weekly_index,
)
from qlworks.mining import grammar as G
from qlworks.pipeline_config import (
    DEFAULT_COST_MODEL,
    ELIGIBILITY_VERSION,
    FILTER_LIMIT_UPDOWN,
    FILTER_NEW_STOCKS,
    FILTER_ST,
    INSTRUMENTS,
    MINING_END_DATE,
    MINING_START_DATE,
    RESEARCH_PROTOCOL_VERSION,
    TransactionCostModel,
)

# 抽样与窗口默认值（冻结口径：定了之后不许改，否则历史 IC 不可比）
DEFAULT_N = 500
DEFAULT_START = MINING_START_DATE
DEFAULT_END = MINING_END_DATE
DEFAULT_SEED = 7
SAMPLE_ALGO_VERSION = "pit_multi_snapshot_v3"

# 面板缓存签名作用域：
#   strict  —— 数据源任一相关文件（日历/股票池/特征 bin）mtime 变化即失效，
#              口径最保守，默认沿用（历史 panel_version 与实验身份依赖它）。
#   window  —— 只认"窗口内内容"：股票池字节、[start,end] 内的交易日列表、
#              标签管线源码摘要与资格过滤开关；忽略特征 bin 的 mtime。
#              qlib 数据是追加式物化，新日期写进窗口之外不会改动窗口内的历史行，
#              因此追加刷新不应让已结束的历史窗口缓存整批失效（实测：一次数据刷新
#              会让 7 份面板全部重建，800 股 × 2431 日约 3 分钟/份）。
#              仅用于"复核类"面板（结果是方向一致性判据，不写入实验身份）。
CACHE_SCOPES = ("strict", "window")


def _digest_files(paths: Sequence[Path]) -> str:
    """对若干源码文件取内容摘要，供 window 作用域签名使用。

    入参:
        paths: 需要纳入签名的文件路径列表。
    出参:
        8 位十六进制摘要；文件不可读时用路径字面量参与哈希（不静默忽略）。
    边界:
        只读文件内容，不写盘；不缓存结果，调用方负责按实例缓存。
    异常:
        无（读取失败被捕获并降级为路径字面量）。
    """
    h = hashlib.sha1()
    for path in paths:
        try:
            h.update(Path(path).read_bytes())
        except OSError:
            h.update(str(path).encode("utf-8"))
        h.update(b"|")
    return h.hexdigest()[:8]


# 辅助轴字段：必须进面板供中性化使用，但绝不能进 G.numeric_fields()
# （那是生成器的算术原子池，行业编码参与加减乘除会产出无意义表达式）。
AXIS_FIELDS = ("$sw_l1",)

# 缓存文件名里的窗口片段：<start>_<end>（形如 2010-01-01_2019-12-31）
_CACHE_WINDOW_RE = re.compile(r"_(2\d{3}-\d{2}-\d{2})_(2\d{3}-\d{2}-\d{2})_")


def _cache_window_specs(cache: Path) -> set[tuple[str, str]]:
    """从缓存文件名解析出实际存在过的 (start, end) 窗口。

    入参:
        cache: 缓存目录。
    出参:
        去重后的窗口集合；目录不可读时返回空集合。
    边界:
        只解析文件名，不读文件内容；窗口之外的数字（股票数/种子）由正则锚点排除。
    异常:
        无（目录读取失败返回空集合，调用方退化为默认窗口判定）。
    """
    spec: set[tuple[str, str]] = set()
    try:
        entries = list(cache.iterdir())
    except OSError:
        return spec
    for path in entries:
        if not path.is_file():
            continue
        for start, end in _CACHE_WINDOW_RE.findall(path.name):
            spec.add((start, end))
    return spec


def cleanup_stale_cache(
    cache_dir: Optional[str | Path] = None,
    *,
    dry_run: bool = True,
    min_age_seconds: float = 0.0,
) -> Dict:
    """清理不匹配当前字段/股票池签名及旧命名格式的挖掘缓存。

    入参:
        cache_dir: 缓存目录；None 使用 factor_data/mining/cache。
        dry_run: True 只统计不删除。
        min_age_seconds: 仅清理修改时间超过该秒数的文件。
    出参:
        含 stale/deleted/freed_bytes/freed_mb/files/errors 的统计字典。
    边界:
        只处理 panel_/label/ref_/elig_ 前缀的已知缓存文件及超过 1 小时的孤儿 .tmp；
        其他文件保持不动。判据分两类：
          - panel_/ref_/elig_ 只要求文件名含**当前字段签名**（字段变更才是"缺列→全 NaN"
            的真实隐患）；股票池/数据/窗口签名不匹配时保留——文件名已带日期与股票数，
            不会串用，删掉只省磁盘却白扔可复用的复核面板。
          - label* 无字段签名，仍按已知 sample_sig 判定（标签口径变化必须失效）。
    异常:
        单个文件删除失败记录到 errors，不阻断其余清理。
    """
    cache = Path(cache_dir) if cache_dir is not None else (
        _project_root() / "factor_data" / "mining" / "cache"
    )
    if not cache.exists():
        return {
            "cache_dir": str(cache), "dry_run": bool(dry_run),
            "stale": 0, "deleted": 0, "freed_bytes": 0, "freed_mb": 0.0,
            "files": [], "errors": [],
        }
    probe = LiteEval(
        n_instruments=1, start=DEFAULT_START, end=DEFAULT_END, cache_dir=str(cache)
    )
    fields_sig = probe._fields_sig()
    # 签名集合必须是"当前实例 + 缓存目录里实际出现过的每个窗口"，两个作用域都算：
    # 只按默认窗口判定，会把用 --start/--end 或其它股票数跑出的有效面板一律误删，
    # 下次复用立刻退回分钟级重建。窗口从文件名解析（文件名自带 start/end），
    # 因此"数据快照/股票池已变"的旧面板仍会因签名不可复现而被清掉。
    sample_sigs = {probe._sample_sig()}
    try:
        sample_sigs.add(LiteEval(
            n_instruments=1, start=DEFAULT_START, end=DEFAULT_END,
            cache_dir=str(cache), cache_scope="window",
        )._sample_sig())
    except Exception:
        pass
    for start, end in sorted(_cache_window_specs(cache) - {(DEFAULT_START, DEFAULT_END)}):
        for scope in CACHE_SCOPES:
            try:
                sample_sigs.add(LiteEval(
                    n_instruments=1, start=start, end=end,
                    cache_dir=str(cache), cache_scope=scope,
                )._sample_sig())
            except Exception:
                continue
    now = time.time()
    stale = []
    errors = []
    for path in sorted(cache.iterdir()):
        if not path.is_file():
            continue
        name = path.name
        age = now - path.stat().st_mtime
        if age < float(min_age_seconds or 0.0):
            continue
        # 面板按 字段签名 × 作用域签名 判定保留：签名集合覆盖"缓存目录里实际出现的窗口"
        # （见上方 windows 枚举），因此跨窗口/跨股票数的有效面板不会被误删。
        is_panel = (
            name.startswith("panel_")
            and any(
                name.endswith(f"_{fields_sig}_{sig}.parquet")
                or name.endswith(f"_{fields_sig}_{sig}.wide.npz")
                or name.endswith(f"_{fields_sig}_{sig}.wide.npy")
                or name.endswith(f"_{fields_sig}_{sig}.wide.meta.json")
                for sig in sample_sigs
            )
        )
        is_label = name.startswith("label") and any(
            name.endswith(f"_{sig}.parquet")
            or name.endswith(f"_{sig}.wide.npy")
            or name.endswith(f"_{sig}.wide.meta.json")
            for sig in sample_sigs
        )
        is_ref = (
            name.startswith("ref_v2_")
            and any(name.endswith(f"_{sig}_{fields_sig}.parquet") for sig in sample_sigs)
        )
        # 资格掩码快路径：与面板同签名，形状不符时加载端会自行回退重算
        is_elig = (
            name.startswith("elig_")
            and any(
                name.endswith(f"_{fields_sig}_{sig}.npz") for sig in sample_sigs
            )
        )
        is_known_cache = name.startswith(("panel_", "label", "ref_", "elig_"))
        is_orphan_tmp = name.endswith(".tmp") and age >= max(float(min_age_seconds or 0.0), 3600.0)
        if (is_known_cache and not (is_panel or is_label or is_ref or is_elig)) or is_orphan_tmp:
            stale.append(path)

    freed = 0
    deleted = 0
    for path in stale:
        try:
            size = path.stat().st_size
            if not dry_run:
                path.unlink()
                deleted += 1
            freed += size
        except FileNotFoundError:
            continue
        except Exception as exc:
            errors.append(f"{path.name}: {exc}")
    return {
        "cache_dir": str(cache),
        "dry_run": bool(dry_run),
        "stale": len(stale),
        "deleted": deleted,
        "freed_bytes": freed,
        "freed_mb": round(freed / 1024 ** 2, 1),
        "files": [p.name for p in stale],
        "errors": errors,
    }


def select_pit_sample(
    periods: Sequence[Tuple[str, str, str]],
    snapshots: Sequence[pd.Series],
    n: int,
    seed: int = 7,
) -> List[str]:
    """从多时点市值快照抽取 PIT 代表性样本。

    入参:
        periods: [(股票代码, 上市日期, 退市日期), ...]，日期为 ISO 字符串。
        snapshots: 各快照日有效股票的流通市值 Series（index=股票代码）。
        n: 目标股票数。
        seed: 抽样随机种子。
    出参:
        去重后的股票代码列表；样本不足时返回全部可用代码。
    说明:
        先在每个快照内按市值三档分配名额，再从全 PIT 重叠池补齐。这样
        不同上市/退市阶段的股票都有机会进入抽样，不会只留下某一年存活股票。
    """
    if n <= 0:
        return []
    universe = sorted({str(code).lower() for code, _s, _e in periods})
    if len(universe) <= n:
        return universe

    rng = np.random.default_rng(int(seed))
    picked: List[str] = []
    seen: set[str] = set()
    snaps = [s for s in snapshots if s is not None and not s.empty]
    if snaps:
        base = n // len(snaps)
        rem = n % len(snaps)
        for idx, series in enumerate(snaps):
            target = base + (1 if idx < rem else 0)
            if target <= 0:
                continue
            valid = series.dropna().sort_values()
            codes = [str(c).lower() for c in valid.index]
            if len(codes) <= target:
                chosen = codes
            else:
                values = valid.to_numpy(dtype=float)
                q1, q2 = np.quantile(values, [1 / 3, 2 / 3])
                tiers = [
                    [c for c, v in zip(codes, values) if v <= q1],
                    [c for c, v in zip(codes, values) if q1 < v <= q2],
                    [c for c, v in zip(codes, values) if v > q2],
                ]
                per_tier = [target // 3] * 3
                for j in range(target % 3):
                    per_tier[j] += 1
                chosen: List[str] = []
                for tier, k in zip(tiers, per_tier):
                    if k <= 0 or not tier:
                        continue
                    chosen.extend(
                        rng.choice(sorted(tier), size=min(k, len(tier)), replace=False).tolist()
                    )
                if len(chosen) < target:
                    rest = [c for c in codes if c not in set(chosen)]
                    if rest:
                        chosen.extend(
                            rng.choice(
                                rest,
                                size=min(target - len(chosen), len(rest)),
                                replace=False,
                            ).tolist()
                        )
            for code in chosen:
                if code not in seen:
                    seen.add(code)
                    picked.append(code)
                if len(picked) >= n:
                    break
            if len(picked) >= n:
                break

    if len(picked) < n:
        rest = [code for code in universe if code not in seen]
        if rest:
            picked.extend(
                rng.choice(rest, size=min(n - len(picked), len(rest)), replace=False).tolist()
            )
    return sorted(picked[:n])


def _project_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _atomic_parquet(df: pd.DataFrame, path: Path) -> None:
    """原子写 parquet 缓存，避免半截文件被后续批次命中。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.stem, suffix=".parquet", dir=str(path.parent))
    os.close(fd)
    try:
        df.to_parquet(tmp)
        os.replace(tmp, path)
    except Exception:
        try:
            os.unlink(tmp)
        except Exception:
            pass
        raise


def _atomic_savez(path: Path, **kwargs) -> None:
    """原子写 npz 快路径缓存。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.stem, suffix=".npz", dir=str(path.parent))
    os.close(fd)
    try:
        np.savez(tmp, **kwargs)
        os.replace(tmp, path)
    except Exception:
        try:
            os.unlink(tmp)
        except Exception:
            pass
        raise


def _atomic_write_json(path: Path, payload: dict) -> None:
    """原子写入小型元数据 JSON，供内存映射面板缓存使用。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(
        prefix=path.name, suffix=".tmp", dir=str(path.parent)
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, ensure_ascii=False)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except Exception:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _init_qlib() -> None:
    """初始化 qlib（幂等）。Windows 下强制线程后端 + 0 worker，避免进程池卡死。"""
    import qlib
    from qlib.config import REG_CN, C as _QC
    from qlworks.config import QLIB_DATA_DIR

    qlib.init(provider_uri=str(QLIB_DATA_DIR), region=REG_CN,
              joblib_backend="threading", maxtasksperchild=1)
    _QC.dataloader_workers = 0
    _QC.joblib_backend = "threading"
    _QC.maxtasksperchild = 1


# ── 对照池周频 IC 子进程工作区（Windows spawn 要求模块级可 pickle）──

_REF_JOB: Dict[str, object] = {}


def _ref_worker_init(wh_dir: str, inst_list, t0: str, t1: str,
                     idx, cols, y_vals, wk_index) -> None:
    """子进程初始化：一次性接收只读的标签宽表与面板配置（避免每条因子重复传参）。"""
    _REF_JOB.clear()
    _REF_JOB.update(
        wh=Path(wh_dir), inst_set=set(inst_list),
        t0=pd.Timestamp(t0), t1=pd.Timestamp(t1),
        idx=idx, cols=cols,
        y=pd.DataFrame(y_vals, index=idx, columns=cols),
        wk_index=wk_index,
    )


def _ref_worker_one(name: str):
    """单对照因子的周频 IC 序列（口径与旧 metrics_from_frame 的 weekly 列逐位一致）。

    返回 (name, np.ndarray | None)；None 表示文件缺失/无有效样本/异常。
    """
    st = _REF_JOB
    p = st["wh"] / name / "data.parquet"
    if not p.exists():
        return name, None
    try:
        s = pd.read_parquet(p, columns=["value"])["value"]
        s.index = s.index.set_levels(
            [lv.str.lower() if lv.name == "instrument" else lv for lv in s.index.levels])
        mask = (s.index.get_level_values("instrument").isin(st["inst_set"])
                & (s.index.get_level_values("datetime") >= st["t0"])
                & (s.index.get_level_values("datetime") <= st["t1"]))
        s = s[mask]
        if s.empty:
            return name, None
        y_df = st["y"]
        idx, cols = st["idx"], st["cols"]
        w = s.unstack("instrument").reindex(index=idx, columns=cols)
        mask2 = w.notna() & y_df.notna()
        xr = w.where(mask2).rank(axis=1).to_numpy(dtype="float64")
        yr = y_df.where(mask2).rank(axis=1).to_numpy(dtype="float64")
        ic = LiteEval._rowwise_corr(xr, yr)  # 逐日 Spearman IC
        wk = aggregate_weekly_ic(
            pd.Series(ic, index=idx), min_valid_days=1, drop_empty=False
        ).mean.reindex(st["wk_index"])
        return name, wk.to_numpy(dtype="float64")
    except Exception:
        return name, None


def exposure_ok_series(expo: pd.DataFrame,
                       indmv_names: Optional[Sequence[str]]) -> pd.Series:
    """按因子粒度计算暴露门是否通过。

    入参:
        expo: _exposure_metrics_wide 的输出，index=因子键，含
              price_r2/resid_keep/indmv_ic 列。
        indmv_names: 本批次需要 indmv_ic 的因子键；None=全部。
    出参:
        与 expo.index 对齐的 bool Series；价格门列缺失时为 False（fail-closed）。
    说明:
        未在 indmv_names 里的因子 indmv_ic 本来就是 NaN，不能连带判失败。
    """
    if not {"price_r2", "resid_keep"}.issubset(expo.columns):
        return pd.Series(False, index=expo.index, dtype=bool)
    ok = expo[["price_r2", "resid_keep"]].notna().all(axis=1)
    if indmv_names is None:
        ok &= expo["indmv_ic"].notna() if "indmv_ic" in expo.columns else False
    else:
        selected = expo.index.isin(list(indmv_names))
        if selected.any():
            col_ok = (
                expo["indmv_ic"].notna() if "indmv_ic" in expo.columns
                else pd.Series(False, index=expo.index)
            )
            ok &= (~selected) | col_ok
    return ok


class LiteEval:
    """抽样快筛器。

    入参:
        n_instruments: 抽样股票数（默认 500，按流通市值三档分层）
        start / end:   面板区间（默认 2010-01-01 ~ 2022-12-31，严格早于准入截止日）
        cache_dir:     parquet 缓存目录（默认 factor_data/mining/cache）
        seed:          抽样与缓存命名用的随机种子
    """

    def __init__(self, n_instruments: int = DEFAULT_N, start: str = DEFAULT_START,
                 end: str = DEFAULT_END, cache_dir: Optional[str] = None,
                 seed: int = DEFAULT_SEED, subtree_cache_mb: int = 128,
                 eligibility_filter: bool = True, cache_scope: str = "strict"):
        if cache_scope not in CACHE_SCOPES:
            raise ValueError(f"未知 cache_scope: {cache_scope}（可选 {CACHE_SCOPES}）")
        self.n = int(n_instruments)
        self.start = start
        self.end = end
        self.seed = int(seed)
        # 缓存签名作用域：strict=数据源任一文变更即失效；window=只认窗口内内容
        self.cache_scope = str(cache_scope)
        # 子树结果缓存（公共子式复用）；<=0 关闭。worker 各自持有，按字节上限淘汰。
        self._sub_cache = G.SubtreeCache(max_bytes=int(subtree_cache_mb) * 1024 * 1024)
        self.eligibility_filter = bool(eligibility_filter)
        self.cache_dir = Path(cache_dir) if cache_dir else (_project_root() / "factor_data" / "mining" / "cache")
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.panel: Dict[str, pd.DataFrame] = {}
        self._label: Optional[pd.Series] = None
        self.instruments: List[str] = []
        self._prepared = False
        self._dates: Optional[pd.DatetimeIndex] = None
        self._eligibility_wide: Optional[pd.DataFrame] = None
        self._sample_sig_value: Optional[str] = None
        self._qlib_source_sig_value: Optional[str] = None
        # 按标签周期分桶的对照池周频 IC（5 日与 20 日标签不可混用）；
        # 键 = (horizon, 排序后的因子名单元组)，避免不同名单互相误命中
        self._ref_weekly_memo: Dict[tuple, pd.DataFrame] = {}

    @property
    def label(self) -> Optional[pd.Series]:
        """5 日标签序列；缓存命中路径延迟读取，worker 只用宽表时不触发长表加载。"""
        if self._label is None and self._prepared:
            p = self._label_path(5)
            if p.exists():
                lab = pd.read_parquet(p).iloc[:, 0]
                if lab.index.names != ["instrument", "datetime"]:
                    lab = lab.swaplevel().sort_index()
                self._label = lab.astype(float)
        return self._label

    @label.setter
    def label(self, value: Optional[pd.Series]) -> None:
        self._label = value

    # ── 缓存文件 ──

    def _fields_sig(self) -> str:
        """字段集合签名：面板缓存的键必须包含它，否则新增字段后会命中旧面板
        （缺列 → 求值全 NaN），这是 2026-12-14 补财务字段时发现的真实隐患。
        辅助轴（AXIS_FIELDS）也参与签名：它们不进 numeric_fields()，
        必须单独拼进来，否则补了行业列之后旧缓存照样命中、正交值恒为 NaN。"""
        import hashlib
        all_fields = list(G.numeric_fields()) + list(AXIS_FIELDS)
        return hashlib.sha1("|".join(sorted(all_fields)).encode()).hexdigest()[:8]

    def _window_calendar_digest(self) -> str:
        """返回 [start, end] 窗口内交易日列表的摘要（window 作用域专用）。

        入参: 无，使用实例的 start/end。
        出参: 8 位十六进制摘要；日历不可读时返回 "cal_unavailable"。
        边界: 只保留窗口内的日期——窗口之后追加的新交易日不参与摘要，
              这正是 window 作用域"追加刷新不失效"的依据。
        异常: 无（读取失败降级为固定标记，签名随之退化到 strict 级别的保守）。
        """
        from qlworks.config import QLIB_DATA_DIR

        cal = Path(QLIB_DATA_DIR) / "calendars" / "day.txt"
        try:
            lines = [ln.strip() for ln in cal.read_text(encoding="utf-8").splitlines()
                     if ln.strip()]
        except OSError:
            return "cal_unavailable"
        lo, hi = str(self.start)[:10], str(self.end)[:10]
        inside = [d for d in lines if lo <= d <= hi]
        return hashlib.sha1("|".join(inside).encode("ascii")).hexdigest()[:8]

    def _sample_sig(self) -> str:
        """股票池、研究协议与数据快照签名，防止池/数据更新后误命中旧缓存。

        strict（默认）: 日历/股票池/特征 bin 的 mtime 全部参与，任何数据刷新或代码变更都会失效。
        window:        只认窗口内交易日、股票池字节与标签管线源码摘要，追加新日期不会失效。
        """
        if self._sample_sig_value:
            return self._sample_sig_value
        import hashlib
        from qlworks.config import QLIB_DATA_DIR

        pool = Path(QLIB_DATA_DIR) / "instruments" / f"{INSTRUMENTS}.txt"
        try:
            raw = pool.read_bytes()
        except Exception:
            raw = str(pool).encode("utf-8")
        h = hashlib.sha1()
        h.update(SAMPLE_ALGO_VERSION.encode("ascii"))
        h.update(b"|")
        h.update(raw)
        h.update(f"|protocol={RESEARCH_PROTOCOL_VERSION}".encode("ascii"))
        h.update(
            f"|elig={int(FILTER_ST)}:{int(FILTER_NEW_STOCKS)}:"
            f"{int(FILTER_LIMIT_UPDOWN)}:{int(self.eligibility_filter)}".encode("ascii")
        )
        if self.cache_scope == "window":
            # 窗口作用域：数据侧只认窗口内内容，代码侧只认影响标签口径的三个源文件
            _pkg = Path(__file__).resolve().parents[1]
            code_sig = _digest_files([
                _pkg / "evaluation" / "label_pipeline.py",
                _pkg / "factors" / "filter_utils.py",
                _pkg / "pipeline_config.py",
            ])
            h.update(f"|scope=window|cal={self._window_calendar_digest()}".encode("ascii"))
            h.update(f"|code={code_sig}".encode("ascii"))
        else:
            h.update(f"|data={self.qlib_source_sig()}".encode("ascii"))
        self._sample_sig_value = h.hexdigest()[:8]
        return self._sample_sig_value

    def qlib_source_sig(self) -> str:
        """返回 Qlib 数据源签名；实例生命周期内缓存，避免重复扫描数据文件。"""
        if self._qlib_source_sig_value:
            return self._qlib_source_sig_value
        try:
            from qlworks.config import QLIB_DATA_DIR
            from qlworks.evaluation.factor_stats import qlib_source_signature

            value = qlib_source_signature(Path(QLIB_DATA_DIR), INSTRUMENTS)
        except Exception:
            value = "data_unavailable"
        self._qlib_source_sig_value = str(value or "data_unavailable")
        return self._qlib_source_sig_value

    def identity_context(self) -> Dict[str, object]:
        """返回实验身份所需的公共上下文，供挖掘脚本统一拼装。"""
        return {
            "qlib_source_sig": self.qlib_source_sig(),
            "eligibility_version": ELIGIBILITY_VERSION,
            "window_start": str(self.start)[:10],
            "window_end": str(self.end)[:10],
            "panel_seed": int(self.seed),
            "n_instruments": int(self.n),
            "sample_version": SAMPLE_ALGO_VERSION,
        }

    def _elig_path(self) -> Path:
        """资格掩码缓存路径（与面板共用签名，避免跨池/跨数据复用掩码）。"""
        return self.cache_dir / (
            f"elig_{self.n}_{self.start}_{self.end}_s{self.seed}_"
            f"{self._fields_sig()}_{self._sample_sig()}.npz"
        )

    def _load_elig_fast(self) -> Optional[pd.DataFrame]:
        """读取资格掩码快路径。

        入参: 无。
        出参: 与面板同轴（日期 × 股票）的 bool 宽表；文件缺失、形状不符或
              股票列表不一致时返回 None，由调用方回退重算。
        边界: 只在 instruments/_dates 已就绪后调用。
        异常: 无（读取失败一律回退重算，不改变结果）。
        """
        p = self._elig_path()
        if not p.exists() or not self.instruments or self._dates is None:
            return None
        try:
            with np.load(p, allow_pickle=False) as z:
                arr = z["arr"]
                inst = [str(x) for x in z["instruments"]]
                dates = pd.DatetimeIndex(np.asarray(z["dates_ns"], dtype="datetime64[ns]"))
            if arr.shape != (len(dates), len(inst)):
                return None
            if list(inst) != [str(c) for c in self.instruments]:
                return None
            if len(dates) != len(self._dates) or not dates.equals(self._dates):
                return None
            return pd.DataFrame(arr, index=dates, columns=inst)
        except Exception:
            return None

    def _save_elig_fast(self, mask: pd.DataFrame) -> None:
        """把资格掩码写入快路径缓存；失败忽略（不影响结果，只影响下次耗时）。"""
        try:
            p = self._elig_path()
            p.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp = tempfile.mkstemp(dir=str(p.parent), suffix=".tmp")
            # 必须用文件句柄写入：np.savez 传字符串且不以 .npz 结尾时会自行追加后缀
            with os.fdopen(fd, "wb") as fh:
                np.savez(
                    fh,
                    arr=np.asarray(mask.to_numpy(), dtype=bool),
                    instruments=np.asarray([str(c) for c in mask.columns]),
                    dates_ns=np.asarray(mask.index.values, dtype="datetime64[ns]"),
                )
            Path(tmp).replace(p)
        except Exception:
            pass

    def _ensure_eligibility_wide(self) -> None:
        """构建与面板同轴的逐日 ST/次新股资格掩码。

        入参: 无，使用 self.instruments 与 self._dates。
        出参: 无；结果写入 self._eligibility_wide。
        边界: eligibility_filter=False 或数据未就绪时保持 None。
        异常: ST/IPO 基础数据缺失时向上抛出，按 fail-closed 中止。
        注意: 掩码只作用于标签/IC，不删除原始因子面板。
        """
        if not self.eligibility_filter or self._eligibility_wide is not None:
            return
        if not self.instruments or self._dates is None:
            return
        cached = self._load_elig_fast()
        if cached is not None:
            self._eligibility_wide = cached
            return
        from qlworks.factors.filter_utils import build_tradeable_mask
        from qlworks.config import QLIB_DATA_DIR

        mask = build_tradeable_mask(
            self.instruments,
            self._dates,
            filter_new_stocks=FILTER_NEW_STOCKS,
            filter_st=FILTER_ST,
            data_dir=Path(QLIB_DATA_DIR),
        )
        arr = np.zeros((len(self._dates), len(self.instruments)), dtype=bool)
        col_pos = {str(c).lower(): i for i, c in enumerate(self.instruments)}
        for di, dt in enumerate(self._dates):
            allowed = mask.get(pd.Timestamp(dt), set()) if mask is not None else set()
            for code in allowed:
                pos = col_pos.get(str(code).lower())
                if pos is not None:
                    arr[di, pos] = True
        self._eligibility_wide = pd.DataFrame(
            arr, index=self._dates, columns=self.instruments
        )
        self._save_elig_fast(self._eligibility_wide)

    def _apply_eligibility_wide(self) -> None:
        """将资格掩码应用到当前标签宽表。

        入参: 无。
        出参: 无；就地更新当前及缓存宽表。
        边界: 未启用过滤或宽表为空时不操作。
        异常: 无。
        注意: 使用 where 将不合格样本标签置 NaN，不修改因子面板。
        """
        if self._label_wide is None or self._eligibility_wide is None:
            return
        eligibility = self._eligibility_wide.reindex(
            index=self._label_wide.index,
            columns=self._label_wide.columns,
        ).fillna(False).astype(bool)
        masked = self._label_wide.where(eligibility)
        self._label_wide = masked
        h = int(getattr(self, "_active_horizon", 5) or 5)
        self._label_wide_cache[h] = masked

    def _panel_path(self) -> Path:
        return self.cache_dir / (
            f"panel_{self.n}_{self.start}_{self.end}_s{self.seed}_"
            f"{self._fields_sig()}_{self._sample_sig()}.parquet")

    def _panel_fast_path(self) -> Path:
        """宽表面板快路径缓存（npz：arr + fields + dates + instruments）。

        [为什么] parquet 是长表（(instrument, datetime) 两行索引），缓存命中时
        需要 28 列逐列 unstack，实测 0.7s/列 ≈ 20s/份；一批里主进程要加载
        主面板 + 6 个复核面板 ≈ 130s，纯属重复搬运。这里把装配好的宽表存成
        (字段 × 日 × 股) 的 float32 连续数组，读取约 1s。
        文件是从 parquet 派生的加速缓存，缺失或损坏时自动回退慢路径重建。
        """
        p = self._panel_path()
        return p.with_name(p.stem + ".wide.npz")

    def _panel_mmap_path(self) -> Path:
        """宽表面板内存映射数组路径；多个 worker 可共享 OS page cache。"""
        p = self._panel_fast_path()
        return p.with_name(p.stem + ".npy")

    def _panel_mmap_meta_path(self) -> Path:
        """内存映射面板的字段/日期/股票元数据路径。"""
        p = self._panel_fast_path()
        return p.with_name(p.stem + ".meta.json")

    def _load_panel_fast(self) -> Optional[Dict[str, pd.DataFrame]]:
        """读取宽表快路径；文件缺失或损坏返回 None（调用方回退 parquet 慢路径）。"""
        mmap_path = self._panel_mmap_path()
        meta_path = self._panel_mmap_meta_path()
        if mmap_path.exists() and meta_path.exists():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                fields = [str(x) for x in meta["fields"]]
                dates = pd.DatetimeIndex(
                    np.asarray(meta["dates_ns"], dtype="datetime64[ns]")
                )
                inst = pd.Index([str(x) for x in meta["instruments"]])
                arr = np.load(mmap_path, mmap_mode="r", allow_pickle=False)
                if arr.ndim == 3 and arr.shape == (
                    len(fields), len(dates), len(inst)
                ):
                    return {
                        f: pd.DataFrame(
                            arr[i], index=dates, columns=inst, copy=False
                        )
                        for i, f in enumerate(fields)
                    }
            except Exception:
                pass
        p = self._panel_fast_path()
        if not p.exists():
            return None
        try:
            with np.load(p, allow_pickle=False) as z:
                arr = z["arr"]
                fields = [str(x) for x in z["fields"]]
                dates = pd.DatetimeIndex(z["dates"])
                inst = pd.Index([str(x) for x in z["instruments"]])
            if arr.ndim != 3 or arr.shape[0] != len(fields):
                return None
            return {f: pd.DataFrame(arr[i], index=dates, columns=inst, copy=False)
                    for i, f in enumerate(fields)}
        except Exception:
            return None

    def _save_panel_fast(self, panel: Dict[str, pd.DataFrame]) -> None:
        """把已装配的宽表面板写入快路径缓存；失败忽略（下次仍走慢路径，不影响结果）。"""
        if not panel:
            return
        try:
            fields = list(panel.keys())
            first = panel[fields[0]]
            shape = (len(fields), len(first.index), len(first.columns))
            mmap_path = self._panel_mmap_path()
            mmap_path.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp = tempfile.mkstemp(
                prefix=mmap_path.stem, suffix=".npy", dir=str(mmap_path.parent)
            )
            os.close(fd)
            try:
                # 逐字段写入 memmap，避免 np.stack 再复制一整份面板造成内存峰值。
                mem = np.lib.format.open_memmap(
                    tmp, mode="w+", dtype=np.float32, shape=shape
                )
                for i, field in enumerate(fields):
                    mem[i] = panel[field].to_numpy(dtype=np.float32, copy=False)
                mem.flush()
                del mem
                os.replace(tmp, mmap_path)
            except Exception:
                try:
                    os.unlink(tmp)
                except OSError:
                    pass
                raise
            _atomic_write_json(self._panel_mmap_meta_path(), {
                "fields": fields,
                "dates_ns": np.asarray(first.index.asi8, dtype="int64").tolist(),
                "instruments": [str(c) for c in first.columns],
            })
        except Exception:
            pass

    def _label_path(self, horizon: int = 5) -> Path:
        """标签缓存路径；包含股票池内容与抽样算法版本签名。"""
        sig = self._sample_sig()
        if int(horizon) == 5:
            return self.cache_dir / (
                f"label_{self.n}_{self.start}_{self.end}_s{self.seed}_{sig}.parquet")
        return self.cache_dir / (
            f"label{int(horizon)}d_{self.n}_{self.start}_{self.end}_s{self.seed}_{sig}.parquet")

    def _label_mmap_path(self, horizon: int = 5) -> Path:
        """标签宽表内存映射数组路径，供多个快筛 worker 共享页缓存。"""
        p = self._label_path(horizon)
        return p.with_name(p.stem + ".wide.npy")

    def _label_mmap_meta_path(self, horizon: int = 5) -> Path:
        """标签宽表元数据路径（日期、股票与数据类型）。"""
        p = self._label_path(horizon)
        return p.with_name(p.stem + ".wide.meta.json")

    def _load_label_wide_fast(self, horizon: int = 5) -> Optional[pd.DataFrame]:
        """读取标签宽表 memmap；缺失或损坏时返回 None。"""
        mmap_path = self._label_mmap_path(horizon)
        meta_path = self._label_mmap_meta_path(horizon)
        if not (mmap_path.exists() and meta_path.exists()):
            return None
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            dates = pd.DatetimeIndex(
                np.asarray(meta["dates_ns"], dtype="datetime64[ns]")
            )
            columns = pd.Index([str(x) for x in meta["columns"]])
            dtype = np.dtype(meta.get("dtype", "float64"))
            arr = np.load(mmap_path, mmap_mode="r", allow_pickle=False)
            if arr.ndim != 2 or arr.shape != (len(dates), len(columns)):
                return None
            return pd.DataFrame(
                np.asarray(arr, dtype=dtype), index=dates, columns=columns, copy=False
            )
        except Exception:
            return None

    def _save_label_wide_fast(self, wide: pd.DataFrame, horizon: int = 5) -> None:
        """原子写入标签宽表 memmap；失败忽略，不影响统计结果。"""
        if wide is None or wide.empty:
            return
        try:
            mmap_path = self._label_mmap_path(horizon)
            mmap_path.parent.mkdir(parents=True, exist_ok=True)
            arr = wide.to_numpy(dtype=np.float64, copy=False)
            fd, tmp = tempfile.mkstemp(
                prefix=mmap_path.stem, suffix=".npy", dir=str(mmap_path.parent)
            )
            os.close(fd)
            try:
                mem = np.lib.format.open_memmap(
                    tmp, mode="w+", dtype=np.float64, shape=arr.shape
                )
                mem[...] = arr
                mem.flush()
                del mem
                os.replace(tmp, mmap_path)
            except Exception:
                try:
                    os.unlink(tmp)
                except OSError:
                    pass
                raise
            _atomic_write_json(self._label_mmap_meta_path(horizon), {
                "dates_ns": np.asarray(wide.index.asi8, dtype="int64").tolist(),
                "columns": [str(c) for c in wide.columns],
                "dtype": "float64",
            })
        except Exception:
            pass

    def _read_label_series(self, horizon: int = 5) -> pd.Series:
        """按周期读取长表标签；5 日与多周期缓存共享同一入口。"""
        h = max(int(horizon or 5), 1)
        if h == 5:
            lab = self.label
            if lab is None:
                raise RuntimeError("5 日标签为空")
            return lab
        return self._build_label(h)

    # ── 抽样 ──

    def _q(self) -> List[str]:
        """qlib 查询用的股票代码（大写）。面板与标签统一用小写，两边不能混。"""
        return [c.upper() for c in self.instruments]

    def _stratified_sample(self) -> List[str]:
        """按多个时点的流通市值分层抽样，覆盖不同上市与退市阶段。

        入参: 无，使用实例的 start/end/n/seed 与全局股票池配置。
        出参: 小写股票代码列表。
        边界: 快照拉取失败时跳过该快照；若全部快照均不可用则抛异常，
              避免静默退化为无市值分层的抽样。
        """
        from qlworks.pipeline_config import load_instrument_periods
        from qlib.data import D

        periods = [
            (code.lower(), start, end)
            for code, start, end in load_instrument_periods(INSTRUMENTS)
            if end >= self.start and start <= self.end
        ]
        if len(periods) <= self.n:
            return sorted({code for code, _s, _e in periods})

        start_ts = pd.Timestamp(self.start)
        end_ts = pd.Timestamp(self.end)
        span = max((end_ts - start_ts).days, 1)
        fractions = (1 / 6, 1 / 2, 5 / 6)
        snapshots: List[pd.Series] = []
        for frac in fractions:
            snap_ts = start_ts + pd.Timedelta(days=int(span * frac))
            snap_start = snap_ts.strftime("%Y-%m-%d")
            snap_end = min(snap_ts + pd.Timedelta(days=14), end_ts).strftime("%Y-%m-%d")
            active = [
                code for code, start, end in periods
                if start <= snap_end and end >= snap_start
            ]
            if not active:
                continue
            parts = []
            try:
                for i in range(0, len(active), 1000):
                    batch = [c.upper() for c in active[i:i + 1000]]
                    raw = D.features(batch, ["$circ_mv"], snap_start, snap_end)
                    if raw is not None and not raw.empty:
                        parts.append(raw)
            except Exception as exc:
                print(f"  [抽样警告] 快照 {snap_start} 拉取失败: {exc}", file=sys.stderr)
                continue
            if not parts:
                continue
            raw = pd.concat(parts).sort_index()
            if isinstance(raw.columns, pd.MultiIndex):
                raw.columns = [c[0] for c in raw.columns]
            s = raw.iloc[:, 0].groupby(level="instrument").median().dropna()
            if not s.empty:
                s.index = [str(c).lower() for c in s.index]
                snapshots.append(s)

        if not snapshots:
            raise RuntimeError(
                "PIT 市值快照全部不可用，停止抽样以避免静默退化为无分层抽样"
            )
        picked = select_pit_sample(periods, snapshots, self.n, self.seed)
        if len(picked) < self.n:
            print(f"  [抽样警告] 目标 {self.n} 只，仅得到 {len(picked)} 只；"
                  f"请检查 PIT 股票池与 qlib 数据覆盖", file=sys.stderr)
        return picked

    # ── 面板构建 ──

    def prepare(self, force: bool = False) -> None:
        """构建或加载抽样面板与标签。

        缓存双命中时直接从 parquet 装配（约 1~2s，且不初始化 qlib）；
        缓存缺失时走 qlib 拉取（分钟级）。force=True 忽略缓存重建。
        """
        if self._prepared and not force:
            return
        # 面板可能重建/重载：旧缓存值已与新面板不对应，必须先清空
        self._sub_cache.clear()
        if not force and self._panel_path().exists() and self._label_path().exists():
            self._load_cache()
            self._ensure_label_wide()
            return

        _init_qlib()
        from qlib.data import D

        self.instruments = self._stratified_sample()

        # 1) 字段面板
        if self._panel_path().exists() and not force:
            long = pd.read_parquet(self._panel_path())
        else:
            fields = G.numeric_fields()
            # $circ_mv 已在 numeric_fields 里，去重后保留；AXIS_FIELDS 是类别轴，
            # 单独追加，供 indmv_* 联合正交使用（不进算术池）。
            exprs = list(dict.fromkeys(fields + ["$circ_mv"] + list(AXIS_FIELDS)))
            frames = []
            for i in range(0, len(self.instruments), 250):
                batch = self._q()[i:i + 250]
                raw = D.features(batch, exprs, self.start, self.end)
                if raw.empty:
                    continue
                if isinstance(raw.columns, pd.MultiIndex):
                    raw.columns = [c[0] for c in raw.columns]
                frames.append(raw)
            if not frames:
                raise RuntimeError("抽样面板为空：请检查 qlib 数据与股票池")
            long = pd.concat(frames).sort_index()
            long.index = long.index.set_levels(
                [lv.str.lower() if lv.name == "instrument" else lv for lv in long.index.levels]
            )
            _atomic_parquet(long, self._panel_path())

        self.panel = {}
        for col in long.columns:
            wide = long[col].unstack("instrument")
            wide = wide.sort_index()
            self.panel[str(col)] = wide
        self._dates = pd.DatetimeIndex(self.panel["$close"].index)
        self._save_panel_fast(self.panel)   # 派生快路径，下次命中约 1s 完成装配

        # 2) 标签（原始 → 可交易性过滤 → DK_L）
        if self._label_path().exists() and not force:
            label = pd.read_parquet(self._label_path()).iloc[:, 0]
        else:
            from qlworks.pipeline_config import LABEL_EXPR, LABEL_NAME
            from qlworks.evaluation.label_pipeline import apply_dk_label_series
            from qlworks.factors.filter_utils import filter_untradeable_labels

            raw = D.features(self._q(), [LABEL_EXPR], self.start, self.end)
            if raw.empty:
                raise RuntimeError("标签为空：请检查 qlib 数据区间")
            if isinstance(raw.columns, pd.MultiIndex):
                raw.columns = raw.columns.droplevel(1)
            raw = raw.rename(columns={raw.columns[0]: LABEL_NAME})
            try:
                filt = filter_untradeable_labels(
                    raw, self._q(), self.start, self.end, horizon=5,
                    filter_st=FILTER_ST,
                )
                if filt is None or filt.empty:
                    raise RuntimeError("过滤结果为空")
                raw = filt
            except Exception as exc:
                raise RuntimeError(
                    f"5 日标签可交易性过滤失败，停止快筛以避免口径漂移: {exc}"
                ) from exc
            raw = raw.reset_index()
            raw["instrument"] = raw["instrument"].str.lower()
            label = raw.set_index(["instrument", "datetime"])[LABEL_NAME].sort_index()
            label = apply_dk_label_series(
                label, quantile_norm=True, fetch_exposures=True,
                strict_exposures=True,
            )
            _atomic_parquet(label.to_frame("label"), self._label_path())

        if label.index.names != ["instrument", "datetime"]:
            label = label.swaplevel().sort_index()
        self.label = label.astype(float)
        # 宽表缓存：逐日截面 IC 的快速通道需要 (date × instrument) 视图
        self._label_wide: Optional[pd.DataFrame] = None
        self._active_horizon: int = 5
        self._label_wide_cache: Dict[int, pd.DataFrame] = {5: None}
        self._prepared = True
        self._ensure_label_wide()

    # ── 多周期标签（quality/value 慢变量用 20 日）──

    @staticmethod
    def label_expr_for(horizon: int) -> str:
        """h 日标签表达式：h 日后收盘 / 次日开盘 - 1（与既有 LABEL_5D 同构）。"""
        return f"Ref($close, -{int(horizon)}) / Ref($open, -1) - 1"

    def _build_label(self, horizon: int) -> pd.Series:
        """构造指定周期标签并缓存；口径与 5 日标签完全一致（可交易性过滤 + DK_L 中性化）。

        说明: 不做这一步的话，20 日标签会缺可交易性过滤，与 5 日标签不可比，
              家族间 IC 也就没有共同基准。
        """
        p = self._label_path(horizon)
        if p.exists():
            lab = pd.read_parquet(p).iloc[:, 0]
        else:
            _init_qlib()
            from qlib.data import D
            from qlworks.evaluation.label_pipeline import apply_dk_label_series
            from qlworks.factors.filter_utils import filter_untradeable_labels

            expr = self.label_expr_for(horizon)
            raw = D.features(self._q(), [expr], self.start, self.end)
            if raw.empty:
                raise RuntimeError(f"{horizon} 日标签为空：请检查 qlib 数据区间")
            if isinstance(raw.columns, pd.MultiIndex):
                raw.columns = raw.columns.droplevel(1)
            raw = raw.rename(columns={raw.columns[0]: f"LABEL_{horizon}D"})
            try:
                filt = filter_untradeable_labels(
                    raw, self._q(), self.start, self.end, horizon=horizon,
                    filter_st=FILTER_ST,
                )
                if filt is None or filt.empty:
                    raise RuntimeError("过滤结果为空")
                raw = filt
            except Exception as exc:
                raise RuntimeError(
                    f"{horizon} 日标签可交易性过滤失败，停止快筛以避免口径漂移: {exc}"
                ) from exc
            raw = raw.reset_index()
            raw["instrument"] = raw["instrument"].str.lower()
            lab = raw.set_index(["instrument", "datetime"])[f"LABEL_{horizon}D"].sort_index()
            lab = apply_dk_label_series(
                lab, quantile_norm=True, fetch_exposures=True,
                strict_exposures=True,
            )
            _atomic_parquet(lab.to_frame("label"), p)
        if lab.index.names != ["instrument", "datetime"]:
            lab = lab.swaplevel().sort_index()
        return lab.astype(float)

    def use_horizon(self, horizon: int = 5) -> None:
        """切换到指定标签周期，后续所有 IC / 交易性 / 暴露指标都基于该周期。

        入参:
            horizon: 5（默认，短周期量价）或 20（quality/value 慢变量）
        说明:
            切换只重建标签宽表，不重算面板。宽表按周期缓存，来回切换不会重复 unstack。
            `metrics_from_wide(horizon=...)` 会自动调用本方法，一般无需手工调。
        """
        h = int(horizon)
        if getattr(self, "_active_horizon", None) == h and self._label_wide is not None:
            self._apply_eligibility_wide()
            return
        self._ensure_eligibility_wide()
        cache = self._label_wide_cache.setdefault(h, None)
        if cache is None:
            cache = self._load_label_wide_fast(h)
            if cache is not None:
                self._label_wide_cache[h] = cache
        if cache is None:
            lab = self._read_label_series(h)
            if lab.index.names != ["instrument", "datetime"]:
                lab = lab.swaplevel().sort_index()
            cache = lab.unstack("instrument").reindex(
                index=self._dates, columns=sorted(lab.index.get_level_values("instrument").unique()))
            self._label_wide_cache[h] = cache
            self._save_label_wide_fast(cache, h)
        self._label_wide = cache
        self._active_horizon = h
        self._apply_eligibility_wide()

    def _load_cache(self) -> None:
        """缓存命中路径：从 parquet 装配面板与标签，不碰 qlib。

        注意: 股票池以面板文件列名为准（与当初抽样结果一致），不再重跑分层抽样，
              否则 qlib 初始化与行情拉取会吃掉每次运行的前几秒。
        优先读宽表快路径（npz，约 1s）；缺失时回退 parquet + 逐列 unstack（约 20s）
        并顺带写出快路径供后续批次复用。
        """
        panel = self._load_panel_fast()
        if panel is None:
            long = pd.read_parquet(self._panel_path())
            panel = {}
            for col in long.columns:
                panel[str(col)] = long[col].unstack("instrument").sort_index()
            self._save_panel_fast(panel)
        self.panel = panel
        self.instruments = [str(c) for c in self.panel["$close"].columns]
        self._dates = pd.DatetimeIndex(self.panel["$close"].index)

        wide5 = self._load_label_wide_fast(5)
        if wide5 is not None:
            self.label = None
            self._label_wide: Optional[pd.DataFrame] = wide5
            self._active_horizon: int = 5
            self._label_wide_cache: Dict[int, pd.DataFrame] = {5: wide5}
            self._prepared = True
            return

        label = pd.read_parquet(self._label_path()).iloc[:, 0]
        if label.index.names != ["instrument", "datetime"]:
            label = label.swaplevel().sort_index()
        self.label = label.astype(float)
        self._label_wide = None
        self._active_horizon: int = 5
        self._label_wide_cache: Dict[int, pd.DataFrame] = {5: None}
        self._prepared = True

    # ── 快速逐日 IC ──

    def _ensure_label_wide(self) -> None:
        """构建标签宽表与逐日秩（一次性，供 _daily_ic_fast 复用）。"""
        self._ensure_eligibility_wide()
        if self._label_wide is not None:
            self._apply_eligibility_wide()
            return
        h = int(getattr(self, "_active_horizon", 5) or 5)
        cache = self._label_wide_cache.get(h)
        if cache is None:
            cache = self._load_label_wide_fast(h)
        if cache is None:
            lab = self._read_label_series(h)
            if lab.index.names != ["instrument", "datetime"]:
                lab = lab.swaplevel().sort_index()
            cache = lab.unstack("instrument")
            cache = cache.reindex(index=self._dates, columns=sorted(cache.columns))
            self._save_label_wide_fast(cache, h)
        self._label_wide_cache[h] = cache
        self._label_wide = cache
        self._apply_eligibility_wide()

    @staticmethod
    def _rowwise_corr(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
        """逐行 Pearson 相关（成对剔除 NaN，零方差返回 NaN）。"""
        m = ~np.isnan(X) & ~np.isnan(Y)
        n = m.sum(axis=1).astype(float)
        Xm = np.where(m, X, 0.0)
        Ym = np.where(m, Y, 0.0)
        sx = Xm.sum(axis=1)
        sy = Ym.sum(axis=1)
        sxx = (Xm * Xm).sum(axis=1)
        syy = (Ym * Ym).sum(axis=1)
        sxy = (Xm * Ym).sum(axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            cov = sxy - sx * sy / n
            vx = sxx - sx * sx / n
            vy = syy - sy * sy / n
            ic = cov / np.sqrt(vx * vy)
        bad = (n < 2) | (vx <= 1e-18) | (vy <= 1e-18)
        ic[bad] = np.nan
        return ic

    def _daily_ic_wide(self, wides: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
        """逐日截面 Spearman IC（全向量化），index=交易日，列=因子。

        入参 wides: {因子名: (date × instrument) 宽表}，直接复用求值结果，省掉 stack/unstack 往返。
        口径: 在"因子与标签同时非缺失"的样本子集内取平均秩后算 Pearson（等价 Spearman）。
              实现上对每个因子先把非子集位置置 NaN 再 rank(axis=1)——pandas 的 rank 会跳过 NaN，
              因此得到的正是子集内的平均秩，且一次向量化完成所有交易日，无逐日循环。
        [实测备忘] 曾尝试自研 numpy 逐行平均秩替代 pandas.rank：结果一致但慢约 20%
              （pandas.rank 为 Cython 实现，argsort+分组平均的多趟 numpy 抵不过），已放弃，勿重复尝试。
        """
        self._ensure_label_wide()
        y_df = self._label_wide
        idx, cols = y_df.index, y_df.columns

        out: Dict[str, np.ndarray] = {}
        for name, w in wides.items():
            if not (w.index.equals(idx) and w.columns.equals(cols)):
                w = w.reindex(index=idx, columns=cols)
            mask = w.notna() & y_df.notna()
            xr = w.where(mask).rank(axis=1).to_numpy(dtype="float64")
            yr = y_df.where(mask).rank(axis=1).to_numpy(dtype="float64")
            out[name] = self._rowwise_corr(xr, yr)
        return pd.DataFrame(out, index=idx)

    def _daily_ic_fast(self, frame: pd.DataFrame) -> pd.DataFrame:
        """逐日 IC 快速通道的宽表入口（frame 为 (instrument, datetime) 长表，列=因子）。"""
        wides: Dict[str, pd.DataFrame] = {}
        for name in frame.columns:
            s = frame[name]
            if s.index.names != ["instrument", "datetime"]:
                s = s.swaplevel().sort_index()
            wides[name] = s.unstack("instrument")
        return self._daily_ic_wide(wides)

    # ── L2 可交易性 + L0 风险暴露（快筛代理，口径对齐 5 日标签）──

    def _trade_metrics_wide(self, wides: Mapping[str, pd.DataFrame],
                            direction: Optional[pd.Series] = None,
                            cost_bp: float = DEFAULT_COST_MODEL.round_trip_per_leg_bps,
                            n_groups: int = 5,
                            stride: int = 5) -> pd.DataFrame:
        """按日横截面分组的对空组合代理指标（不物化，全在内存宽表上算）。

        [为什么需要] IC/ICIR 只衡量"预测方向对不对"，不衡量"扣成本后还剩多少"。
            深评里 11 条因子有 9 条卡在"多空净收益为负 + 换手过高"，而快筛完全看不到
            这两项，导致快筛排序与深评档位 Spearman 仅 0.264。

        [口径] 每 stride 个交易日调仓（与 LABEL_5D 对齐，避免重叠期重复计收益）；
            等权分组；方向按 IC 符号（与深评一致，负 IC 因子做反向组合）；
            净收益 = 毛收益 - 2 × 换手 × 单腿往返成本。

        [入参] wides: {名字: 宽表 (date × instrument)}
            direction: 各因子方向（+1/-1），缺省按 IC 符号推断
            cost_bp: 单腿往返成本（基点），默认与深评 10+10+5=25bp
            n_groups: 分组数，默认 5
            stride: 调仓间隔（交易日），默认 5

        [出参] DataFrame(index=名字)，列：
            ls_gross / ls_net（期均毛/净收益）、ls_net_annual（年化）、
            ls_net_sharpe（年化）、turnover（单边换手率）、size_r2（对 log 市值 R² 中位）

        [注意] 这是代理指标不是实盘回测：刻意用等权、不设容量与冲击成本，
            目的是"排序"而非"估值"，因此只用于快筛门槛与排序。
        """
        self._ensure_label_wide()
        y = self._label_wide
        idx, cols = y.index, y.columns
        y_np = y.to_numpy(dtype="float64")
        stride = max(int(stride), 1)
        pos = np.arange(0, len(idx), stride)
        P, n_inst = len(pos), len(cols)
        y_p = y_np[pos]                     # (P, n) 调仓期标签
        y_ok = np.isfinite(y_p)

        # 市值暴露：一元回归 R² = Pearson 相关平方，直接复用 _rowwise_corr（全日期，不是调仓期）
        mv = self.panel.get("$circ_mv")
        mv_np = None
        if mv is not None:
            mvv = mv.reindex(index=idx, columns=cols).to_numpy(dtype="float64")
            mv_np = np.where(mvv > 0, np.log(np.where(mvv > 0, mvv, np.nan)), np.nan)

        cost_model = TransactionCostModel.from_leg_round_trip_bps(float(cost_bp))
        ppy = 252.0 / stride               # 年化期数
        min_valid = n_groups * 4
        out: Dict[str, Dict[str, float]] = {}
        for name, w in wides.items():
            x_full = w.reindex(index=idx, columns=cols).to_numpy(dtype="float64")
            x_p = x_full[pos]
            valid = np.isfinite(x_p) & y_ok
            cnt = valid.sum(axis=1)
            ok = cnt >= min_valid

            # 逐期百分位排名（NaN 置 +inf 排到末位，只对 valid 位置取分位）
            key = np.where(valid, x_p, np.inf)
            order = np.argsort(key, axis=1, kind="stable")
            ranks = np.empty_like(order)
            ar = np.arange(n_inst, dtype=np.int64)
            np.put_along_axis(ranks, order, np.broadcast_to(ar, (P, n_inst)), axis=1)
            denom = np.maximum(cnt, 1).astype("float64")
            pct = (ranks + 1.0) / (denom[:, None] + 1.0)   # (rank+1)/(N+1)，避开端点
            grp = np.minimum((pct * n_groups).astype(np.int64), n_groups - 1)

            # 各分组等权收益（5 组，只循环 5 次）
            y_grp = np.full((P, n_groups), np.nan)
            for k in range(n_groups):
                sel = valid & (grp == k)
                nk = sel.sum(axis=1)
                s = np.where(sel, y_p, 0.0).sum(axis=1)
                with np.errstate(divide="ignore", invalid="ignore"):
                    y_grp[:, k] = np.where(nk > 0, s / np.maximum(nk, 1), np.nan)

            top = (valid & (grp == n_groups - 1)).astype("float64")
            bot = (valid & (grp == 0)).astype("float64")
            # 换手：两端组成分变化 / 组内只数（等权口径，单边）；分母取相邻两期只数均值，
            # 否则组内只数随覆盖率波动会把换手率算到 1 以上。首期建仓按满换手计。
            to = np.full(P, np.nan)
            if P > 1:
                nt, nb = top.sum(axis=1), bot.sum(axis=1)
                # 等权组单边换手 = 进出只数 / (2×组内只数)；|diff| 已同时计"出"和"进"
                dt = 0.5 * np.abs(np.diff(top, axis=0)).sum(axis=1) / np.maximum(0.5 * (nt[1:] + nt[:-1]), 1.0)
                db = 0.5 * np.abs(np.diff(bot, axis=0)).sum(axis=1) / np.maximum(0.5 * (nb[1:] + nb[:-1]), 1.0)
                to[1:] = 0.5 * (dt + db)
            to[0] = 1.0

            gross = y_grp[:, -1] - y_grp[:, 0]
            keep = ok & np.isfinite(gross)
            if keep.sum() < 40:            # 有效调仓期太少：交覆盖率门槛处理
                out[name] = {"ls_gross": np.nan, "ls_net": np.nan, "ls_net_annual": np.nan,
                             "ls_net_oos": np.nan, "ls_net_sharpe": np.nan,
                             "turnover": np.nan, "size_r2": np.nan}
                continue
            gr = gross[keep]
            tr = np.where(np.isfinite(to[keep]), to[keep], 1.0)

            # 方向：walk-forward（只按前 60% 调仓期定多空方向，后 40% 才是样本外收益），
            # 避免"用全样本 IC 定方向"这种前视偏差；外部显式传入时以外部为准。
            if direction is not None and name in direction.index:
                dv = float(direction.loc[name])
                d = -1.0 if dv < 0 else 1.0
                cut = int(round(len(gr) * 0.6))
            else:
                cut = max(int(round(len(gr) * 0.6)), 1)
                head = gr[:cut]
                head = head[np.isfinite(head)]
                d = -1.0 if (head.size and float(np.mean(head)) < 0) else 1.0
            # tr 为两腿平均单边换手；由统一成本模型计算两腿合计扣费。
            cost_rates = np.fromiter(
                (cost_model.long_short_cost_rate(float(v)) for v in tr),
                dtype="float64",
                count=len(tr),
            )
            net = d * gr - cost_rates
            net_oos = net[cut:]
            sd = float(np.std(net, ddof=1)) if net.size > 1 else np.nan
            sharpe = (float(np.mean(net)) / sd * np.sqrt(ppy)) if sd and sd > 1e-12 else np.nan

            r2 = np.nan
            if mv_np is not None:
                try:
                    corr = self._rowwise_corr(x_full, mv_np)
                    cv = corr[np.isfinite(corr)]
                    if cv.size:
                        r2 = float(np.median(cv ** 2))
                except Exception:
                    r2 = np.nan

            out[name] = {
                "ls_gross": float(np.mean(d * gr)),
                "ls_net": float(np.mean(net)),
                "ls_net_annual": float(np.mean(net) * ppy),
                "ls_net_oos": float(np.mean(net_oos) * ppy) if net_oos.size else np.nan,
                "ls_net_sharpe": sharpe,
                "turnover": float(np.mean(tr)),
                "size_r2": r2,
            }
        return pd.DataFrame(out).T

    # ── L0 风格暴露与残差 alpha（快筛代理）──

    def _industry_masks(self, idx: pd.Index, cols: pd.Index):
        """行业分组掩码列表，供业内去均值复用（一次构建、全因子共享）。

        [入参] idx / cols: 标签宽表的日期与标的轴，保证与因子宽表严格对齐
        [出参] (masks, n_codes)；面板无 $sw_l1 或全缺失时返回 (None, 0)
        [注意] 掩码只对"有行业编码"的样本为 True，缺编码样本在所有掩码里都是
            False，demean 结果保持 NaN——绝不用全市场均值兜底，否则等于凭空
            制造一份"伪市场中性化"，与深评的行业中性化口径对不上。
        """
        ind = self.panel.get("$sw_l1")
        if ind is None:
            return None, 0
        ind_np = ind.reindex(index=idx, columns=cols).to_numpy(dtype="float64")
        codes = np.unique(ind_np[np.isfinite(ind_np)])
        if codes.size == 0:
            return None, 0
        return [ind_np == c for c in codes], int(codes.size)

    def _industry_code_matrix(self, idx: pd.Index, cols: pd.Index):
        """返回 (行业整数编码矩阵, 行业数)；缺失编码为 -1。"""
        ind = self.panel.get("$sw_l1")
        if ind is None:
            return None, 0
        ind_np = ind.reindex(index=idx, columns=cols).to_numpy(dtype="float64")
        valid = np.isfinite(ind_np)
        if not valid.any():
            return None, 0
        values = ind_np[valid]
        unique, inverse = np.unique(values, return_inverse=True)
        codes = np.full(ind_np.shape, -1, dtype=np.int64)
        codes[valid] = inverse
        return codes, int(unique.size)

    @staticmethod
    def _demean_by_code(values: np.ndarray, codes: np.ndarray, n_codes: int) -> np.ndarray:
        """按逐日行业编码去均值；不改动无行业编码或非有限值。"""
        if values.size == 0 or n_codes <= 0:
            return np.full_like(values, np.nan, dtype="float64")
        rows, n_cols = values.shape
        valid = (codes >= 0) & np.isfinite(values)
        out = np.full((rows, n_cols), np.nan, dtype="float64")
        if not valid.any():
            return out
        row_idx = np.broadcast_to(
            np.arange(rows, dtype=np.int64)[:, None], (rows, n_cols)
        )
        flat_idx = row_idx[valid] * int(n_codes) + codes[valid]
        vals = values[valid]
        sums = np.bincount(flat_idx, weights=vals, minlength=rows * int(n_codes))
        counts = np.bincount(flat_idx, minlength=rows * int(n_codes))
        means = sums / np.maximum(counts, 1)
        out[valid] = vals - means[flat_idx]
        return out

    def orthogonalize(self, wides: Mapping[str, pd.DataFrame]) -> Dict[str, pd.DataFrame]:
        """行业+市值双正交：返回与入参同形状的残差宽表。

        [入参] wides: {名字: (date × instrument)} 因子宽表
        [出参] {名字: 同形状残差宽表}；缺 $sw_l1 / $circ_mv 时返回 {}，
            调用方据此判定"正交值缺失"，不得退化为裸 IC 放行。
        [口径] 与 _exposure_metrics_wide 的 indmv_* 完全同源：
            1) 按 $sw_l1 行业内去均值（掩码只覆盖有行业编码的样本，
               缺编码的不参与，绝不用全市场均值兜底）；
            2) 对 log($circ_mv) 先做行业内去均值，再对纯截面市值残差做逐日
               一元回归，避免全市场市值均值把行业偏移重新带回残差。
        [为什么单独抽出来] 多面板复核（mine_factors._panel_consistency）必须与主面板
            走同一套正交口径，否则"主面板用正交 IC、复核面板用裸 IC"会互相打架，
            复核强度判据直接失效。实现只此一份。
        """
        ind = self.panel.get("$sw_l1")
        mv = self.panel.get("$circ_mv")
        if ind is None or mv is None:
            return {}
        self._ensure_label_wide()
        idx, cols = self._label_wide.index, self._label_wide.columns
        codes, n_codes = self._industry_code_matrix(idx, cols)
        if codes is None or n_codes <= 0:
            return {}
        mvv = mv.reindex(index=idx, columns=cols).to_numpy(dtype="float64")
        mv_np = np.log(np.where(mvv > 0, mvv, np.nan))
        mv_within = self._demean_by_code(mv_np, codes, n_codes)
        sd_m = np.nanstd(mv_within, axis=1)

        out: Dict[str, pd.DataFrame] = {}
        for name, w in wides.items():
            x = w.reindex(index=idx, columns=cols).to_numpy(dtype="float64")
            neu = self._demean_by_code(x, codes, n_codes)
            r_xm = self._rowwise_corr(neu, mv_within)
            sd_x = np.nanstd(neu, axis=1)
            with np.errstate(divide="ignore", invalid="ignore"):
                beta = r_xm * sd_x / sd_m
            neu = neu - np.where(np.isfinite(beta), beta, 0.0)[:, None] * mv_within
            out[name] = pd.DataFrame(neu, index=idx, columns=cols)
        return out

    def _exposure_metrics_wide(self, wides: Mapping[str, pd.DataFrame],
                               indmv_names: Optional[Sequence[str]] = None) -> pd.DataFrame:
        """价格暴露，以及剔除价格 / 行业+市值后的纯化 alpha。

        [为什么需要] 两件事，都是实证驱动的：
            1) 价格伪装：M_1F34B8C3 = ($grossprofit_margin / $low) 的 ICIR 8.41，
               剔除 log(收盘价) 后塌到 0.74，即 91% 的强度来自"低价股"暴露；
               而剔除 log(市值) 后 IC 反而升到 0.0229——现有 size_r2 门完全抓不到。
               A 股低价效应与市值效应并不等价，只查市值等于给价格伪装因子发通行证。
            2) 行业/市值污染：实测 34 条已入库因子，做"行业内去均值 + 剔除
               log(流通市值)"后，quality 族 IC 保留率中位数仅 0.448（9 条里 7 条
               低于 0.5，netprofit_margin 从 0.0164 掉到 0.0058），而
               momentum_price 族中位数 0.973（正交后反而更强）。
               财务因子天然带行业属性（银行 ROA 低、白酒毛利高），抽样面板行业
               分布不均时会伪装成 alpha；量价因子则不含这层暴露。
               所以污染是家族特异的，只对 quality/value 换判定口径，不搞一刀切。

        [口径] 用逐日横截面 Pearson 相关 + 偏相关公式（FWL 定理的相关系数形式）：
                r(X,Y|P) = (r_xy - r_xp·r_py) / sqrt((1-r_xp²)(1-r_py²))
            等价于"把 X 对 P 做横截面回归后取残差再与 Y 相关"，但只需三次向量化相关，
            比逐日 lstsq 快约 20 倍（实测 lstsq 全样本不可接受）。
            indmv_* 在此之上多一步：先对 X 按 $sw_l1 行业内去均值，再剔除 log(流通市值)。
            用 Pearson 而非 Spearman：偏相关是线性代数恒等式，只在 Pearson 下严格成立；
            方向与量级用于筛除，精度由深评复核。

        [入参] wides: {名字: (date × instrument)} 因子宽表
            indmv_names: 只对这些键做行业+市值双正交（None=全部）；
                双正交 + 残差 Spearman IC 占 _exposure_metrics_wide 九成耗时，
                而 indmv_* 只有 quality/value 的判定会用，量价族跳过以提速。
        [出参] DataFrame(index=名字)，列：
            px_corr    因子与 log(收盘价) 的日横截面相关中位数
            price_r2   上述相关平方的中位数（与 size_r2 同口径）
            resid_keep 剔除价格后 Pearson IC 保留比例（<0.5 视为价格伪装）
            resid_ic   剔除价格后的偏相关 IC 均值
            resid_icir 偏相关序列的 IR（按当前标签周期年化）
            indmv_ic   行业+市值双正交后的 IC 均值（与 ic 同为 Spearman 口径，
                       故可直接替代 ic 去比家族的 ic_min；quality/value 的判定用它）
            indmv_icir 同上序列的周频未年化 IR（与 icir 完全同口径）

        [注意] 收盘价缺失时 resid_* 与 px_corr 走"跳过该门"（不误杀）；
            $sw_l1 缺失时 indmv_* 恒 NaN，调用方应把 quality/value 判为
            "正交值缺失"而拒绝——宁可不出因子，也不放行虚高 IC。
        """
        self._ensure_label_wide()
        y_df = self._label_wide
        idx, cols = y_df.index, y_df.columns
        y_np = y_df.to_numpy(dtype="float64")
        h_act = int(getattr(self, "_active_horizon", 5) or 5)
        ann = np.sqrt(252.0 / h_act)

        px = self.panel.get("$close")
        lp_np = None
        if px is not None:
            pv = px.reindex(index=idx, columns=cols).to_numpy(dtype="float64")
            lp_np = np.log(np.where(pv > 0, pv, np.nan))
        r_py = self._rowwise_corr(lp_np, y_np) if lp_np is not None else None

        cols_out = ("px_corr", "price_r2", "resid_keep", "resid_ic", "resid_icir",
                    "indmv_ic", "indmv_icir")
        out: Dict[str, Dict[str, float]] = {}
        # 口径 B 第一步（行业去均值 + 剔除市值）统一走 orthogonalize，
        # 保证与多面板复核共用同一份实现。只对指定因子做（未指定=全部）。
        if indmv_names is None:
            _neu_src = wides
        else:
            _need = set(indmv_names)
            _neu_src = {k: v for k, v in wides.items() if k in _need}
        neu_wides = self.orthogonalize(_neu_src) if _neu_src else {}
        for name, w in wides.items():
            rec = {c: np.nan for c in cols_out}
            x = w.reindex(index=idx, columns=cols).to_numpy(dtype="float64")
            r_xy = self._rowwise_corr(x, y_np)
            base = float(np.nanmean(r_xy)) if np.isfinite(r_xy).any() else np.nan

            # ── 口径 A：只剔除 log(收盘价)，Pearson 偏相关 ──
            if lp_np is not None:
                r_xp = self._rowwise_corr(x, lp_np)
                den = np.sqrt(np.maximum((1.0 - r_xp ** 2) * (1.0 - r_py ** 2), 1e-12))
                with np.errstate(divide="ignore", invalid="ignore"):
                    pr = (r_xy - r_xp * r_py) / den
                okp = np.isfinite(pr)
                if okp.any():
                    resid_ic = float(np.mean(pr[okp]))
                    resid_icir = np.nan
                    if okp.sum() > 30:
                        sd = float(np.std(pr[okp], ddof=1))
                        resid_icir = (resid_ic / sd * ann) if sd > 1e-12 else np.nan
                    cxp = r_xp[np.isfinite(r_xp)]
                    rec.update({
                        "px_corr": float(np.median(cxp)) if cxp.size else np.nan,
                        "price_r2": float(np.median(cxp ** 2)) if cxp.size else np.nan,
                        "resid_ic": resid_ic,
                        "resid_icir": resid_icir,
                        "resid_keep": (resid_ic / base) if (base and abs(base) > 1e-9) else np.nan,
                    })
            out[name] = rec

        # ── 口径 B 第二步：残差按 Spearman 算逐日 IC → 周频聚合（与 _metrics_core 同口径）──
        if neu_wides:
            try:
                ic_mat = self._daily_ic_wide(neu_wides)
            except Exception as exc:            # noqa: BLE001
                print(f"  [警告] 行业市值正交 IC 计算失败: {exc}", file=sys.stderr)
                ic_mat = None
            if ic_mat is not None and not ic_mat.empty:
                weekly_frame = aggregate_weekly_ic(
                    ic_mat, min_valid_days=1
                ).mean
                for name in neu_wides:
                    if name not in ic_mat.columns:
                        continue
                    s_full = pd.to_numeric(
                        ic_mat[name], errors="coerce"
                    ).replace([np.inf, -np.inf], np.nan).dropna()
                    if s_full.size < 60:
                        continue
                    wk = (
                        weekly_frame[name].dropna()
                        if name in weekly_frame.columns
                        else pd.Series(dtype=float)
                    )
                    sd_w = float(wk.std(ddof=1)) if len(wk) > 2 else np.nan
                    out[name]["indmv_ic"] = float(s_full.mean())
                    out[name]["indmv_icir"] = (
                        float(wk.mean()) / sd_w
                        if (sd_w and sd_w > 1e-12) else np.nan)
        return pd.DataFrame(out).T

    # ── 求值 ──

    def _reference_cache_path(self, horizon: int) -> Path:
        """对照池周频 IC 缓存路径，包含抽样版本、字段集合与标签周期。"""
        h = max(int(horizon or 5), 1)
        return self.cache_dir / (
            f"ref_v2_h{h}_{WEEKLY_IC_VERSION}_{self.n}_{self.start}_{self.end}_s{self.seed}_"
            f"{self._sample_sig()}_{self._fields_sig()}.parquet"
        )

    def reference_weekly_ic(self, names: Sequence[str]) -> Optional[pd.DataFrame]:
        """库内已有因子的周频 IC 序列（用于冗余判定），index=周频日期，列=因子名。

        数据来源: factor_data/warehouse/<name>/data.parquet（物化值），
        截取到与快筛面板相同的股票与区间；缺失的因子名自动跳过。

        说明:
            1) 用"周频 IC 序列相关性"做冗余代理，只用于快筛阶段省算力；
               正式冗余判定仍由 A/C 段的截面相关性把关。
            2) [2026-12-17 修复] 内存与磁盘缓存都按标签周期(horizon)分桶：
               旧实现只有一个 `_ref_weekly` 且缓存文件名不含 horizon，
               同一进程先算 5 日后切 20 日会把 5 日的对照池误当 20 日使用。
            3) [2026-12-17 提速] 对照池由 36 扩到全库 444 因子：
               - 内存 memo 键 = (horizon, 排序后的名单)，不同名单不互相误命中；
               - 磁盘缓存粒度 = 每个 (horizon, n, 区间, seed) 一份全库周频 IC 表，
                 新入 warehouse 的因子只补算缺失列（增量），不再因名单变化整表重建；
               - 缺失列构建走多进程（Windows spawn，子进程只读共享标签宽表），
                 绕开 pandas rank 的 GIL 限制；多进程不可用时自动回退单进程。
        """
        h = int(getattr(self, "_active_horizon", 5) or 5)
        names = list(dict.fromkeys(str(n) for n in names))
        memo_key = (h, tuple(sorted(names)))
        if memo_key in self._ref_weekly_memo:
            return self._ref_weekly_memo[memo_key]
        if not self._prepared:
            self.prepare()
        self.use_horizon(h)        # 确保标签宽表对应当前 horizon（幂等）
        self._ensure_label_wide()  # 先建好标签宽表（懒加载，多进程前取快照）

        cache_path = self._reference_cache_path(h)
        cached = pd.DataFrame()
        cache_mtime = 0
        if cache_path.exists():
            try:
                cached = pd.read_parquet(cache_path)
                cache_mtime = cache_path.stat().st_mtime_ns
            except Exception:
                cached = pd.DataFrame()
        have = set(cached.columns)
        wh = _project_root() / "factor_data" / "warehouse"
        stale = set()
        if cache_mtime and not cached.empty:
            for name in names:
                if name not in have:
                    continue
                data_path = wh / name / "data.parquet"
                if not data_path.exists():
                    stale.add(name)
                    continue
                if data_path.stat().st_mtime_ns > cache_mtime:
                    stale.add(name)
        missing = [n for n in names if n not in have or n in stale]
        if missing:
            if stale and not cached.empty:
                cached = cached.drop(
                    columns=[c for c in missing if c in cached.columns],
                    errors="ignore",
                )
            y_df = self._label_wide
            idx, cols = y_df.index, y_df.columns
            wk_index = weekly_index(idx)
            init_args = (str(wh), list(self.instruments), self.start, self.end,
                         idx, cols, y_df.to_numpy(dtype="float64"), wk_index)
            new_cols: Dict[str, np.ndarray] = {}
            n_proc = max(1, min(8, (os.cpu_count() or 4), len(missing)))
            try:
                import multiprocessing as mp
                ctx = mp.get_context("spawn")
                with ctx.Pool(processes=n_proc, initializer=_ref_worker_init,
                              initargs=init_args) as pool:
                    for name, arr in pool.imap_unordered(_ref_worker_one, missing, chunksize=4):
                        if arr is not None:
                            new_cols[name] = arr
            except Exception as exc:  # noqa: BLE001
                print(f"  [警告] 对照池多进程构建失败，回退单进程: {exc}", file=sys.stderr)
                _ref_worker_init(*init_args)
                for name in missing:
                    _, arr = _ref_worker_one(name)
                    if arr is not None:
                        new_cols[name] = arr
            if new_cols:
                add = pd.DataFrame(new_cols, index=wk_index)
                cached = add if cached.empty else cached.join(add, how="outer")
                cached = cached.sort_index()
                try:
                    cache_path.parent.mkdir(parents=True, exist_ok=True)
                    _atomic_parquet(cached, cache_path)
                except Exception:
                    pass  # 写缓存失败不影响本次判定
        out = (cached[[c for c in names if c in cached.columns]]
               if not cached.empty else pd.DataFrame())
        self._ref_weekly_memo[memo_key] = out
        return out

    @staticmethod
    def max_corr_with_refs(ic_weekly: Optional[np.ndarray],
                           weekly_index,
                           ref: Optional[pd.DataFrame]) -> Tuple[float, str]:
        """候选因子的周频 IC 序列与库内因子的最大相关（取绝对值）。

        [2026-12-17 向量化] 原实现逐列 pd.concat + corr（444 列 × 每条候选），
        改为一次性成对剔除缺失后算 Pearson，口径不变（|corr|、n≥30 才参评）。

        [2026-12-26 长度守卫] 周频 IC 的索引是按批切分后重新算出来的：某批若丢了
        没有信号的周，周数会比另一批少（实测 501 vs 512）。长度不一致时无法按日期
        对齐，返回 NaN（不做冗余判定）——绝不能按位置硬拼，那会拿错位的周做比较。
        """
        if ic_weekly is None or ref is None or ref.empty or len(ic_weekly) == 0:
            return float("nan"), ""
        values = np.asarray(ic_weekly, dtype=float)
        if weekly_index is None or len(values) != len(weekly_index):
            return float("nan"), ""
        s = pd.Series(values, index=weekly_index)
        r = ref.reindex(s.index)
        if r.empty:
            return float("nan"), ""
        R = r.to_numpy(dtype="float64")
        S = s.to_numpy(dtype="float64")[:, None]
        m = ~np.isnan(R) & ~np.isnan(S)
        n = m.sum(axis=0).astype("float64")
        S0 = np.where(m, S, 0.0)
        R0 = np.where(m, R, 0.0)
        sx = S0.sum(axis=0)
        sy = R0.sum(axis=0)
        sxx = (S0 * S0).sum(axis=0)
        syy = (R0 * R0).sum(axis=0)
        sxy = (S0 * R0).sum(axis=0)
        with np.errstate(divide="ignore", invalid="ignore"):
            cov = sxy - sx * sy / n
            vx = sxx - sx * sx / n
            vy = syy - sy * sy / n
            c = cov / np.sqrt(vx * vy)
        bad = (n < 30) | (vx <= 1e-18) | (vy <= 1e-18) | ~np.isfinite(c)
        c[bad] = np.nan
        if np.all(np.isnan(c)):
            return float("nan"), ""
        j = int(np.nanargmax(np.abs(c)))
        return float(c[j]), str(ref.columns[j])

    def evaluate_node(self, node: G.Node) -> pd.Series:
        """单表达式求值，返回 (instrument, datetime) MultiIndex Series。"""
        if not self._prepared:
            self.prepare()
        wide = G.evaluate(node, self.panel, memo=self._sub_cache)
        return G.to_series(wide)

    def evaluate_batch(self, items: Sequence[Tuple[str, G.Node]],
                       progress: bool = False,
                       indmv_names: Optional[Sequence[str]] = None
                       ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """批量求值 + 周频指标。

        入参:
            items: [(fingerprint, node), ...]
            indmv_names: 需要 indmv_*（行业+市值双正交）指标的因子键；
                None=全部计算（兼容旧调用），空序列=全部跳过。
                快筛主路径只在 family ∈ quality/value 时传入，量价族
                （占账本 73%）不做正交，省约 34% 求值耗时。
        出参:
            metrics:   index=fingerprint，列 coverage/nunique/ic/ic_std/icir/icir_nw/win_rate/n_weeks
            weekly_ic: index=周频日期，列=fingerprint（供账本做 N_eff 折算）
        """
        if not self._prepared:
            self.prepare()
        if not items:
            return pd.DataFrame(), pd.DataFrame()

        cols_done: Dict[str, pd.DataFrame] = {}
        for fp, node in items:
            try:
                # 直接保留宽表，避免 stack 往返；同一批共用子树缓存
                cols_done[fp] = G.evaluate(node, self.panel, memo=self._sub_cache)
            except Exception as exc:  # 单条失败不拖垮整批
                if progress:
                    print(f"  [跳过] {fp} 求值失败: {exc}")
                continue
        if not cols_done:
            return pd.DataFrame(), pd.DataFrame()
        return self.metrics_from_wide(cols_done, progress=progress, indmv_names=indmv_names)

    def metrics_from_wide(self, wides: Mapping[str, pd.DataFrame],
                          progress: bool = False,
                          horizon: Optional[int] = None,
                          indmv_names: Optional[Sequence[str]] = None) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """宽表入口的周频指标（与 metrics_from_frame 口径一致，省掉长宽转换）。

        入参:
            horizon: 标签周期；None 表示沿用当前 active 周期（默认 5 日）。
                     quality/value 这类慢变量应显式传 20，否则 5 日窗口里
                     财务字段的 IC 被噪声稀释，跨家族比较会出现系统性压制。
            indmv_names: 需要 indmv_* 正交指标的因子键；None=全部（旧行为），
                     空序列=不做正交（其余指标与旧口径逐位一致）。
        """
        if horizon is not None:
            self.use_horizon(horizon)
        self._ensure_label_wide()
        names = list(wides)
        y_np = self._label_wide.to_numpy(dtype="float64")
        y_valid = np.isfinite(y_np).sum()
        cov, nuniq = {}, {}
        for name in names:
            v = wides[name].reindex(index=self._label_wide.index,
                                    columns=self._label_wide.columns).to_numpy(dtype="float64")
            finite = np.isfinite(v)
            # 覆盖率 = 有效样本 / 可评分样本（标签非缺失），比"占全部单元格"更贴近 IC 实际用到的样本
            cov[name] = float((finite & np.isfinite(y_np)).sum()) / y_valid if y_valid else 0.0
            nuniq[name] = int(np.unique(v[finite]).size)
        daily_ic = self._daily_ic_wide(wides)
        metrics, weekly = self._metrics_core(daily_ic, pd.Series(cov), pd.Series(nuniq),
                                             names, progress)
        h_act = max(int(getattr(self, "_active_horizon", 5) or 5), 1)
        metrics["trade_ok"] = False
        metrics["exposure_ok"] = False
        # L2 可交易性 / L0 市值暴露：叠加到同一张指标表，供闸门与排序使用
        try:
            # 不传 direction：让指标内部按"前 60% 定方向、后 40% 评估"做 walk-forward
            trade = self._trade_metrics_wide(wides, stride=h_act)
            if not trade.empty:
                metrics = metrics.join(trade, how="left")
                req_cols = [c for c in ("size_r2", "turnover", "ls_net_oos")
                            if c in trade.columns]
                if len(req_cols) == 3:
                    metrics["trade_ok"] = trade[req_cols].notna().all(axis=1)
        except Exception as exc:
            print(f"  [警告] 可交易性指标计算失败，按 fail-closed 处理: {exc}", file=sys.stderr)
        # [P0-4] 价格暴露与残差 alpha：size_r2 抓不到的"低价股伪装"由这道门负责
        # [2026-12-16] 同表还输出 indmv_*：行业+市值双正交后的纯化 IC，
        #              供 quality/value 家族的 IC 判定使用（见 _exposure_metrics_wide）
        try:
            expo = self._exposure_metrics_wide(wides, indmv_names=indmv_names)
            if not expo.empty:
                metrics = metrics.join(expo, how="left")
                need_indmv = indmv_names is None or len(indmv_names) > 0
                expo_ok = (
                    "$close" in self.panel
                    and "$circ_mv" in self.panel
                    and (not need_indmv or "$sw_l1" in self.panel)
                    and all(c in expo.columns for c in ("price_r2", "resid_keep"))
                )
                if expo_ok:
                    expo_ok_s = exposure_ok_series(expo, indmv_names)
                    metrics["exposure_ok"] = expo_ok_s
        except Exception as exc:
            print(f"  [警告] 暴露指标计算失败，按 fail-closed 处理: {exc}", file=sys.stderr)
        return metrics, weekly

    def metrics_from_frame(self, frame: pd.DataFrame, progress: bool = False,
                           fast_ic: bool = True) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """对已求值的因子长表（列=因子）计算周频指标。

        fast_ic=True 走向量化逐日 IC；False 走 selector 的正式实现，用于交叉校验。
        """
        names = list(frame.columns)
        cov = frame.notna().mean(axis=0)
        nuniq = frame.nunique(dropna=True, axis=0)

        if fast_ic:
            daily_ic = self._daily_ic_fast(frame)
        else:
            from qlworks.evaluation.selector import compute_daily_ic_frame
            daily_ic = compute_daily_ic_frame(frame, self.label)
        return self._metrics_core(daily_ic, cov, nuniq, names, progress)

    def _metrics_core(self, daily_ic: pd.DataFrame, cov: pd.Series, nuniq: pd.Series,
                      names: Sequence[str],
                      progress: bool = False) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """逐日 IC → 日历 W-FRI 有效日均值 → 指标表。"""
        from qlworks.evaluation.ic_analysis import calc_newey_west_tstat

        if daily_ic.empty:
            metrics = pd.DataFrame({"coverage": cov, "nunique": nuniq})
            return metrics, pd.DataFrame()

        # 周频口径：日历 W-FRI 分组的有效日均值（与 factor_screen/deep_eval 共用）
        weekly_bundle = aggregate_weekly_ic(daily_ic, min_valid_days=1)
        weekly = weekly_bundle.mean.copy()
        weekly.attrs["weekly_ic_version"] = weekly_bundle.version
        weekly.attrs["weekly_ic_counts"] = weekly_bundle.counts.astype(int).to_dict(
            orient="list"
        )
        weekly.attrs["weekly_ic_count_index"] = [
            pd.Timestamp(ts).date().isoformat() for ts in weekly_bundle.counts.index
        ]
        weekly.attrs["weekly_ic_boundary_week_rule"] = weekly_bundle.boundary_week_rule
        weekly.attrs["weekly_ic_min_valid_days"] = weekly_bundle.min_valid_days

        ic_mean = weekly.mean(axis=0)
        ic_std = weekly.std(axis=0, ddof=1).replace(0, np.nan)

        nw_std = {}
        # 向量化 Newey-West（Bartlett 核），与 calc_newey_west_tstat 同式同舍入：
        # 无缺失的列整块算完（原实现逐列 Python 循环，约 0.4s/条）；
        # 含缺失的列回退逐列调用原函数（dropna 后相邻间距会变，不能直接套矩阵公式）
        wk_np = weekly.to_numpy(dtype="float64")
        n_wk, n_col = wk_np.shape
        if n_wk >= 10:
            lags = int(4 * (n_wk / 100) ** (2 / 9))
            lags = max(1, min(lags, n_wk // 3))
            full_cols = np.isfinite(wk_np).all(axis=0)
            if full_cols.any():
                cols_f = np.flatnonzero(full_cols)
                resid = wk_np[:, cols_f] - wk_np[:, cols_f].mean(axis=0)
                nw_var = (resid ** 2).mean(axis=0)
                for j in range(1, lags + 1):
                    nw_var = nw_var + 2 * (1 - j / (lags + 1)) * (
                        resid[j:] * resid[:-j]).mean(axis=0)
                nw_var = np.maximum(nw_var / n_wk, 1e-20)
                se_arr = np.sqrt(nw_var)
                for k, ci in enumerate(cols_f):
                    se_r = float(round(float(se_arr[k]), 6))
                    if se_r > 1e-12:
                        nw_std[weekly.columns[ci]] = se_r * np.sqrt(n_wk)
                    else:
                        nw_std[weekly.columns[ci]] = float(np.std(wk_np[:, ci], ddof=1))
        for c in weekly.columns:
            if c in nw_std:
                continue
            s = weekly[c].dropna()
            if len(s) >= 10:
                info = calc_newey_west_tstat(s)
                se = info.get("nw_std")
                n = info.get("n_obs", len(s))
                nw_std[c] = (se * np.sqrt(n)) if (se and se > 1e-12 and n > 0) else float(s.std())
            else:
                nw_std[c] = float(s.std()) if len(s) > 1 else np.nan
        nw_series = pd.Series(nw_std).replace(0, np.nan)

        sign = ic_mean >= 0
        win = (weekly > 0).mean(axis=0).where(sign, (weekly < 0).mean(axis=0))

        metrics = pd.DataFrame({
            "coverage": cov.reindex(names),
            "nunique": nuniq.reindex(names),
            "ic": ic_mean.reindex(names),
            "ic_std": ic_std.reindex(names),
            "icir": (ic_mean / nw_series).reindex(names),
            "icir_raw": (ic_mean / ic_std).reindex(names),
            "icir_nw": (ic_mean / nw_series).reindex(names),
            "win_rate": win.reindex(names),
            "n_weeks": int(len(weekly)),
        })
        metrics.index.name = "fingerprint"
        if progress:
            print(f"  [快筛] {len(names)} 条完成，周频样本 {len(weekly)} 期")
        return metrics, weekly

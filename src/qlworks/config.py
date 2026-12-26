import os
from datetime import datetime
from pathlib import Path

from qlworks.pipeline_config import (
    A_SHARE_STAMP_DUTY, A_SHARE_COMMISSION, A_SHARE_SLIPPAGE,
)

try:
    from dotenv import load_dotenv
    _p = Path(__file__).resolve().parents[2] / '.env'
    if not hasattr(load_dotenv, '_already_loaded'):
        if _p.exists():
            # override=False：进程环境变量优先于 .env。
            # 目的：多进程并行评测时可用 DUCKDB_PATH / FS_CACHE_DIR 为每个进程指定独立缓存，
            # 避免共用 DuckDB 文件触发独占锁（"File is already open"）。
            load_dotenv(dotenv_path=str(_p), override=False)
        load_dotenv._already_loaded = True
except ImportError:
    pass

PROJECT_ROOT = Path(__file__).resolve().parents[2]

def _resolve_path(env_key, default_val):
    val = os.environ.get(env_key)
    if val:
        p = Path(val)
        return p if p.is_absolute() else (PROJECT_ROOT / p).resolve()
    p_def = Path(default_val)
    return p_def if p_def.is_absolute() else (PROJECT_ROOT / p_def).resolve()

DUCKDB_PATH = _resolve_path('DUCKDB_PATH', './factor_data/cache/quant_cache.duckdb')
QLIB_DATA_DIR = _resolve_path('QLIB_DATA_DIR', 'qlib_data')

CH_HOST = os.environ.get('CH_HOST', '')  # 局域网 ClickHouse 地址，必须由 .env 或环境变量提供；不内置内网默认值，避免把环境特定地址提交进仓库
CH_PORT = int(os.environ.get('CH_PORT', '18123'))
CH_USER = os.environ.get('CH_USER', 'reader')
CH_PASSWORD = os.environ.get('CH_PASSWORD', '')
CH_DATABASE = os.environ.get('CH_DATABASE', 'quant_db')

# ==================== 凭证配置 ====================
# 统一从环境变量 / 项目根 .env 读取，禁止在代码中硬编码密钥
TUSHARE_TOKEN = os.environ.get('TUSHARE_TOKEN', '')

FS_CACHE_DIR = _resolve_path('FS_CACHE_DIR', 'factor_data/cache')
FACTOR_CACHE_DIR = FS_CACHE_DIR / 'factors'

# ==================== 因子仓库配置 ====================
WAREHOUSE_DIR = _resolve_path('WAREHOUSE_DIR', 'factor_data/warehouse')

# ==================== 成果输出目录 ====================
# 成果文件按“类别 → 脚本 → 运行时间”三级收纳：
#   outputs/<category>/<脚本名>/<生成时间>/
# 类别固定为：backtest_results（回测结果） / selection_results（选股结果）
OUTPUTS_DIR = PROJECT_ROOT / "outputs"

CATEGORY_BACKTEST = "backtest_results"
CATEGORY_SELECTION = "selection_results"

# 同一进程内同一脚本只创建一个时间戳目录，保证一次运行的成果集中存放
_RUN_DIR_CACHE: dict = {}


def get_output_dir(category: str, script_name: str) -> Path:
    """
    返回并自动创建本次运行的成果目录 outputs/<类别>/<脚本名>/<生成时间>/。

    入参:
        category: 成果类别，取 CATEGORY_BACKTEST（backtest_results）或 CATEGORY_SELECTION（selection_results）
        script_name: 脚本标识，通常取脚本文件名主干（如 "bt_tree"、"train_linear"）
    返回:
        Path: 带生成时间戳的成果目录，不存在时自动创建
    异常:
        目录创建失败抛出 OSError，由调用方处理
    注意:
        同一进程内同一 (类别, 脚本) 复用首次创建的时间戳目录，避免一次运行散落多个目录
    """
    key = (category, script_name)
    if key in _RUN_DIR_CACHE:
        return _RUN_DIR_CACHE[key]
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = OUTPUTS_DIR / category / script_name / stamp
    out_dir.mkdir(parents=True, exist_ok=True)
    _RUN_DIR_CACHE[key] = out_dir
    return out_dir


def latest_run_dir(category: str, script_name: str) -> Path:
    """
    返回某脚本最近一次运行的成果目录（按时间戳目录名倒序取最新）。

    入参:
        category: 成果类别
        script_name: 脚本标识
    返回:
        Path: 最近一次运行的成果目录；尚无运行记录时返回该脚本父目录（便于下游报错提示）
    注意:
        只读操作，不创建目录
    """
    base = OUTPUTS_DIR / category / script_name
    if base.exists():
        runs = sorted((p for p in base.iterdir() if p.is_dir()), reverse=True)
        if runs:
            return runs[0]
    return base


def output_file(category: str, script_name: str, filename: str) -> Path:
    """
    返回某脚本最近一次运行成果目录下的文件路径（只拼接，不创建目录）。

    入参:
        category: 成果类别
        script_name: 产出该成果的脚本名（如 "train_tree-doubao"）
        filename: 成果文件名（如 "score_tree.csv"）
    返回:
        Path: 成果文件的完整路径
    注意:
        供回测 / live 等下游读取最新一次运行的成果
    """
    return latest_run_dir(category, script_name) / filename

# ==================== 数据规范配置 ====================
FORCE_ADJUSTED_PRICES = os.environ.get('FORCE_ADJUSTED_PRICES', 'true').lower() == 'true'

FINANCIAL_USE_ANNOUNCEMENT_DATE = os.environ.get('FINANCIAL_USE_ANNOUNCEMENT_DATE', 'true').lower() == 'true'

FINANCIAL_DATE_COLUMNS = {
    'ann_date': 'ann_date',
    'end_date': 'end_date',
}

ADJUSTED_PRICE_TYPE = os.environ.get('ADJUSTED_PRICE_TYPE', 'qfq')

# ==================== 交易费率配置 ====================
# 默认值统一派生自 qlworks.pipeline_config 的 A 股原始费率（单一真源），
# 可用 .env 的 STAMP_DUTY/COMMISSION/SLIPPAGE 覆盖；禁止在脚本内重复硬编码。
STAMP_DUTY = float(os.environ.get('STAMP_DUTY', A_SHARE_STAMP_DUTY))    # 印花税（卖出单向）
COMMISSION = float(os.environ.get('COMMISSION', A_SHARE_COMMISSION))    # 券商佣金（双向）
SLIPPAGE = float(os.environ.get('SLIPPAGE', A_SHARE_SLIPPAGE))          # 滑点（单边比例）


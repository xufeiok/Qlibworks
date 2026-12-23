"""qlworks.mining — 因子自动化挖掘（生成 / 试次账本 / 快筛 / 落地桥）。

[模块划分]
    grammar    表达式语法层：AST、白名单、校验、指纹、qlib 编译、本地求值
    ledger     试次账本：SQLite 单表，指纹唯一键，多重检验校正基数
    lite_eval  抽样快筛：常驻面板 + 周频 IC/ICIR，复用既有统计函数
    generator  候选生成：模板枚举（G1）与随机采样（G3 的简化版）
    bridge     落地桥：写因子库 YAML 与 factor-list JSON，接既有 A/B/C 管线
    operator_spec / expression_adapters / stability  阶段 2 算子与后端契约
    gp_search / experiment_ab  阶段 3 可选 GP 与公平离线 A/B

[纪律]
    本包只负责"生成候选 + 粗排"，不写准入结论。因子能否入库，
    仍由 scripts/training/factor_screen.py 的 A/B/C 三关决定，
    写入仓库的唯一通道仍是 evaluation/candidate_pool.py。

[速度要点]
    - 逐日截面 IC 用 (date × instrument) 宽表 + rank 一步向量化，
      结果与 selector.compute_daily_ic_frame 逐位一致（偏差 0.0）。
    - 面板与冗余对照池都落 parquet 缓存，面板键用 panel_seed（与生成种子解耦），
      缓存命中时 prepare 约 1s 且不初始化 qlib。
    - 账本批量写入（record(commit=False) + flush），避免逐行 fsync。
"""

__all__ = [
    "grammar", "ledger", "lite_eval", "generator", "bridge",
    "operator_spec", "expression_adapters", "stability",
    "gp_search", "experiment_ab",
]

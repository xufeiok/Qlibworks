# scripts 根级一次性脚手架归档（2026-12-25）

`scripts/` 根目录清理后只保留按领域划分的子目录（`data` / `mining` / `evaluation` / `training` / `backtest` / `live` / `registry` / `research`）。
本目录收纳原先散在 `scripts/` 根目录的 6 个一次性脚手架，全部是**代码生成/自查残留**，不是链路入口。

| 文件 | 原用途 | 归档理由 |
|---|---|---|
| `build.py` | 打印 `src/qlworks/evaluation` 目录是否存在（仅 3 行） | 调试残留，零引用 |
| `builder.py` | 早期 `sqlitebuilder` 式骨架 + 绝对路径常量 | 零引用，含硬编码绝对路径 |
| `builder_cont.py` | 用 `write_file/patch_file` 往 `src/qlworks/evaluation` 批量写文件 | 会把文件写到硬编码绝对路径，误跑即污染源码 |
| `gen_files.py` | 生成模块文件清单的辅助脚本 | 零引用，一次性 |
| `gen_module.py` | 按模板生成 evaluation 模块 | 零引用，一次性 |
| `gen_store.py` | **旧版 `FactorStore` 类定义的文本副本**（不是可运行脚本） | 极易被误当源码；真实实现在 `src/qlworks/evaluation/factor_store.py` |

同时 `scripts/download_empty_tables.py`（ClickHouse 空表抓取的数据侧工具，19KB，有实际用途）
`git mv` 到 `scripts/data/download_empty_tables.py`，归入数据领域目录，未做内容改动。

全仓检索确认：这 6 个文件除 `docs/` 的两次盘点记录外无任何代码/配置引用，
`git mv` 后 `scripts/` 根目录不再有 `.py` 文件。

需要恢复历史用法时：`git log -- scripts/build.py` 可查到原始内容，或直接从本目录读取。

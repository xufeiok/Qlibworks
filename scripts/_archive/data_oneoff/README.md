# scripts/_archive/data_oneoff 归档说明

本目录存放 `scripts/data` 下的一批**一次性数据巡检脚本**（38 个，2026-12-25 归档）：
命名统一为 `_check_*` / `_diag_*` / `_scan_*` / `_locate*` / `_verify_*` / `_cmp_*` /
`_clean_*` / `_fix_*` / `_precheck_*` / `_probe_*` / `_recompute_*` / `_tail_*` / `_extract_*`。

## 归档依据

1. 文件名以 `_` 开头（仓内 `_*.py` 本就在 `.gitignore` 中，属本地临时脚本，从未入库）。
2. `py / md / yaml / json / toml / txt / ps1 / bat` 全仓文本检索：38 个脚本**逐个零引用**。
3. 归档方式是 `Move-Item`（磁盘移动，未改动文件内容，也未 `git add`——
   因 `_*.py` 被 ignore 且这些脚本可能含本地连接串），所以版本库不新增文件。

需要复现某次数据巡检时，从本目录直接运行即可（脚本内多写有绝对路径 E:\Quant\Qlibworks，
若路径变更需自行调整）。

## 原目录现状

归档后 `scripts/data/` 只保留入库的常规作业脚本（19 个），一次性脚本不再与主流程同层。

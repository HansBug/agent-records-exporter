# AGENTS.md

本仓库用于导出本地 `Codex` 与 `Claude Code` 的记录数据，并统一整理为可分析的 Parquet 数据集。

## 目标

- 保持单命令可运行
- 保持统一 schema 稳定
- 优先保证 `agent_records.parquet` 的向后兼容

## 代码结构

- `src/agent_records_export/engine.py`
  主导出流程、各类记录聚合、Parquet 写出。

- `src/agent_records_export/schemas.py`
  所有 CSV / Parquet 字段定义、类型集合、正则常量。

- `src/agent_records_export/utils.py`
  时间解析、文本提取、session key、history 对齐辅助函数。

- `README.md`
  面向使用者的中文说明。

## 修改约定

- 如果新增字段，优先先改 `schemas.py`
- 如果会影响 Parquet 结构，必须同步更新 `README.md`
- 不要随意删除已有字段；优先新增字段，而不是重命名旧字段
- 对于来源不稳定或无法可靠归属的数据，宁可显式标记为未归属，也不要默默丢弃

## 本地验证

建议至少执行：

```bash
python -m py_compile src/agent_records_export/*.py
python -m agent_records_export --output-dir ./agent_export
```

如果改了统一输出逻辑，建议再检查：

- `agent_export/summary.json`
- `agent_export/agent_records.parquet`

## 发布约定

- 仓库默认面向公开使用
- 优先保持安装方式简单，避免引入不必要依赖
- 新依赖需要同步写入 `pyproject.toml` 与 `requirements.txt`

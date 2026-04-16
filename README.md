# Agent Records Exporter

一个用于导出本地 `Codex` 与 `Claude Code` 会话记录的 Python 工具。

它的目标不是只抽取聊天文本，而是尽可能把可分析的信息统一整理出来，包括：

- `session` 级元信息
- 每一条 `message` 的时间、`role`、`session_id`
- `turn` 级时长与状态
- `tool_call` 请求与结果
- `history` 输入索引
- `log` 底层日志
- `event` 原始事件流展开

最终会生成一个统一格式的单文件 Parquet：

- `agent_records.parquet`

同时也会保留便于人工检查的 CSV / JSON 辅助产物。

## 1. 功能概览

- 同时支持本地 `~/.codex` 与 `~/.claude`
- 使用统一 schema 输出到一个 Parquet 文件
- 用 `agent_type` 区分 `codex` 与 `claude_code`
- 用 `record_type` 区分 `session`、`message`、`turn`、`tool_call`、`history`、`log`、`event`
- 每条消息都带 `session_key`、`session_id`、`role`、`timestamp`
- 对 `history` 与消息做尽量稳健的对齐

## 2. 安装

建议使用虚拟环境：

```bash
cd /path/to/agent-records-exporter
python -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
python -m pip install -e .
```

如果你只想先装依赖，也可以：

```bash
python -m pip install -r requirements.txt
```

安装完成后，可以直接使用命令：

```bash
agent-records-export --help
```

也可以用模块方式运行：

```bash
python -m agent_records_export --help
```

## 3. 用法

最常见的用法：

```bash
agent-records-export \
  --codex-root ~/.codex \
  --claude-root ~/.claude \
  --output-dir ~/agent_export
```

默认参数本身就是：

- `--codex-root ~/.codex`
- `--claude-root ~/.claude`
- `--output-dir ~/agent_export`

所以通常你也可以直接运行：

```bash
agent-records-export
```

## 4. 输出说明

工具会在输出目录下生成：

- `agent_records.parquet`
- `sessions.csv`
- `messages.csv`
- `turns.csv`
- `tool_calls.csv`
- `history.csv`
- `logs.csv`
- `events.csv`
- `events.jsonl`
- `summary.json`

其中最重要的是：

### `agent_records.parquet`

这是统一 long-table，所有记录类型都压到一张表中。

核心字段包括：

- `record_type`
- `record_key`
- `parent_record_key`
- `agent_type`
- `session_key`
- `session_id`
- `role`
- `timestamp_iso`
- `timestamp_unix`
- `record_json`

说明：

- `record_type` 用于区分这一行到底是 `session`、`message`、`turn`、`tool_call`、`history`、`log` 还是 `event`
- `session_key` 统一为 `agent_type:session_id`
- `record_json` 会保留该行对应的结构化原始信息，方便回溯

### `messages.csv`

如果你重点做对话分析，这张表最直接。它会保留：

- `agent_type`
- `session_key`
- `session_id`
- `message_key`
- `role`
- `timestamp_iso`
- `timestamp_unix`
- `source_type`
- `text`
- `text_preview`

## 5. 分析建议

如果你后续要用 DuckDB / pandas / pyarrow 分析，建议优先从 `agent_records.parquet` 入手：

1. 先按 `record_type = 'message'` 过滤消息层
2. 再按 `agent_type` 区分 `codex` 和 `claude_code`
3. 使用 `session_key` 做统一分组
4. 使用 `role`、`timestamp_unix` 做时序分析

## 6. 当前约束

- `Codex` 底层日志里有一部分原生就不带会话 thread id，这类记录会被归到显式的未归属 session，而不是空值
- `Claude Code` 的数据结构和 `Codex` 差异较大，因此某些字段只在部分 `record_type` 上有值
- Parquet 是统一 schema，因此很多列会在不相关记录类型上为空，这是设计使然

## 7. 开发

源码结构：

- `src/agent_records_export/engine.py`：主导出逻辑
- `src/agent_records_export/schemas.py`：统一字段与 schema 常量
- `src/agent_records_export/utils.py`：通用工具函数
- `src/agent_records_export/cli.py`：命令行入口

本地快速验证：

```bash
python -m py_compile src/agent_records_export/*.py
python -m agent_records_export --output-dir ./agent_export
```

#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import sqlite3
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .schemas import (
    EVENT_CSV_FIELDS,
    HISTORY_CSV_FIELDS,
    LOG_CSV_FIELDS,
    MESSAGE_CSV_FIELDS,
    SESSION_CSV_FIELDS,
    SUBMISSION_ID_RE,
    TOOL_CALL_CSV_FIELDS,
    TOOL_NAME_RE,
    TURN_CSV_FIELDS,
    TURN_ID_RE,
    UNIFIED_BOOL_FIELDS,
    UNIFIED_FLOAT_FIELDS,
    UNIFIED_INT_FIELDS,
    UNIFIED_PARQUET_FIELDS,
)
from .utils import (
    extract_claude_message_parts,
    extract_message_text,
    float_delta,
    iso_to_unix,
    json_dumps,
    lcs_pairs,
    make_session_key,
    preview,
    sanitize_csv_value,
    session_id_from_path,
    text_sha256,
    unix_ms_to_iso,
    unix_to_iso,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract analysis-ready Codex and Claude Code session data into a unified schema."
    )
    parser.add_argument(
        "--codex-root",
        default="~/.codex",
        help="Root directory of the local Codex data store. Default: ~/.codex",
    )
    parser.add_argument(
        "--claude-root",
        default="~/.claude",
        help="Root directory of the local Claude Code data store. Default: ~/.claude",
    )
    parser.add_argument(
        "--output-dir",
        default="~/agent_export",
        help="Directory where extracted CSV/JSON files will be written. Default: ~/agent_export",
    )
    return parser.parse_args()


def make_session_record(agent_type: str, session_id: str) -> dict[str, Any]:
    return {
        "agent_type": agent_type,
        "session_key": make_session_key(agent_type, session_id),
        "session_id": session_id,
        "rollout_path": None,
        "rollout_file_exists": False,
        "source": None,
        "model_provider": None,
        "model": None,
        "reasoning_effort": None,
        "cwd": None,
        "title": None,
        "first_user_message": None,
        "created_at_unix": None,
        "created_at_iso": None,
        "updated_at_unix": None,
        "updated_at_iso": None,
        "archived": None,
        "archived_at_unix": None,
        "archived_at_iso": None,
        "tokens_used": None,
        "approval_mode": None,
        "sandbox_policy": None,
        "cli_version": None,
        "git_sha": None,
        "git_branch": None,
        "git_origin_url": None,
        "agent_nickname": None,
        "agent_role": None,
        "memory_mode": None,
        "session_meta_timestamp_iso": None,
        "session_meta_timestamp_unix": None,
        "session_started_iso": None,
        "session_started_unix": None,
        "originator": None,
        "base_instructions_chars": None,
        "base_instructions_sha256": None,
        "env_current_date": None,
        "env_timezone": None,
        "env_approval_policy": None,
        "turn_context_model": None,
        "turn_context_effort": None,
        "raw_event_count": 0,
        "user_message_count": 0,
        "assistant_message_count": 0,
        "assistant_commentary_count": 0,
        "assistant_final_answer_count": 0,
        "turn_count": 0,
        "completed_turn_count": 0,
        "aborted_turn_count": 0,
        "incomplete_turn_count": 0,
        "tool_call_count": 0,
        "exec_command_count": 0,
        "web_search_count": 0,
        "patch_apply_count": 0,
        "view_image_count": 0,
        "history_entry_count": 0,
        "history_aligned_user_count": 0,
        "history_count_delta": 0,
        "history_exact_text_match_count": 0,
        "history_mismatch_count": 0,
        "low_level_log_count": 0,
        "low_level_log_first_ts_iso": None,
        "low_level_log_last_ts_iso": None,
        "first_event_ts_iso": None,
        "first_event_ts_unix": None,
        "last_event_ts_iso": None,
        "last_event_ts_unix": None,
        "duration_seconds": None,
        "issue_count": 0,
        "issues_json": None,
        "_issues": [],
        "_next_turn_index": 0,
        "_next_message_seq": 0,
        "_next_tool_seq": 0,
        "_current_turn_id": None,
        "_last_turn_id": None,
        "_user_message_indices": [],
    }


def ensure_session(sessions: dict[str, dict[str, Any]], agent_type: str, session_id: str) -> dict[str, Any]:
    session_key = make_session_key(agent_type, session_id)
    record = sessions.get(session_key)
    if record is None:
        record = make_session_record(agent_type, session_id)
        sessions[session_key] = record
    return record


def add_issue(record: dict[str, Any], message: str) -> None:
    issues: list[str] = record["_issues"]
    if message not in issues:
        issues.append(message)


def ensure_turn(
    session: dict[str, Any],
    turns: dict[tuple[str, str], dict[str, Any]],
    turn_id: str,
) -> dict[str, Any]:
    key = (session["session_key"], turn_id)
    turn = turns.get(key)
    if turn is None:
        session["_next_turn_index"] += 1
        turn = {
            "agent_type": session["agent_type"],
            "session_key": session["session_key"],
            "session_id": session["session_id"],
            "turn_id": turn_id,
            "turn_index": session["_next_turn_index"],
            "started_timestamp_iso": None,
            "started_timestamp_unix": None,
            "completed_timestamp_iso": None,
            "completed_timestamp_unix": None,
            "duration_seconds": None,
            "status": "open",
            "abort_reason": None,
            "start_line_no": None,
            "complete_line_no": None,
            "user_message_count": 0,
            "assistant_message_count": 0,
            "commentary_message_count": 0,
            "final_answer_message_count": 0,
            "tool_call_count": 0,
            "exec_command_count": 0,
            "web_search_count": 0,
            "patch_apply_count": 0,
            "view_image_count": 0,
            "last_agent_message_preview": None,
        }
        turns[key] = turn
    return turn


def ensure_tool_call(
    tool_calls: dict[tuple[str, str], dict[str, Any]],
    session: dict[str, Any],
    key_suffix: str,
) -> dict[str, Any]:
    key = (session["session_key"], key_suffix)
    call = tool_calls.get(key)
    if call is None:
        session["_next_tool_seq"] += 1
        call = {
            "_key": key_suffix,
            "agent_type": session["agent_type"],
            "session_key": session["session_key"],
            "session_id": session["session_id"],
            "turn_id": None,
            "turn_index": None,
            "seq_in_session": session["_next_tool_seq"],
            "call_id": None,
            "tool_name": None,
            "request_kind": None,
            "request_timestamp_iso": None,
            "request_timestamp_unix": None,
            "request_line_no": None,
            "arguments_json": None,
            "input_text": None,
            "action_json": None,
            "query": None,
            "path": None,
            "status": None,
            "success": None,
            "output_timestamp_iso": None,
            "output_timestamp_unix": None,
            "output_line_no": None,
            "output_text_len": None,
            "output_preview": None,
            "end_event_type": None,
            "end_timestamp_iso": None,
            "end_timestamp_unix": None,
            "end_line_no": None,
            "duration_seconds": None,
            "exit_code": None,
            "cwd": None,
            "command_json": None,
            "parsed_cmd_json": None,
            "stdout_len": None,
            "stderr_len": None,
            "aggregated_output_len": None,
            "changes_count": None,
        }
        tool_calls[key] = call
    return call


def assign_turn_context(
    session: dict[str, Any],
    turns: dict[tuple[str, str], dict[str, Any]],
) -> tuple[str | None, int | None]:
    turn_id = session.get("_current_turn_id") or session.get("_last_turn_id")
    if turn_id is None:
        return None, None
    turn = turns.get((session["session_key"], turn_id))
    if turn is None:
        return turn_id, None
    return turn_id, turn.get("turn_index")


def finalize_tool_stats(
    sessions: dict[str, dict[str, Any]],
    turns: dict[tuple[str, str], dict[str, Any]],
    tool_calls: dict[tuple[str, str], dict[str, Any]],
) -> None:
    for call in tool_calls.values():
        session = sessions[call["session_key"]]
        session["tool_call_count"] += 1
        tool_name = call.get("tool_name")
        if tool_name == "exec_command":
            session["exec_command_count"] += 1
        elif tool_name == "apply_patch":
            session["patch_apply_count"] += 1
        elif tool_name == "view_image":
            session["view_image_count"] += 1
        elif tool_name == "web_search":
            session["web_search_count"] += 1
        turn_id = call.get("turn_id")
        if not turn_id:
            continue
        turn = turns.get((call["session_key"], turn_id))
        if turn is None:
            continue
        turn["tool_call_count"] += 1
        if tool_name == "exec_command":
            turn["exec_command_count"] += 1
        elif tool_name == "apply_patch":
            turn["patch_apply_count"] += 1
        elif tool_name == "view_image":
            turn["view_image_count"] += 1
        elif tool_name == "web_search":
            turn["web_search_count"] += 1


def write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=fieldnames,
            extrasaction="ignore",
            quoting=csv.QUOTE_ALL,
            escapechar="\\",
        )
        writer.writeheader()
        for row in rows:
            writer.writerow({field: sanitize_csv_value(row.get(field)) for field in fieldnames})


def open_event_outputs(out_dir: Path, append: bool = False):
    event_csv_path = out_dir / "events.csv"
    event_jsonl_path = out_dir / "events.jsonl"
    csv_exists = event_csv_path.exists() and event_csv_path.stat().st_size > 0
    mode = "a" if append else "w"
    event_csv_fh = event_csv_path.open(mode, encoding="utf-8", newline="")
    events_jsonl_fh = event_jsonl_path.open(mode, encoding="utf-8")
    event_writer = csv.DictWriter(
        event_csv_fh,
        fieldnames=EVENT_CSV_FIELDS,
        extrasaction="ignore",
        quoting=csv.QUOTE_ALL,
        escapechar="\\",
    )
    if not append or not csv_exists:
        event_writer.writeheader()
    return event_csv_fh, events_jsonl_fh, event_writer


def make_unified_record(
    record_type: str,
    row: dict[str, Any],
    record_key: str,
    parent_record_key: str | None = None,
    record_json: str | None = None,
) -> dict[str, Any]:
    unified = {field: None for field in UNIFIED_PARQUET_FIELDS}
    unified["record_type"] = record_type
    unified["record_key"] = record_key
    unified["parent_record_key"] = parent_record_key
    unified["record_json"] = record_json if record_json is not None else json_dumps(row)
    for key, value in row.items():
        if key in unified:
            unified[key] = value
    return unified


def build_unified_records(
    session_rows: list[dict[str, Any]],
    message_rows: list[dict[str, Any]],
    turn_rows: list[dict[str, Any]],
    tool_rows: list[dict[str, Any]],
    history_rows: list[dict[str, Any]],
    log_rows: list[dict[str, Any]],
    events_jsonl_path: Path,
) -> list[dict[str, Any]]:
    unified_rows: list[dict[str, Any]] = []

    for row in session_rows:
        unified_rows.append(
            make_unified_record(
                "session",
                row,
                record_key=row["session_key"],
            )
        )

    for row in message_rows:
        unified_rows.append(
            make_unified_record(
                "message",
                row,
                record_key=row["message_key"],
                parent_record_key=row.get("parent_uuid") or row.get("turn_id"),
            )
        )

    for row in turn_rows:
        unified_rows.append(
            make_unified_record(
                "turn",
                row,
                record_key=f'{row["session_key"]}:turn:{row["turn_id"]}',
            )
        )

    for row in tool_rows:
        tool_key = row.get("call_id") or f'seq:{row.get("seq_in_session")}'
        unified_rows.append(
            make_unified_record(
                "tool_call",
                row,
                record_key=f'{row["session_key"]}:tool:{tool_key}',
                parent_record_key=row.get("turn_id"),
            )
        )

    for row in history_rows:
        unified_rows.append(
            make_unified_record(
                "history",
                row,
                record_key=f'{row["session_key"]}:history:{row["history_seq"]}',
            )
        )

    for row in log_rows:
        unified_rows.append(
            make_unified_record(
                "log",
                row,
                record_key=f'{row["session_key"] or row["agent_type"]}:log:{row["id"]}',
                parent_record_key=row.get("turn_id"),
            )
        )

    with events_jsonl_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            raw_event = obj.pop("raw_event", None)
            event_uuid = obj.get("event_uuid")
            session_key = obj.get("session_key") or obj.get("agent_type")
            line_no = obj.get("line_no")
            event_key = event_uuid or f"{session_key}:event:{line_no}"
            unified_rows.append(
                make_unified_record(
                    "event",
                    obj,
                    record_key=event_key,
                    parent_record_key=obj.get("parent_uuid") or obj.get("turn_id"),
                    record_json=json.dumps(raw_event, ensure_ascii=False) if raw_event is not None else json_dumps(obj),
                )
            )

    return unified_rows


def write_unified_parquet(path: Path, rows: list[dict[str, Any]]) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    sanitized_rows = []
    for row in rows:
        sanitized_row = {}
        for field in UNIFIED_PARQUET_FIELDS:
            value = row.get(field)
            if value is not None:
                if field in UNIFIED_BOOL_FIELDS:
                    if isinstance(value, str):
                        lower = value.strip().lower()
                        if lower in {"true", "1", "yes"}:
                            value = True
                        elif lower in {"false", "0", "no"}:
                            value = False
                        else:
                            value = None
                    else:
                        value = bool(value)
                elif field in UNIFIED_INT_FIELDS:
                    if value == "":
                        value = None
                    else:
                        value = int(value)
                elif field in UNIFIED_FLOAT_FIELDS:
                    if value == "":
                        value = None
                    else:
                        value = float(value)
                elif isinstance(value, str):
                    value = sanitize_csv_value(value)
                else:
                    value = str(value)
            sanitized_row[field] = value
        sanitized_rows.append(sanitized_row)

    schema_fields = []
    for field in UNIFIED_PARQUET_FIELDS:
        if field in UNIFIED_BOOL_FIELDS:
            field_type = pa.bool_()
        elif field in UNIFIED_INT_FIELDS:
            field_type = pa.int64()
        elif field in UNIFIED_FLOAT_FIELDS:
            field_type = pa.float64()
        else:
            field_type = pa.string()
        schema_fields.append((field, field_type))

    table = pa.Table.from_pylist(sanitized_rows, schema=pa.schema(schema_fields))
    pq.write_table(table, path, compression="zstd")


def load_state_threads(
    codex_root: Path,
    sessions: dict[str, dict[str, Any]],
    summary: dict[str, Any],
) -> None:
    db_path = codex_root / "state_5.sqlite"
    if not db_path.exists():
        summary["state_db_missing"] = True
        return
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute("SELECT * FROM threads").fetchall()
    finally:
        conn.close()
    summary["state_thread_rows"] = len(rows)
    for row in rows:
        data = dict(row)
        session_id = data["id"]
        session = ensure_session(sessions, "codex", session_id)
        session.update(
            {
                "rollout_path": data.get("rollout_path") or session.get("rollout_path"),
                "rollout_file_exists": bool(data.get("rollout_path")),
                "source": data.get("source") or session.get("source"),
                "model_provider": data.get("model_provider") or session.get("model_provider"),
                "model": data.get("model") or session.get("model"),
                "reasoning_effort": data.get("reasoning_effort") or session.get("reasoning_effort"),
                "cwd": data.get("cwd") or session.get("cwd"),
                "title": data.get("title") or session.get("title"),
                "first_user_message": data.get("first_user_message") or session.get("first_user_message"),
                "created_at_unix": data.get("created_at"),
                "created_at_iso": unix_to_iso(data.get("created_at")),
                "updated_at_unix": data.get("updated_at"),
                "updated_at_iso": unix_to_iso(data.get("updated_at")),
                "archived": data.get("archived"),
                "archived_at_unix": data.get("archived_at"),
                "archived_at_iso": unix_to_iso(data.get("archived_at")),
                "tokens_used": data.get("tokens_used"),
                "approval_mode": data.get("approval_mode") or session.get("approval_mode"),
                "sandbox_policy": data.get("sandbox_policy") or session.get("sandbox_policy"),
                "cli_version": data.get("cli_version") or session.get("cli_version"),
                "git_sha": data.get("git_sha") or session.get("git_sha"),
                "git_branch": data.get("git_branch") or session.get("git_branch"),
                "git_origin_url": data.get("git_origin_url") or session.get("git_origin_url"),
                "agent_nickname": data.get("agent_nickname") or session.get("agent_nickname"),
                "agent_role": data.get("agent_role") or session.get("agent_role"),
                "memory_mode": data.get("memory_mode") or session.get("memory_mode"),
            }
        )


def load_codex_history(
    codex_root: Path,
    sessions: dict[str, dict[str, Any]],
    summary: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, list[dict[str, Any]]]]:
    path = codex_root / "history.jsonl"
    rows: list[dict[str, Any]] = []
    by_session: dict[str, list[dict[str, Any]]] = defaultdict(list)
    if not path.exists():
        summary["history_missing"] = True
        return rows, by_session
    parse_errors = 0
    with path.open("r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                parse_errors += 1
                continue
            session_id = obj.get("session_id")
            if not isinstance(session_id, str):
                parse_errors += 1
                continue
            session = ensure_session(sessions, "codex", session_id)
            session["history_entry_count"] += 1
            history_seq = session["history_entry_count"]
            ts = obj.get("ts")
            text = obj.get("text")
            row = {
                "agent_type": "codex",
                "session_key": session["session_key"],
                "session_id": session_id,
                "history_seq": history_seq,
                "line_no": line_no,
                "timestamp_unix": ts,
                "timestamp_iso": unix_to_iso(ts),
                "text": text,
                "text_preview": preview(text),
                "text_len": len(text) if isinstance(text, str) else None,
                "text_sha256": text_sha256(text) if isinstance(text, str) else None,
            }
            rows.append(row)
            by_session[session["session_key"]].append(row)
    summary["history_rows"] = len(rows)
    summary["history_parse_errors"] = parse_errors
    return rows, by_session


def write_event(
    event_writer: csv.DictWriter,
    events_jsonl_fh,
    session: dict[str, Any],
    session_file: Path,
    line_no: int,
    obj: dict[str, Any],
) -> None:
    message = extract_message_text(obj)
    if session["agent_type"] == "codex":
        payload = obj.get("payload")
        payload = payload if isinstance(payload, dict) else {}
        payload_type = payload.get("type")
        turn_id = payload.get("turn_id")
        call_id = payload.get("call_id")
        role = payload.get("role")
        phase = payload.get("phase")
        name = payload.get("name")
        status = payload.get("status")
        query = payload.get("query")
        path = payload.get("path")
        success = payload.get("success")
        exit_code = payload.get("exit_code")
    else:
        payload = obj.get("message") if isinstance(obj.get("message"), dict) else {}
        payload_type = obj.get("subtype") or obj.get("type")
        turn_id = obj.get("promptId")
        call_id = obj.get("toolUseID") or obj.get("tool_use_id")
        role = payload.get("role") if isinstance(payload, dict) else None
        phase = None
        attachment = obj.get("attachment")
        attachment_type = attachment.get("type") if isinstance(attachment, dict) else None
        name = attachment_type or obj.get("operation")
        status = obj.get("level")
        query = None
        path = None
        success = None
        exit_code = None
    row = {
        "agent_type": session["agent_type"],
        "session_key": session["session_key"],
        "session_id": session["session_id"],
        "event_uuid": obj.get("uuid"),
        "parent_uuid": obj.get("parentUuid"),
        "session_file": str(session_file),
        "line_no": line_no,
        "timestamp_iso": obj.get("timestamp"),
        "timestamp_unix": iso_to_unix(obj.get("timestamp")),
        "top_level_type": obj.get("type"),
        "payload_type": payload_type,
        "turn_id": turn_id,
        "call_id": call_id,
        "role": role,
        "phase": phase,
        "name": name,
        "status": status,
        "message_preview": preview(message),
        "message_len": len(message) if isinstance(message, str) else None,
        "query": query,
        "path": path,
        "success": success,
        "exit_code": exit_code,
    }
    event_writer.writerow({field: sanitize_csv_value(row.get(field)) for field in EVENT_CSV_FIELDS})
    events_jsonl_fh.write(
        json.dumps(
            {
                **row,
                "raw_event": obj,
            },
            ensure_ascii=False,
        )
        + "\n"
    )


def process_codex_session_files(
    codex_root: Path,
    sessions: dict[str, dict[str, Any]],
    messages: list[dict[str, Any]],
    turns: dict[tuple[str, str], dict[str, Any]],
    tool_calls: dict[tuple[str, str], dict[str, Any]],
    summary: dict[str, Any],
    out_dir: Path,
) -> None:
    sessions_root = codex_root / "sessions"
    session_files = sorted(sessions_root.rglob("*.jsonl"))
    summary["session_file_count"] = len(session_files)
    payload_type_counts: Counter[str] = Counter()
    top_level_type_counts: Counter[str] = Counter()

    event_csv_fh, events_jsonl_fh, event_writer = open_event_outputs(out_dir, append=False)
    try:
        for session_file in session_files:
            session_id = session_id_from_path(session_file)
            if session_id is None:
                summary.setdefault("session_file_name_parse_errors", []).append(str(session_file))
                continue
            session = ensure_session(sessions, "codex", session_id)
            session["rollout_path"] = str(session_file)
            session["rollout_file_exists"] = True
            role_seq = Counter()
            pending_web_search: list[str] = []

            with session_file.open("r", encoding="utf-8") as fh:
                for line_no, line in enumerate(fh, start=1):
                    line = line.rstrip("\n")
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                    except json.JSONDecodeError as exc:
                        add_issue(session, f"json_decode_error:{session_file}:{line_no}:{exc.msg}")
                        continue

                    top_level_type = obj.get("type")
                    payload = obj.get("payload")
                    payload = payload if isinstance(payload, dict) else {}
                    payload_type = payload.get("type")
                    top_level_type_counts[top_level_type] += 1
                    if payload_type:
                        payload_type_counts[payload_type] += 1

                    session["raw_event_count"] += 1
                    ts_iso = obj.get("timestamp")
                    ts_unix = iso_to_unix(ts_iso)
                    if session["first_event_ts_unix"] is None or (
                        ts_unix is not None and ts_unix < session["first_event_ts_unix"]
                    ):
                        session["first_event_ts_unix"] = ts_unix
                        session["first_event_ts_iso"] = ts_iso
                    if session["last_event_ts_unix"] is None or (
                        ts_unix is not None and ts_unix >= session["last_event_ts_unix"]
                    ):
                        session["last_event_ts_unix"] = ts_unix
                        session["last_event_ts_iso"] = ts_iso
                    if session["created_at_unix"] is None and ts_unix is not None:
                        session["created_at_unix"] = int(ts_unix)
                        session["created_at_iso"] = unix_to_iso(int(ts_unix))
                    if ts_unix is not None:
                        session["updated_at_unix"] = int(ts_unix)
                        session["updated_at_iso"] = unix_to_iso(int(ts_unix))

                    if top_level_type == "session_meta":
                        meta_id = payload.get("id")
                        if isinstance(meta_id, str) and meta_id != session_id:
                            add_issue(session, f"session_meta_id_mismatch:{meta_id}")
                        session["session_meta_timestamp_iso"] = ts_iso
                        session["session_meta_timestamp_unix"] = ts_unix
                        payload_started = payload.get("timestamp")
                        session["session_started_iso"] = payload_started or session.get("session_started_iso")
                        session["session_started_unix"] = iso_to_unix(payload_started)
                        session["cwd"] = payload.get("cwd") or session.get("cwd")
                        session["originator"] = payload.get("originator") or session.get("originator")
                        session["cli_version"] = payload.get("cli_version") or session.get("cli_version")
                        session["source"] = payload.get("source") or session.get("source")
                        session["model_provider"] = payload.get("model_provider") or session.get("model_provider")
                        base_instructions = payload.get("base_instructions")
                        if isinstance(base_instructions, dict):
                            text = base_instructions.get("text")
                            if isinstance(text, str):
                                session["base_instructions_chars"] = len(text)
                                session["base_instructions_sha256"] = text_sha256(text)

                    elif top_level_type == "turn_context":
                        session["env_current_date"] = payload.get("current_date") or session.get("env_current_date")
                        session["env_timezone"] = payload.get("timezone") or session.get("env_timezone")
                        session["env_approval_policy"] = payload.get("approval_policy") or session.get(
                            "env_approval_policy"
                        )
                        session["turn_context_model"] = payload.get("model") or session.get("turn_context_model")
                        session["turn_context_effort"] = payload.get("effort") or session.get("turn_context_effort")
                        session["approval_mode"] = payload.get("approval_policy") or session.get("approval_mode")
                        sandbox_policy = payload.get("sandbox_policy")
                        if sandbox_policy is not None:
                            session["sandbox_policy"] = json_dumps(sandbox_policy)
                        session["cwd"] = payload.get("cwd") or session.get("cwd")

                    elif top_level_type == "event_msg":
                        if payload_type == "task_started":
                            prior_turn_id = session.get("_current_turn_id")
                            if prior_turn_id and prior_turn_id != payload.get("turn_id"):
                                prior_turn = turns.get((session["session_key"], prior_turn_id))
                                if prior_turn and prior_turn["status"] == "open":
                                    prior_turn["status"] = "superseded_by_new_task"
                            turn_id = payload.get("turn_id")
                            if isinstance(turn_id, str):
                                turn = ensure_turn(session, turns, turn_id)
                                turn["started_timestamp_iso"] = turn["started_timestamp_iso"] or ts_iso
                                turn["started_timestamp_unix"] = turn["started_timestamp_unix"] or ts_unix
                                turn["start_line_no"] = turn["start_line_no"] or line_no
                                session["_current_turn_id"] = turn_id
                                session["_last_turn_id"] = turn_id

                        elif payload_type == "task_complete":
                            turn_id = payload.get("turn_id") or session.get("_current_turn_id")
                            if isinstance(turn_id, str):
                                turn = ensure_turn(session, turns, turn_id)
                                turn["completed_timestamp_iso"] = ts_iso
                                turn["completed_timestamp_unix"] = ts_unix
                                turn["complete_line_no"] = line_no
                                turn["status"] = "completed"
                                turn["duration_seconds"] = float_delta(
                                    turn["completed_timestamp_unix"], turn["started_timestamp_unix"]
                                )
                                turn["last_agent_message_preview"] = preview(payload.get("last_agent_message"))
                                if session.get("_current_turn_id") == turn_id:
                                    session["_current_turn_id"] = None
                                session["_last_turn_id"] = turn_id

                        elif payload_type == "turn_aborted":
                            turn_id = payload.get("turn_id") or session.get("_current_turn_id")
                            if isinstance(turn_id, str):
                                turn = ensure_turn(session, turns, turn_id)
                                turn["status"] = "aborted"
                                turn["abort_reason"] = payload.get("reason")
                                turn["completed_timestamp_iso"] = turn["completed_timestamp_iso"] or ts_iso
                                turn["completed_timestamp_unix"] = turn["completed_timestamp_unix"] or ts_unix
                                turn["duration_seconds"] = float_delta(
                                    turn["completed_timestamp_unix"], turn["started_timestamp_unix"]
                                )
                                if session.get("_current_turn_id") == turn_id:
                                    session["_current_turn_id"] = None

                        elif payload_type == "user_message":
                            turn_id, turn_index = assign_turn_context(session, turns)
                            role_seq["user"] += 1
                            text = payload.get("message")
                            message = {
                                "agent_type": "codex",
                                "session_key": session["session_key"],
                                "session_id": session_id,
                                "message_key": f'{session["session_key"]}:line:{line_no}',
                                "message_uuid": None,
                                "parent_uuid": None,
                                "session_file": str(session_file),
                                "seq_in_session": session["_next_message_seq"] + 1,
                                "seq_for_role": role_seq["user"],
                                "turn_id": turn_id,
                                "turn_index": turn_index,
                                "role": "user",
                                "phase": None,
                                "timestamp_iso": ts_iso,
                                "timestamp_unix": ts_unix,
                                "line_no": line_no,
                                "source_type": "event_msg.user_message",
                                "is_meta": None,
                                "content_types_json": json_dumps(["text"]),
                                "structured_content_json": None,
                                "text": text,
                                "text_preview": preview(text),
                                "text_len": len(text) if isinstance(text, str) else None,
                                "text_sha256": text_sha256(text) if isinstance(text, str) else None,
                                "images_count": len(payload.get("images", [])) if isinstance(payload.get("images"), list) else None,
                                "local_images_count": len(payload.get("local_images", []))
                                if isinstance(payload.get("local_images"), list)
                                else None,
                                "text_elements_count": len(payload.get("text_elements", []))
                                if isinstance(payload.get("text_elements"), list)
                                else None,
                                "memory_citation_json": None,
                                "history_seq": None,
                                "history_line_no": None,
                                "history_timestamp_iso": None,
                                "history_timestamp_unix": None,
                                "history_timestamp_diff_seconds": None,
                                "history_text_equal": None,
                            }
                            session["_next_message_seq"] += 1
                            message["seq_in_session"] = session["_next_message_seq"]
                            messages.append(message)
                            session["_user_message_indices"].append(len(messages) - 1)
                            session["user_message_count"] += 1
                            if turn_id:
                                turn = ensure_turn(session, turns, turn_id)
                                turn["user_message_count"] += 1

                        elif payload_type == "agent_message":
                            turn_id, turn_index = assign_turn_context(session, turns)
                            role_seq["assistant"] += 1
                            text = payload.get("message")
                            phase = payload.get("phase")
                            message = {
                                "agent_type": "codex",
                                "session_key": session["session_key"],
                                "session_id": session_id,
                                "message_key": f'{session["session_key"]}:line:{line_no}',
                                "message_uuid": None,
                                "parent_uuid": None,
                                "session_file": str(session_file),
                                "seq_in_session": session["_next_message_seq"] + 1,
                                "seq_for_role": role_seq["assistant"],
                                "turn_id": turn_id,
                                "turn_index": turn_index,
                                "role": "assistant",
                                "phase": phase,
                                "timestamp_iso": ts_iso,
                                "timestamp_unix": ts_unix,
                                "line_no": line_no,
                                "source_type": "event_msg.agent_message",
                                "is_meta": None,
                                "content_types_json": json_dumps(["text"]),
                                "structured_content_json": None,
                                "text": text,
                                "text_preview": preview(text),
                                "text_len": len(text) if isinstance(text, str) else None,
                                "text_sha256": text_sha256(text) if isinstance(text, str) else None,
                                "images_count": None,
                                "local_images_count": None,
                                "text_elements_count": None,
                                "memory_citation_json": json_dumps(payload.get("memory_citation")),
                                "history_seq": None,
                                "history_line_no": None,
                                "history_timestamp_iso": None,
                                "history_timestamp_unix": None,
                                "history_timestamp_diff_seconds": None,
                                "history_text_equal": None,
                            }
                            session["_next_message_seq"] += 1
                            message["seq_in_session"] = session["_next_message_seq"]
                            messages.append(message)
                            session["assistant_message_count"] += 1
                            if phase == "commentary":
                                session["assistant_commentary_count"] += 1
                            elif phase == "final_answer":
                                session["assistant_final_answer_count"] += 1
                            if turn_id:
                                turn = ensure_turn(session, turns, turn_id)
                                turn["assistant_message_count"] += 1
                                if phase == "commentary":
                                    turn["commentary_message_count"] += 1
                                elif phase == "final_answer":
                                    turn["final_answer_message_count"] += 1
                                turn["last_agent_message_preview"] = preview(text)

                        elif payload_type in {"exec_command_end", "patch_apply_end", "web_search_end", "view_image_tool_call"}:
                            call_id = payload.get("call_id")
                            if isinstance(call_id, str):
                                call = ensure_tool_call(tool_calls, session, call_id)
                                call["call_id"] = call_id
                                if call["turn_id"] is None:
                                    turn_id, turn_index = assign_turn_context(session, turns)
                                    call["turn_id"] = turn_id
                                    call["turn_index"] = turn_index
                                if payload_type == "exec_command_end":
                                    call["tool_name"] = call["tool_name"] or "exec_command"
                                    call["end_event_type"] = payload_type
                                    call["end_timestamp_iso"] = ts_iso
                                    call["end_timestamp_unix"] = ts_unix
                                    call["end_line_no"] = line_no
                                    call["status"] = payload.get("status") or call.get("status")
                                    call["exit_code"] = payload.get("exit_code")
                                    duration = payload.get("duration")
                                    if isinstance(duration, dict):
                                        call["duration_seconds"] = float(duration.get("secs", 0)) + float(
                                            duration.get("nanos", 0)
                                        ) / 1_000_000_000
                                    call["cwd"] = payload.get("cwd")
                                    call["command_json"] = json_dumps(payload.get("command"))
                                    call["parsed_cmd_json"] = json_dumps(payload.get("parsed_cmd"))
                                    stdout = payload.get("stdout")
                                    stderr = payload.get("stderr")
                                    aggregated = payload.get("aggregated_output")
                                    call["stdout_len"] = len(stdout) if isinstance(stdout, str) else None
                                    call["stderr_len"] = len(stderr) if isinstance(stderr, str) else None
                                    call["aggregated_output_len"] = len(aggregated) if isinstance(aggregated, str) else None
                                    call["success"] = payload.get("exit_code") == 0
                                elif payload_type == "patch_apply_end":
                                    call["tool_name"] = call["tool_name"] or "apply_patch"
                                    call["end_event_type"] = payload_type
                                    call["end_timestamp_iso"] = ts_iso
                                    call["end_timestamp_unix"] = ts_unix
                                    call["end_line_no"] = line_no
                                    call["status"] = "completed"
                                    call["success"] = payload.get("success")
                                    changes = payload.get("changes")
                                    call["changes_count"] = len(changes) if isinstance(changes, dict) else None
                                    stdout = payload.get("stdout")
                                    stderr = payload.get("stderr")
                                    call["stdout_len"] = len(stdout) if isinstance(stdout, str) else None
                                    call["stderr_len"] = len(stderr) if isinstance(stderr, str) else None
                                elif payload_type == "web_search_end":
                                    matched_key = None
                                    for candidate_key in reversed(pending_web_search):
                                        candidate = tool_calls.get((session["session_key"], candidate_key))
                                        if candidate and candidate.get("call_id") is None:
                                            matched_key = candidate_key
                                            break
                                    if matched_key is not None and matched_key != call_id:
                                        candidate = tool_calls.pop((session["session_key"], matched_key))
                                        candidate["_key"] = call_id
                                        tool_calls[(session["session_key"], call_id)] = candidate
                                        call = candidate
                                        call["call_id"] = call_id
                                    call["tool_name"] = call["tool_name"] or "web_search"
                                    call["end_event_type"] = payload_type
                                    call["end_timestamp_iso"] = ts_iso
                                    call["end_timestamp_unix"] = ts_unix
                                    call["end_line_no"] = line_no
                                    call["query"] = payload.get("query") or call.get("query")
                                    call["action_json"] = json_dumps(payload.get("action")) or call.get("action_json")
                                    call["status"] = call.get("status") or "completed"
                                elif payload_type == "view_image_tool_call":
                                    call["tool_name"] = call["tool_name"] or "view_image"
                                    call["request_kind"] = call.get("request_kind") or "event_msg.view_image_tool_call"
                                    call["request_timestamp_iso"] = call.get("request_timestamp_iso") or ts_iso
                                    call["request_timestamp_unix"] = call.get("request_timestamp_unix") or ts_unix
                                    call["request_line_no"] = call.get("request_line_no") or line_no
                                    call["path"] = payload.get("path") or call.get("path")

                    elif top_level_type == "response_item":
                        if payload_type == "function_call":
                            call_id = payload.get("call_id")
                            if isinstance(call_id, str):
                                call = ensure_tool_call(tool_calls, session, call_id)
                                call["call_id"] = call_id
                                call["tool_name"] = payload.get("name") or call.get("tool_name")
                                call["request_kind"] = "response_item.function_call"
                                call["request_timestamp_iso"] = call.get("request_timestamp_iso") or ts_iso
                                call["request_timestamp_unix"] = call.get("request_timestamp_unix") or ts_unix
                                call["request_line_no"] = call.get("request_line_no") or line_no
                                call["arguments_json"] = payload.get("arguments") or call.get("arguments_json")
                                if call["turn_id"] is None:
                                    turn_id, turn_index = assign_turn_context(session, turns)
                                    call["turn_id"] = turn_id
                                    call["turn_index"] = turn_index

                        elif payload_type == "custom_tool_call":
                            call_id = payload.get("call_id")
                            if isinstance(call_id, str):
                                call = ensure_tool_call(tool_calls, session, call_id)
                                call["call_id"] = call_id
                                call["tool_name"] = payload.get("name") or call.get("tool_name")
                                call["request_kind"] = "response_item.custom_tool_call"
                                call["request_timestamp_iso"] = call.get("request_timestamp_iso") or ts_iso
                                call["request_timestamp_unix"] = call.get("request_timestamp_unix") or ts_unix
                                call["request_line_no"] = call.get("request_line_no") or line_no
                                call["input_text"] = payload.get("input") or call.get("input_text")
                                call["status"] = payload.get("status") or call.get("status")
                                if call["turn_id"] is None:
                                    turn_id, turn_index = assign_turn_context(session, turns)
                                    call["turn_id"] = turn_id
                                    call["turn_index"] = turn_index

                        elif payload_type == "function_call_output":
                            call_id = payload.get("call_id")
                            if isinstance(call_id, str):
                                call = ensure_tool_call(tool_calls, session, call_id)
                                call["call_id"] = call_id
                                call["output_timestamp_iso"] = ts_iso
                                call["output_timestamp_unix"] = ts_unix
                                call["output_line_no"] = line_no
                                output = payload.get("output")
                                call["output_text_len"] = len(output) if isinstance(output, str) else None
                                call["output_preview"] = preview(output)

                        elif payload_type == "custom_tool_call_output":
                            call_id = payload.get("call_id")
                            if isinstance(call_id, str):
                                call = ensure_tool_call(tool_calls, session, call_id)
                                call["call_id"] = call_id
                                call["output_timestamp_iso"] = ts_iso
                                call["output_timestamp_unix"] = ts_unix
                                call["output_line_no"] = line_no
                                output = payload.get("output")
                                call["output_text_len"] = len(output) if isinstance(output, str) else None
                                call["output_preview"] = preview(output)

                        elif payload_type == "web_search_call":
                            pseudo_key = f"web_search_pending::{session_id}::{line_no}"
                            call = ensure_tool_call(tool_calls, session, pseudo_key)
                            call["request_kind"] = "response_item.web_search_call"
                            call["tool_name"] = "web_search"
                            call["request_timestamp_iso"] = ts_iso
                            call["request_timestamp_unix"] = ts_unix
                            call["request_line_no"] = line_no
                            call["action_json"] = json_dumps(payload.get("action"))
                            action = payload.get("action")
                            if isinstance(action, dict):
                                call["query"] = action.get("query")
                            call["status"] = payload.get("status")
                            if call["turn_id"] is None:
                                turn_id, turn_index = assign_turn_context(session, turns)
                                call["turn_id"] = turn_id
                                call["turn_index"] = turn_index
                            pending_web_search.append(pseudo_key)

                    write_event(event_writer, events_jsonl_fh, session, session_file, line_no, obj)

            if session["rollout_path"] and str(session_file) != session["rollout_path"]:
                add_issue(session, f"rollout_path_mismatch:{session_file}")
    finally:
        event_csv_fh.close()
        events_jsonl_fh.close()

    summary["top_level_type_counts"] = dict(top_level_type_counts)
    summary["payload_type_counts"] = dict(payload_type_counts)


def load_claude_history(
    claude_root: Path,
    sessions: dict[str, dict[str, Any]],
    summary: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, list[dict[str, Any]]]]:
    path = claude_root / "history.jsonl"
    rows: list[dict[str, Any]] = []
    by_session: dict[str, list[dict[str, Any]]] = defaultdict(list)
    if not path.exists():
        summary["claude_history_missing"] = True
        return rows, by_session

    parse_errors = 0
    with path.open("r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                parse_errors += 1
                continue

            session_id = obj.get("sessionId")
            if not isinstance(session_id, str):
                parse_errors += 1
                continue
            session = ensure_session(sessions, "claude_code", session_id)
            session["history_entry_count"] += 1
            history_seq = session["history_entry_count"]
            ts_ms = obj.get("timestamp")
            ts_unix = float(ts_ms) / 1000.0 if isinstance(ts_ms, (int, float)) else None
            text = obj.get("display")
            project = obj.get("project")
            if isinstance(project, str):
                session["cwd"] = project
            row = {
                "agent_type": "claude_code",
                "session_key": session["session_key"],
                "session_id": session_id,
                "history_seq": history_seq,
                "line_no": line_no,
                "timestamp_unix": ts_unix,
                "timestamp_iso": unix_ms_to_iso(ts_ms if isinstance(ts_ms, (int, float)) else None),
                "text": text,
                "text_preview": preview(text),
                "text_len": len(text) if isinstance(text, str) else None,
                "text_sha256": text_sha256(text) if isinstance(text, str) else None,
            }
            rows.append(row)
            by_session[session["session_key"]].append(row)

    summary["claude_history_rows"] = len(rows)
    summary["claude_history_parse_errors"] = parse_errors
    return rows, by_session


def process_claude_project_files(
    claude_root: Path,
    sessions: dict[str, dict[str, Any]],
    messages: list[dict[str, Any]],
    turns: dict[tuple[str, str], dict[str, Any]],
    tool_calls: dict[tuple[str, str], dict[str, Any]],
    summary: dict[str, Any],
    out_dir: Path,
) -> None:
    projects_root = claude_root / "projects"
    session_files = sorted(projects_root.rglob("*.jsonl"))
    summary["claude_session_file_count"] = len(session_files)
    type_counts: Counter[str] = Counter()
    subtype_counts: Counter[str] = Counter()

    event_csv_fh, events_jsonl_fh, event_writer = open_event_outputs(out_dir, append=True)
    try:
        for session_file in session_files:
            session_id = session_file.stem
            session = ensure_session(sessions, "claude_code", session_id)
            session["rollout_path"] = str(session_file)
            session["rollout_file_exists"] = True
            session["source"] = session.get("source") or "claude_code"
            session["model_provider"] = session.get("model_provider") or "anthropic"
            role_seq = Counter()
            uuid_to_turn: dict[str, str] = {}

            with session_file.open("r", encoding="utf-8") as fh:
                for line_no, line in enumerate(fh, start=1):
                    line = line.rstrip("\n")
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                    except json.JSONDecodeError as exc:
                        add_issue(session, f"json_decode_error:{session_file}:{line_no}:{exc.msg}")
                        continue

                    top_type = obj.get("type")
                    subtype = obj.get("subtype")
                    type_counts[top_type] += 1
                    if subtype:
                        subtype_counts[f"{top_type}:{subtype}"] += 1

                    session["raw_event_count"] += 1
                    ts_iso = obj.get("timestamp")
                    if ts_iso is None and isinstance(obj.get("snapshot"), dict):
                        ts_iso = obj["snapshot"].get("timestamp")
                    ts_unix = iso_to_unix(ts_iso)
                    if session["first_event_ts_unix"] is None or (
                        ts_unix is not None and ts_unix < session["first_event_ts_unix"]
                    ):
                        session["first_event_ts_unix"] = ts_unix
                        session["first_event_ts_iso"] = ts_iso
                    if session["last_event_ts_unix"] is None or (
                        ts_unix is not None and ts_unix >= session["last_event_ts_unix"]
                    ):
                        session["last_event_ts_unix"] = ts_unix
                        session["last_event_ts_iso"] = ts_iso
                    if session["created_at_unix"] is None and ts_unix is not None:
                        session["created_at_unix"] = int(ts_unix)
                        session["created_at_iso"] = unix_to_iso(int(ts_unix))
                    if ts_unix is not None:
                        session["updated_at_unix"] = int(ts_unix)
                        session["updated_at_iso"] = unix_to_iso(int(ts_unix))

                    obj_session_id = obj.get("sessionId")
                    if isinstance(obj_session_id, str) and obj_session_id != session_id:
                        add_issue(session, f"claude_session_id_mismatch:{obj_session_id}")

                    if isinstance(obj.get("cwd"), str):
                        session["cwd"] = obj["cwd"]
                    if isinstance(obj.get("version"), str):
                        session["cli_version"] = obj["version"]
                    if isinstance(obj.get("gitBranch"), str):
                        session["git_branch"] = obj["gitBranch"]
                    if isinstance(obj.get("entrypoint"), str):
                        session["originator"] = obj["entrypoint"]
                    if top_type == "permission-mode":
                        session["approval_mode"] = obj.get("permissionMode") or session.get("approval_mode")
                    elif top_type == "ai-title":
                        session["title"] = obj.get("aiTitle") or session.get("title")
                    elif top_type == "last-prompt":
                        if not session.get("first_user_message"):
                            session["first_user_message"] = obj.get("lastPrompt")
                    elif top_type == "user":
                        message = obj.get("message") if isinstance(obj.get("message"), dict) else {}
                        role = message.get("role") or "user"
                        text, content_types, raw_content = extract_claude_message_parts(message)
                        is_meta = bool(obj.get("isMeta"))
                        prompt_id = obj.get("promptId") or session.get("_current_turn_id") or obj.get("uuid")
                        if prompt_id and not is_meta:
                            prior_turn_id = session.get("_current_turn_id")
                            if prior_turn_id and prior_turn_id != prompt_id:
                                prior_turn = turns.get((session["session_key"], prior_turn_id))
                                if prior_turn and prior_turn["status"] == "open":
                                    prior_turn["status"] = "superseded_by_new_prompt"
                            turn = ensure_turn(session, turns, prompt_id)
                            turn["started_timestamp_iso"] = turn["started_timestamp_iso"] or ts_iso
                            turn["started_timestamp_unix"] = turn["started_timestamp_unix"] or ts_unix
                            turn["start_line_no"] = turn["start_line_no"] or line_no
                            session["_current_turn_id"] = prompt_id
                            session["_last_turn_id"] = prompt_id
                        turn_id = prompt_id or session.get("_current_turn_id") or session.get("_last_turn_id")
                        turn_index = None
                        if turn_id:
                            turn = turns.get((session["session_key"], turn_id))
                            turn_index = turn.get("turn_index") if turn else None
                        role_seq[role] += 1
                        message_uuid = obj.get("uuid")
                        message_row = {
                            "agent_type": "claude_code",
                            "session_key": session["session_key"],
                            "session_id": session_id,
                            "message_key": message_uuid or f'{session["session_key"]}:line:{line_no}',
                            "message_uuid": message_uuid,
                            "parent_uuid": obj.get("parentUuid"),
                            "session_file": str(session_file),
                            "seq_in_session": session["_next_message_seq"] + 1,
                            "seq_for_role": role_seq[role],
                            "turn_id": turn_id,
                            "turn_index": turn_index,
                            "role": role,
                            "phase": message.get("stop_reason"),
                            "timestamp_iso": ts_iso,
                            "timestamp_unix": ts_unix,
                            "line_no": line_no,
                            "source_type": f"claude.{top_type}",
                            "is_meta": is_meta,
                            "content_types_json": json_dumps(content_types),
                            "structured_content_json": json_dumps(raw_content),
                            "text": text,
                            "text_preview": preview(text),
                            "text_len": len(text) if isinstance(text, str) else None,
                            "text_sha256": text_sha256(text) if isinstance(text, str) else None,
                            "images_count": None,
                            "local_images_count": None,
                            "text_elements_count": None,
                            "memory_citation_json": None,
                            "history_seq": None,
                            "history_line_no": None,
                            "history_timestamp_iso": None,
                            "history_timestamp_unix": None,
                            "history_timestamp_diff_seconds": None,
                            "history_text_equal": None,
                        }
                        session["_next_message_seq"] += 1
                        message_row["seq_in_session"] = session["_next_message_seq"]
                        messages.append(message_row)
                        if isinstance(message_uuid, str) and turn_id:
                            uuid_to_turn[message_uuid] = turn_id

                        is_tool_result = "tool_result" in content_types
                        if role == "user" and not is_meta and not is_tool_result:
                            session["user_message_count"] += 1
                            if not session.get("first_user_message") and isinstance(text, str):
                                session["first_user_message"] = text
                            session["_user_message_indices"].append(len(messages) - 1)
                            if turn_id:
                                turn = ensure_turn(session, turns, turn_id)
                                turn["user_message_count"] += 1

                        if is_tool_result:
                            content = message.get("content")
                            if isinstance(content, list):
                                for item in content:
                                    if not isinstance(item, dict) or item.get("type") != "tool_result":
                                        continue
                                    tool_use_id = item.get("tool_use_id")
                                    if not isinstance(tool_use_id, str):
                                        continue
                                    call = ensure_tool_call(tool_calls, session, tool_use_id)
                                    call["call_id"] = tool_use_id
                                    call["tool_name"] = call.get("tool_name") or "unknown_claude_tool"
                                    call["status"] = "completed"
                                    call["success"] = not bool(item.get("is_error"))
                                    call["output_timestamp_iso"] = ts_iso
                                    call["output_timestamp_unix"] = ts_unix
                                    call["output_line_no"] = line_no
                                    result_text = item.get("content")
                                    call["output_text_len"] = len(result_text) if isinstance(result_text, str) else None
                                    call["output_preview"] = preview(result_text)
                                    call["turn_id"] = call.get("turn_id") or turn_id
                                    call["turn_index"] = call.get("turn_index") or turn_index
                                    tool_result = obj.get("toolUseResult")
                                    if isinstance(tool_result, dict):
                                        call["stdout_len"] = len(tool_result.get("stdout", "")) if isinstance(tool_result.get("stdout"), str) else None
                                        call["stderr_len"] = len(tool_result.get("stderr", "")) if isinstance(tool_result.get("stderr"), str) else None

                    elif top_type == "assistant":
                        message = obj.get("message") if isinstance(obj.get("message"), dict) else {}
                        text, content_types, raw_content = extract_claude_message_parts(message)
                        role = message.get("role") or "assistant"
                        turn_id = uuid_to_turn.get(obj.get("parentUuid")) or session.get("_current_turn_id") or session.get(
                            "_last_turn_id"
                        )
                        turn_index = None
                        if turn_id:
                            turn = turns.get((session["session_key"], turn_id))
                            turn_index = turn.get("turn_index") if turn else None
                        role_seq[role] += 1
                        message_uuid = obj.get("uuid")
                        message_row = {
                            "agent_type": "claude_code",
                            "session_key": session["session_key"],
                            "session_id": session_id,
                            "message_key": message_uuid or f'{session["session_key"]}:line:{line_no}',
                            "message_uuid": message_uuid,
                            "parent_uuid": obj.get("parentUuid"),
                            "session_file": str(session_file),
                            "seq_in_session": session["_next_message_seq"] + 1,
                            "seq_for_role": role_seq[role],
                            "turn_id": turn_id,
                            "turn_index": turn_index,
                            "role": role,
                            "phase": message.get("stop_reason"),
                            "timestamp_iso": ts_iso,
                            "timestamp_unix": ts_unix,
                            "line_no": line_no,
                            "source_type": "claude.assistant",
                            "is_meta": bool(obj.get("isMeta")),
                            "content_types_json": json_dumps(content_types),
                            "structured_content_json": json_dumps(raw_content),
                            "text": text,
                            "text_preview": preview(text),
                            "text_len": len(text) if isinstance(text, str) else None,
                            "text_sha256": text_sha256(text) if isinstance(text, str) else None,
                            "images_count": None,
                            "local_images_count": None,
                            "text_elements_count": None,
                            "memory_citation_json": None,
                            "history_seq": None,
                            "history_line_no": None,
                            "history_timestamp_iso": None,
                            "history_timestamp_unix": None,
                            "history_timestamp_diff_seconds": None,
                            "history_text_equal": None,
                        }
                        session["_next_message_seq"] += 1
                        message_row["seq_in_session"] = session["_next_message_seq"]
                        messages.append(message_row)
                        if isinstance(message_uuid, str) and turn_id:
                            uuid_to_turn[message_uuid] = turn_id

                        session["assistant_message_count"] += 1
                        if "text" in content_types and message.get("stop_reason") == "end_turn":
                            session["assistant_final_answer_count"] += 1
                        if turn_id:
                            turn = ensure_turn(session, turns, turn_id)
                            turn["assistant_message_count"] += 1
                            if "text" in content_types and message.get("stop_reason") == "end_turn":
                                turn["final_answer_message_count"] += 1
                                turn["completed_timestamp_iso"] = ts_iso
                                turn["completed_timestamp_unix"] = ts_unix
                                turn["complete_line_no"] = line_no
                                turn["status"] = "completed"
                                turn["duration_seconds"] = float_delta(
                                    turn["completed_timestamp_unix"], turn["started_timestamp_unix"]
                                )
                            turn["last_agent_message_preview"] = preview(text)

                        if isinstance(message.get("model"), str):
                            model = message.get("model")
                            if model and model != "<synthetic>":
                                session["model"] = model

                        content = message.get("content")
                        if isinstance(content, list):
                            for item in content:
                                if not isinstance(item, dict) or item.get("type") != "tool_use":
                                    continue
                                tool_use_id = item.get("id")
                                if not isinstance(tool_use_id, str):
                                    continue
                                call = ensure_tool_call(tool_calls, session, tool_use_id)
                                call["call_id"] = tool_use_id
                                call["tool_name"] = item.get("name")
                                call["request_kind"] = "claude.assistant.tool_use"
                                call["request_timestamp_iso"] = ts_iso
                                call["request_timestamp_unix"] = ts_unix
                                call["request_line_no"] = line_no
                                call["input_text"] = json_dumps(item.get("input"))
                                call["turn_id"] = turn_id
                                call["turn_index"] = turn_index

                    elif top_type == "system" and subtype == "turn_duration":
                        turn_id = uuid_to_turn.get(obj.get("parentUuid")) or session.get("_current_turn_id") or session.get(
                            "_last_turn_id"
                        )
                        if turn_id:
                            turn = ensure_turn(session, turns, turn_id)
                            turn["completed_timestamp_iso"] = ts_iso or turn["completed_timestamp_iso"]
                            turn["completed_timestamp_unix"] = ts_unix or turn["completed_timestamp_unix"]
                            turn["complete_line_no"] = line_no
                            turn["status"] = "completed"
                            turn["duration_seconds"] = float_delta(
                                turn["completed_timestamp_unix"], turn["started_timestamp_unix"]
                            )
                            session["_current_turn_id"] = None

                    write_event(event_writer, events_jsonl_fh, session, session_file, line_no, obj)

            if session["rollout_path"] and str(session_file) != session["rollout_path"]:
                add_issue(session, f"rollout_path_mismatch:{session_file}")
    finally:
        event_csv_fh.close()
        events_jsonl_fh.close()

    summary["claude_type_counts"] = dict(type_counts)
    summary["claude_subtype_counts"] = dict(subtype_counts)


def align_history(
    sessions: dict[str, dict[str, Any]],
    messages: list[dict[str, Any]],
    history_by_session: dict[str, list[dict[str, Any]]],
) -> None:
    for session_key, session in sessions.items():
        history_rows = history_by_session.get(session_key, [])
        message_indices: list[int] = session["_user_message_indices"]
        message_rows = [messages[idx] for idx in message_indices]
        exact_pairs = lcs_pairs(
            [row.get("text_sha256") for row in history_rows],
            [row.get("text_sha256") for row in message_rows],
        )
        aligned = 0
        session["history_count_delta"] = len(history_rows) - len(message_indices)
        if len(history_rows) != len(message_indices):
            add_issue(session, f"history_user_count_mismatch:{len(history_rows)}:{len(message_indices)}")

        def apply_alignment(history_idx: int, message_pos: int, exact: bool) -> None:
            nonlocal aligned
            history = history_rows[history_idx]
            message = messages[message_indices[message_pos]]
            if message.get("history_seq") is not None:
                return
            message["history_seq"] = history["history_seq"]
            message["history_line_no"] = history["line_no"]
            message["history_timestamp_iso"] = history["timestamp_iso"]
            message["history_timestamp_unix"] = history["timestamp_unix"]
            message["history_timestamp_diff_seconds"] = float_delta(
                message.get("timestamp_unix"), history.get("timestamp_unix")
            )
            message["history_text_equal"] = exact
            aligned += 1
            if exact:
                session["history_exact_text_match_count"] += 1
            else:
                session["history_mismatch_count"] += 1

        for history_idx, message_pos in exact_pairs:
            apply_alignment(history_idx, message_pos, exact=True)

        exact_pairs_with_sentinel = exact_pairs + [(len(history_rows), len(message_rows))]
        prev_history = -1
        prev_message = -1
        for history_stop, message_stop in exact_pairs_with_sentinel:
            history_span = list(range(prev_history + 1, history_stop))
            message_span = list(range(prev_message + 1, message_stop))
            for history_idx, message_pos in zip(history_span, message_span):
                apply_alignment(history_idx, message_pos, exact=False)
            prev_history = history_stop
            prev_message = message_stop

        session["history_aligned_user_count"] = aligned


def load_logs(
    codex_root: Path,
    sessions: dict[str, dict[str, Any]],
    summary: dict[str, Any],
) -> list[dict[str, Any]]:
    db_path = codex_root / "logs_2.sqlite"
    rows: list[dict[str, Any]] = []
    if not db_path.exists():
        summary["logs_db_missing"] = True
        return rows
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        sql_rows = conn.execute("SELECT * FROM logs ORDER BY id").fetchall()
    finally:
        conn.close()
    summary["log_rows"] = len(sql_rows)
    for sql_row in sql_rows:
        data = dict(sql_row)
        session_id = data.get("thread_id") or "__codex_unattributed_logs__"
        feedback = data.get("feedback_log_body")
        tool_name = None
        turn_id = None
        submission_id = None
        if isinstance(feedback, str):
            tool_match = TOOL_NAME_RE.search(feedback)
            if tool_match:
                tool_name = tool_match.group(1)
            turn_match = TURN_ID_RE.search(feedback)
            if turn_match:
                turn_id = turn_match.group(1)
            submission_match = SUBMISSION_ID_RE.search(feedback)
            if submission_match:
                submission_id = submission_match.group(1)
        row = {
            "agent_type": "codex",
            "session_key": make_session_key("codex", session_id) if isinstance(session_id, str) else None,
            "id": data.get("id"),
            "session_id": session_id,
            "timestamp_unix": data.get("ts"),
            "timestamp_nanos": data.get("ts_nanos"),
            "timestamp_iso": unix_to_iso(data.get("ts"), data.get("ts_nanos")),
            "level": data.get("level"),
            "target": data.get("target"),
            "module_path": data.get("module_path"),
            "file": data.get("file"),
            "line": data.get("line"),
            "thread_id": data.get("thread_id"),
            "process_uuid": data.get("process_uuid"),
            "tool_name": tool_name,
            "turn_id": turn_id,
            "submission_id": submission_id,
            "estimated_bytes": data.get("estimated_bytes"),
            "feedback_log_body": feedback,
        }
        rows.append(row)
        session = ensure_session(sessions, "codex", session_id)
        if session_id == "__codex_unattributed_logs__":
            session["source"] = session.get("source") or "codex_log_only"
            session["title"] = session.get("title") or "Codex unattributed low-level logs"
        session["low_level_log_count"] += 1
        if session["low_level_log_first_ts_iso"] is None:
            session["low_level_log_first_ts_iso"] = row["timestamp_iso"]
        session["low_level_log_last_ts_iso"] = row["timestamp_iso"]
    return rows


def finalize_sessions(
    sessions: dict[str, dict[str, Any]],
    turns: dict[tuple[str, str], dict[str, Any]],
) -> None:
    for session_key, session in sessions.items():
        session_turns = [turn for (sid, _), turn in turns.items() if sid == session_key]
        session_turns.sort(key=lambda turn: (turn.get("turn_index") or 0, turn.get("started_timestamp_unix") or 0))
        session["turn_count"] = len(session_turns)
        session["completed_turn_count"] = sum(1 for turn in session_turns if turn["status"] == "completed")
        session["aborted_turn_count"] = sum(1 for turn in session_turns if turn["status"] == "aborted")
        session["incomplete_turn_count"] = sum(1 for turn in session_turns if turn["status"] not in {"completed", "aborted"})
        session["duration_seconds"] = float_delta(session["last_event_ts_unix"], session["first_event_ts_unix"])
        session["issue_count"] = len(session["_issues"])
        session["issues_json"] = json_dumps(session["_issues"])


def build_summary(
    codex_root: Path,
    claude_root: Path,
    out_dir: Path,
    sessions: dict[str, dict[str, Any]],
    messages: list[dict[str, Any]],
    turns: dict[tuple[str, str], dict[str, Any]],
    tool_calls: dict[tuple[str, str], dict[str, Any]],
    history_rows: list[dict[str, Any]],
    log_rows: list[dict[str, Any]],
    summary: dict[str, Any],
) -> dict[str, Any]:
    issue_sessions = {session_key: record["_issues"] for session_key, record in sessions.items() if record["_issues"]}
    message_phase_counts = Counter(message.get("phase") or "none" for message in messages if message["role"] == "assistant")
    tool_name_counts = Counter(call.get("tool_name") or "unknown" for call in tool_calls.values())
    session_agent_counts = Counter(record["agent_type"] for record in sessions.values())
    message_agent_counts = Counter(row["agent_type"] for row in messages)
    turn_agent_counts = Counter(row["agent_type"] for row in turns.values())
    tool_agent_counts = Counter(row["agent_type"] for row in tool_calls.values())
    return {
        "generated_at_utc": datetime.now(tz=timezone.utc).isoformat().replace("+00:00", "Z"),
        "codex_root": str(codex_root),
        "claude_root": str(claude_root),
        "output_dir": str(out_dir),
        "session_count": len(sessions),
        "session_count_by_agent": dict(session_agent_counts),
        "session_file_count": summary.get("session_file_count"),
        "codex_session_file_count": summary.get("session_file_count"),
        "claude_session_file_count": summary.get("claude_session_file_count"),
        "message_count": len(messages),
        "message_count_by_agent": dict(message_agent_counts),
        "turn_count": len(turns),
        "turn_count_by_agent": dict(turn_agent_counts),
        "tool_call_count": len(tool_calls),
        "tool_call_count_by_agent": dict(tool_agent_counts),
        "history_row_count": len(history_rows),
        "codex_history_row_count": summary.get("history_rows"),
        "claude_history_row_count": summary.get("claude_history_rows"),
        "log_row_count": len(log_rows),
        "assistant_phase_counts": dict(message_phase_counts),
        "tool_name_counts": dict(tool_name_counts),
        "top_level_type_counts": summary.get("top_level_type_counts"),
        "payload_type_counts": summary.get("payload_type_counts"),
        "claude_type_counts": summary.get("claude_type_counts"),
        "claude_subtype_counts": summary.get("claude_subtype_counts"),
        "history_parse_errors": summary.get("history_parse_errors"),
        "claude_history_parse_errors": summary.get("claude_history_parse_errors"),
        "state_thread_rows": summary.get("state_thread_rows"),
        "issue_session_count": len(issue_sessions),
        "issue_sessions": issue_sessions,
    }


def main() -> int:
    args = parse_args()
    codex_root = Path(args.codex_root).expanduser().resolve()
    claude_root = Path(args.claude_root).expanduser().resolve()
    out_dir = Path(args.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    sessions: dict[str, dict[str, Any]] = {}
    messages: list[dict[str, Any]] = []
    turns: dict[tuple[str, str], dict[str, Any]] = {}
    tool_calls: dict[tuple[str, str], dict[str, Any]] = {}
    summary: dict[str, Any] = {}

    load_state_threads(codex_root, sessions, summary)
    codex_history_rows, codex_history_by_session = load_codex_history(codex_root, sessions, summary)
    process_codex_session_files(codex_root, sessions, messages, turns, tool_calls, summary, out_dir)
    claude_history_rows, claude_history_by_session = load_claude_history(claude_root, sessions, summary)
    process_claude_project_files(claude_root, sessions, messages, turns, tool_calls, summary, out_dir)
    history_rows = codex_history_rows + claude_history_rows
    history_by_session = {**codex_history_by_session}
    history_by_session.update(claude_history_by_session)
    align_history(sessions, messages, history_by_session)
    log_rows = load_logs(codex_root, sessions, summary)
    finalize_tool_stats(sessions, turns, tool_calls)
    finalize_sessions(sessions, turns)

    session_rows = sorted(
        sessions.values(),
        key=lambda row: (
            row["agent_type"],
            row.get("created_at_unix") or row.get("first_event_ts_unix") or 0,
            row["session_id"],
        ),
    )
    message_rows = sorted(
        messages,
        key=lambda row: (
            row["agent_type"],
            row["session_key"],
            row.get("seq_in_session") or 0,
            row.get("line_no") or 0,
        ),
    )
    turn_rows = sorted(
        turns.values(),
        key=lambda row: (
            row["agent_type"],
            row["session_key"],
            row.get("turn_index") or 0,
        ),
    )
    tool_rows = sorted(
        tool_calls.values(),
        key=lambda row: (
            row["agent_type"],
            row["session_key"],
            row.get("request_timestamp_unix") or row.get("end_timestamp_unix") or 0,
            row.get("request_line_no") or row.get("end_line_no") or 0,
        ),
    )
    history_rows = sorted(
        history_rows,
        key=lambda row: (
            row["agent_type"],
            row["session_key"],
            row.get("history_seq") or 0,
        ),
    )
    log_rows = sorted(
        log_rows,
        key=lambda row: (
            row["agent_type"],
            row["session_key"] or "",
            row.get("id") or 0,
        ),
    )

    write_csv(out_dir / "sessions.csv", SESSION_CSV_FIELDS, session_rows)
    write_csv(out_dir / "messages.csv", MESSAGE_CSV_FIELDS, message_rows)
    write_csv(out_dir / "turns.csv", TURN_CSV_FIELDS, turn_rows)
    write_csv(out_dir / "tool_calls.csv", TOOL_CALL_CSV_FIELDS, tool_rows)
    write_csv(out_dir / "history.csv", HISTORY_CSV_FIELDS, history_rows)
    write_csv(out_dir / "logs.csv", LOG_CSV_FIELDS, log_rows)
    unified_rows = build_unified_records(
        session_rows=session_rows,
        message_rows=message_rows,
        turn_rows=turn_rows,
        tool_rows=tool_rows,
        history_rows=history_rows,
        log_rows=log_rows,
        events_jsonl_path=out_dir / "events.jsonl",
    )
    write_unified_parquet(out_dir / "agent_records.parquet", unified_rows)

    summary_data = build_summary(
        codex_root=codex_root,
        claude_root=claude_root,
        out_dir=out_dir,
        sessions=sessions,
        messages=message_rows,
        turns=turns,
        tool_calls=tool_calls,
        history_rows=history_rows,
        log_rows=log_rows,
        summary=summary,
    )
    summary_data["unified_record_count"] = len(unified_rows)
    summary_data["unified_parquet_path"] = str(out_dir / "agent_records.parquet")
    with (out_dir / "summary.json").open("w", encoding="utf-8") as fh:
        json.dump(summary_data, fh, ensure_ascii=False, indent=2)

    print(f"Extracted {len(session_rows)} sessions into {out_dir}")
    print(
        f"messages={len(message_rows)} turns={len(turn_rows)} tool_calls={len(tool_rows)} "
        f"history={len(history_rows)} logs={len(log_rows)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

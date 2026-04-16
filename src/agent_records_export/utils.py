from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .schemas import SESSION_ID_RE


def iso_to_unix(value: str | None) -> float | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


def unix_to_iso(seconds: int | float | None, nanos: int | None = None) -> str | None:
    if seconds is None:
        return None
    base = float(seconds)
    if nanos:
        base += float(nanos) / 1_000_000_000
    return datetime.fromtimestamp(base, tz=timezone.utc).isoformat().replace("+00:00", "Z")


def unix_ms_to_iso(milliseconds: int | float | None) -> str | None:
    if milliseconds is None:
        return None
    return unix_to_iso(float(milliseconds) / 1000.0)


def preview(text: Any, limit: int = 240) -> str | None:
    if text is None:
        return None
    if not isinstance(text, str):
        try:
            text = json.dumps(text, ensure_ascii=False, sort_keys=True)
        except TypeError:
            text = str(text)
    text = text.replace("\r\n", "\n")
    if len(text) <= limit:
        return text
    return text[: limit - 1] + "…"


def text_sha256(text: str | None) -> str | None:
    if text is None:
        return None
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def json_dumps(value: Any) -> str | None:
    if value is None:
        return None
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def make_session_key(agent_type: str, session_id: str) -> str:
    return f"{agent_type}:{session_id}"


def sanitize_csv_value(value: Any) -> Any:
    if isinstance(value, str):
        return value.replace("\x00", "\\0")
    return value


def extract_texts(node: Any, out: list[str]) -> None:
    if isinstance(node, dict):
        text = node.get("text")
        if isinstance(text, str):
            out.append(text)
        else:
            for value in node.values():
                extract_texts(value, out)
    elif isinstance(node, list):
        for item in node:
            extract_texts(item, out)


def extract_claude_message_parts(message: dict[str, Any] | None) -> tuple[str | None, list[str], Any]:
    if not isinstance(message, dict):
        return None, [], None
    content = message.get("content")
    if isinstance(content, str):
        return content, ["text"], content
    if not isinstance(content, list):
        return None, [], content
    texts: list[str] = []
    content_types: list[str] = []
    for item in content:
        if not isinstance(item, dict):
            continue
        item_type = item.get("type")
        if isinstance(item_type, str):
            content_types.append(item_type)
        if item_type == "text" and isinstance(item.get("text"), str):
            texts.append(item["text"])
        elif item_type == "thinking" and isinstance(item.get("thinking"), str):
            texts.append(item["thinking"])
        elif item_type == "tool_result":
            tool_content = item.get("content")
            if isinstance(tool_content, str):
                texts.append(tool_content)
            elif isinstance(tool_content, list):
                tool_texts: list[str] = []
                extract_texts(tool_content, tool_texts)
                if tool_texts:
                    texts.append("\n".join(tool_texts))
        elif item_type == "tool_use":
            tool_summary = {
                "name": item.get("name"),
                "input": item.get("input"),
            }
            texts.append(preview(tool_summary, limit=1000) or "")
    text = "\n".join(part for part in texts if part) or None
    return text, content_types, content


def extract_message_text(obj: dict[str, Any]) -> str | None:
    payload = obj.get("payload")
    if not isinstance(payload, dict):
        top_type = obj.get("type")
        if top_type in {"user", "assistant"}:
            message = obj.get("message")
            text, _, _ = extract_claude_message_parts(message if isinstance(message, dict) else None)
            return text
        if top_type == "system":
            return obj.get("content")
        if top_type == "queue-operation":
            return obj.get("content")
        if top_type == "ai-title":
            return obj.get("aiTitle")
        if top_type == "last-prompt":
            return obj.get("lastPrompt")
        if top_type == "attachment":
            attachment = obj.get("attachment")
            if isinstance(attachment, dict):
                return attachment.get("content")
        return None
    payload_type = payload.get("type")
    if payload_type in {"user_message", "agent_message"}:
        message = payload.get("message")
        return message if isinstance(message, str) else None
    if payload_type == "message":
        texts: list[str] = []
        extract_texts(payload.get("content"), texts)
        if texts:
            return "\n".join(texts)
    if payload_type == "task_complete":
        message = payload.get("last_agent_message")
        return message if isinstance(message, str) else None
    output = payload.get("output")
    if isinstance(output, str):
        return output
    return None


def session_id_from_path(path: Path) -> str | None:
    match = SESSION_ID_RE.search(path.name)
    return match.group(1) if match else None


def float_delta(later: float | None, earlier: float | None) -> float | None:
    if later is None or earlier is None:
        return None
    return round(later - earlier, 6)


def lcs_pairs(left: list[str | None], right: list[str | None]) -> list[tuple[int, int]]:
    left_len = len(left)
    right_len = len(right)
    dp = [[0] * (right_len + 1) for _ in range(left_len + 1)]
    for i in range(left_len - 1, -1, -1):
        for j in range(right_len - 1, -1, -1):
            if left[i] is not None and left[i] == right[j]:
                dp[i][j] = dp[i + 1][j + 1] + 1
            else:
                dp[i][j] = max(dp[i + 1][j], dp[i][j + 1])

    pairs: list[tuple[int, int]] = []
    i = 0
    j = 0
    while i < left_len and j < right_len:
        if left[i] is not None and left[i] == right[j] and dp[i][j] == dp[i + 1][j + 1] + 1:
            pairs.append((i, j))
            i += 1
            j += 1
        elif dp[i + 1][j] >= dp[i][j + 1]:
            i += 1
        else:
            j += 1
    return pairs

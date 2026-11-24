from __future__ import annotations

import json
from typing import Any, Iterable, List, Mapping, Optional

from .base5w import content_to_text, message_text
from .types import JsonDict, ToolCallRecord

WRITE_TOOLS = {"create_file", "edit_file", "delete_file", "str_replace_editor"}
STR_REPLACE_EDITOR_WRITE_COMMANDS = {"create", "str_replace", "insert"}
CONTEXT_TOOLS = {"read_file", "list_files", "str_replace_editor"}
VALIDATE_TOOLS = {"build_project", "build_and_start", "bash"}


def iter_tool_call_records(messages: List[JsonDict]) -> Iterable[ToolCallRecord]:
    for message_idx, msg in enumerate(messages):
        if msg.get("role") != "assistant":
            continue
        calls = msg.get("tool_calls") or []
        if not isinstance(calls, list) or not calls:
            continue
        responses = _following_tool_messages(messages, message_idx)
        for call_idx, raw_call in enumerate(calls):
            if not isinstance(raw_call, Mapping):
                continue
            name = tool_name(raw_call)
            args = tool_arguments(raw_call)
            response_idx, response = responses[call_idx] if call_idx < len(responses) else (None, None)
            response_text = message_text(response) if response is not None else ""
            record = ToolCallRecord(
                message_idx=message_idx,
                call_idx=call_idx,
                name=name,
                arguments=args,
                call_id=str(raw_call.get("id") or ""),
                assistant_text=message_text(msg),
                reasoning=content_to_text(msg.get("reasoning_content")),
                response_msg_idx=response_idx,
                response_text=response_text,
                response_payload=parse_json_object(response_text),
            )
            yield record


def tool_name(call: Mapping[str, Any]) -> str:
    return str(
        call.get("name")
        or (call.get("function") or {}).get("name")
        or call.get("type")
        or ""
    )


def tool_arguments(call: Mapping[str, Any]) -> JsonDict:
    args: Any = call.get("arguments")
    if args is None and isinstance(call.get("function"), Mapping):
        args = call["function"].get("arguments")
    if isinstance(args, str):
        try:
            parsed = json.loads(args)
            return parsed if isinstance(parsed, dict) else {}
        except json.JSONDecodeError:
            return {}
    return dict(args) if isinstance(args, Mapping) else {}


def tool_call_writes(name: str, arguments: Mapping[str, Any]) -> bool:
    if name in {"create_file", "edit_file", "delete_file"}:
        return True
    if name == "str_replace_editor":
        return str(arguments.get("command") or "") in STR_REPLACE_EDITOR_WRITE_COMMANDS
    return False


def tool_call_path(name: str, arguments: Mapping[str, Any]) -> str:
    if name == "str_replace_editor":
        return str(arguments.get("path") or arguments.get("file_path") or "")
    return str(arguments.get("path") or "")


def parse_json_object(text: str) -> Optional[JsonDict]:
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        return None
    return dict(obj) if isinstance(obj, Mapping) else None


def tool_succeeded(record: ToolCallRecord) -> bool:
    payload = record.response_payload
    if payload is None:
        return False
    status = str(payload.get("status") or "").lower()
    op = str(payload.get("op") or "").lower()
    text = record.response_text.lower()
    if status in {"error", "failed", "fail", "failure"}:
        return False
    if "invalid json arguments" in text:
        return False
    if op in {"create_file", "edit_file", "delete_file"}:
        return True
    if op == "str_replace_editor" and str(record.arguments.get("command") or "") in STR_REPLACE_EDITOR_WRITE_COMMANDS:
        return True
    if status in {"success", "passed", "pass", "ok"}:
        return True
    if payload.get("buildLatencyMs") is not None and payload.get("previewUrl"):
        return True
    return False


def detect_validation_signal(messages: List[Mapping[str, Any]]) -> str:
    saw_pass = False
    for msg in messages:
        if msg.get("role") != "tool":
            continue
        payload = parse_json_object(message_text(msg))
        if payload is None:
            continue
        status = str(payload.get("status") or "").lower()
        if status in {"error", "failed", "fail", "failure"}:
            return "fail"
        if status in {"success", "passed", "pass", "ok"}:
            saw_pass = True
        if payload.get("buildLatencyMs") is not None and payload.get("previewUrl"):
            saw_pass = True
    return "pass" if saw_pass else "n/a"


def _following_tool_messages(messages: List[JsonDict], message_idx: int) -> List[tuple[int, JsonDict]]:
    out: List[tuple[int, JsonDict]] = []
    for idx, msg in enumerate(messages[message_idx + 1 :], start=message_idx + 1):
        if msg.get("role") != "tool":
            break
        out.append((idx, msg))
    return out

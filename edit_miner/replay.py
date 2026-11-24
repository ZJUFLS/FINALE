from __future__ import annotations

import json
import re
from typing import Dict, Iterable, List, Mapping, Optional, Tuple

from .events import iter_tool_call_records, tool_call_path, tool_call_writes, tool_succeeded
from .types import EditEvent, JsonDict, ReplayResult, ToolCallRecord


_NUMBERED_LINE_RE = re.compile(r"^(\d+): ?(.*)$")
_CAT_NUMBERED_LINE_RE = re.compile(r"^\s*\d+(?:\t| )(.*)$")
_WORKSPACE_PATH_RE = re.compile(r"^/workspace/app-[^/]+/?(.*)$")


def replay_row(messages: List[JsonDict]) -> ReplayResult:
    files: Dict[str, str] = {}
    known_paths: set[str] = set()
    read_observations: Dict[str, JsonDict] = {}
    events: List[EditEvent] = []
    audit: List[JsonDict] = []

    for record in iter_tool_call_records(messages):
        if record.name == "list_files":
            _record_list_files(record, known_paths)
            continue
        if record.name == "read_file":
            _record_read_file(record, files, known_paths, read_observations, audit)
            continue
        if record.name == "str_replace_editor" and str(record.arguments.get("command") or "") in {"view", "view_range"}:
            _record_str_replace_view(record, files, known_paths, read_observations, audit)
            continue
        if record.name in {"create_file", "edit_file", "delete_file"}:
            event = _record_write_event(record, files, known_paths, read_observations, audit)
            if event is not None:
                events.append(event)
            continue
        if record.name == "str_replace_editor" and tool_call_writes(record.name, record.arguments):
            event = _record_str_replace_write_event(record, files, known_paths, read_observations, audit)
            if event is not None:
                events.append(event)
            continue
        if record.name == "bash" and _looks_like_shell_write(record):
            audit.append(_audit(record, "unsupported_shell_write"))

    return ReplayResult(
        events=events,
        final_files=dict(files),
        known_paths=sorted(known_paths),
        audit=audit,
    )


def _record_list_files(record: ToolCallRecord, known_paths: set[str]) -> None:
    payload = record.response_payload or {}
    for item in payload.get("files") or []:
        if isinstance(item, Mapping) and item.get("path"):
            known_paths.add(normalize_project_path(str(item["path"])))
        elif isinstance(item, str):
            known_paths.add(normalize_project_path(item))


def _record_read_file(
    record: ToolCallRecord,
    files: Dict[str, str],
    known_paths: set[str],
    read_observations: Dict[str, JsonDict],
    audit: List[JsonDict],
) -> None:
    payload = record.response_payload or {}
    file_obj = payload.get("file") if isinstance(payload.get("file"), Mapping) else None
    if not file_obj:
        return
    path = normalize_project_path(str(file_obj.get("path") or record.arguments.get("path") or ""))
    if not path:
        return
    known_paths.add(path)
    content = str(file_obj.get("content") or "")
    decoded, is_full = decode_read_file_content(content, payload)
    if is_full:
        files[path] = decoded
        read_observations.pop(path, None)
    else:
        read_observations[path] = _read_observation(record, path, payload)
        audit.append(_audit(record, "partial_read_file", path=path))


def decode_read_file_content(content: str, payload: Mapping[str, object]) -> Tuple[str, bool]:
    lines: List[str] = []
    saw_numbered = False
    saw_end = "(End of file" in content
    for raw in content.splitlines():
        match = _NUMBERED_LINE_RE.match(raw)
        if match:
            saw_numbered = True
            lines.append(match.group(2))
            continue
        if raw.startswith("(Showing lines") or raw.startswith("(End of file"):
            continue
        if raw.strip():
            lines.append(raw)
    if not saw_numbered:
        return content, True
    total = payload.get("totalLines")
    is_full = saw_end or (isinstance(total, int) and len(lines) >= total)
    return "\n".join(lines), is_full


def _record_write_event(
    record: ToolCallRecord,
    files: Dict[str, str],
    known_paths: set[str],
    read_observations: Dict[str, JsonDict],
    audit: List[JsonDict],
) -> Optional[EditEvent]:
    path = normalize_project_path(str(record.arguments.get("path") or ""))
    if not path:
        audit.append(_audit(record, "missing_path"))
        return None
    if not tool_succeeded(record):
        audit.append(_audit(record, "write_tool_failed_or_untrusted", path=path))
        return None

    before_snapshot = dict(files)
    before_paths = sorted(known_paths)
    before_read_observations = _sorted_read_observations(read_observations)
    before_content = files.get(path)
    before_exists = path in files or path in known_paths
    after_content: Optional[str]
    after_exists = True
    warnings: List[str] = []

    if record.name == "create_file":
        after_content = str(record.arguments.get("content") or "")
    elif record.name == "delete_file":
        after_content = None
        after_exists = False
    elif record.name == "edit_file":
        context = str(record.arguments.get("context") or "")
        replacement = str(record.arguments.get("replacement") or "")
        if not context:
            read_observations.pop(path, None)
            audit.append(_audit(record, "edit_missing_context", path=path))
            return None
        if before_content is None:
            if _update_read_observation_for_edit(read_observations, record, path, context, replacement):
                audit.append(
                    _audit(
                        record,
                        "edit_without_known_before_content",
                        path=path,
                        partial_observation_updated=True,
                    )
                )
            else:
                read_observations.pop(path, None)
                audit.append(_audit(record, "edit_without_known_before_content", path=path))
            return None
        if context not in before_content:
            audit.append(_audit(record, "edit_context_not_found", path=path))
            return None
        after_content = before_content.replace(context, replacement, 1)
    else:
        return None

    if after_exists:
        files[path] = after_content or ""
        known_paths.add(path)
    else:
        files.pop(path, None)
        known_paths.discard(path)
    read_observations.pop(path, None)

    return EditEvent(
        op_type=record.name,
        file_path=path,
        before_content=before_content,
        after_content=after_content,
        before_exists=before_exists,
        after_exists=after_exists,
        message_idx=record.message_idx,
        response_msg_idx=record.response_msg_idx,
        tool_call_idx=record.call_idx,
        tool_call_id=record.call_id,
        warnings=warnings,
        snapshot_before=before_snapshot,
        snapshot_after=dict(files),
        snapshot_paths_before=before_paths,
        snapshot_paths_after=sorted(known_paths),
        read_observations_before=before_read_observations,
        read_observations_after=_sorted_read_observations(read_observations),
    )


def _record_str_replace_view(
    record: ToolCallRecord,
    files: Dict[str, str],
    known_paths: set[str],
    read_observations: Dict[str, JsonDict],
    audit: List[JsonDict],
) -> None:
    path = normalize_project_path(tool_call_path(record.name, record.arguments))
    if not path:
        return
    content = _decode_str_replace_view(record.response_text)
    if content is None:
        listed_paths = _parse_str_replace_directory_view(record.response_text)
        if listed_paths:
            known_paths.update(listed_paths)
            return
        if "." in path.rsplit("/", 1)[-1]:
            read_observations[path] = _read_observation(
                record,
                path,
                {
                    "status": "success",
                    "file": {"path": path, "content": record.response_text},
                    "partial": True,
                },
            )
            audit.append(_audit(record, "partial_str_replace_editor_view", path=path))
        return
    known_paths.add(path)
    files[path] = content
    read_observations.pop(path, None)


def _record_str_replace_write_event(
    record: ToolCallRecord,
    files: Dict[str, str],
    known_paths: set[str],
    read_observations: Dict[str, JsonDict],
    audit: List[JsonDict],
) -> Optional[EditEvent]:
    path = normalize_project_path(tool_call_path(record.name, record.arguments))
    if not path:
        audit.append(_audit(record, "missing_path"))
        return None
    if not _str_replace_editor_succeeded(record):
        audit.append(_audit(record, "write_tool_failed_or_untrusted", path=path))
        return None

    before_snapshot = dict(files)
    before_paths = sorted(known_paths)
    before_read_observations = _sorted_read_observations(read_observations)
    before_content = files.get(path)
    before_exists = path in files or path in known_paths
    after_content: Optional[str]
    after_exists = True
    command = str(record.arguments.get("command") or "")

    if command == "create":
        after_content = str(record.arguments.get("file_text") or record.arguments.get("content") or "")
    elif command == "str_replace":
        old = str(record.arguments.get("old_str") or "")
        new = str(record.arguments.get("new_str") or "")
        if before_content is None:
            read_observations.pop(path, None)
            audit.append(_audit(record, "edit_without_known_before_content", path=path))
            return None
        if not old:
            audit.append(_audit(record, "edit_missing_context", path=path))
            return None
        if old not in before_content:
            audit.append(_audit(record, "edit_context_not_found", path=path))
            return None
        after_content = before_content.replace(old, new, 1)
    elif command == "insert":
        new = str(record.arguments.get("new_str") or "")
        if before_content is None:
            read_observations.pop(path, None)
            audit.append(_audit(record, "edit_without_known_before_content", path=path))
            return None
        after_content = _insert_at_line(before_content, int(record.arguments.get("insert_line") or 0), new)
    else:
        return None

    files[path] = after_content or ""
    known_paths.add(path)
    read_observations.pop(path, None)
    return EditEvent(
        op_type=f"str_replace_editor.{command}",
        file_path=path,
        before_content=before_content,
        after_content=after_content,
        before_exists=before_exists,
        after_exists=after_exists,
        message_idx=record.message_idx,
        response_msg_idx=record.response_msg_idx,
        tool_call_idx=record.call_idx,
        tool_call_id=record.call_id,
        snapshot_before=before_snapshot,
        snapshot_after=dict(files),
        snapshot_paths_before=before_paths,
        snapshot_paths_after=sorted(known_paths),
        read_observations_before=before_read_observations,
        read_observations_after=_sorted_read_observations(read_observations),
    )


def _str_replace_editor_succeeded(record: ToolCallRecord) -> bool:
    text = record.response_text.strip().lower()
    if not text:
        return False
    if text.startswith("error:") or "no occurrences of" in text:
        return False
    return any(
        marker in text
        for marker in (
            "file created successfully",
            "has been edited",
            "the file ",
            "the command completed with exit code 0",
        )
    )


def _looks_like_shell_write(record: ToolCallRecord) -> bool:
    cmd = str(record.arguments.get("command") or "")
    return any(token in cmd for token in (">", ">>", "tee ", "cat <<", "python - <<"))


def _audit(record: ToolCallRecord, reason: str, **extra: object) -> JsonDict:
    out: JsonDict = {
        "message_idx": record.message_idx,
        "tool_call_idx": record.call_idx,
        "tool_name": record.name,
        "reason": reason,
    }
    out.update(extra)
    return out


def _read_observation(record: ToolCallRecord, path: str, payload: Mapping[str, object]) -> JsonDict:
    return {
        "path": path,
        "message_idx": record.message_idx,
        "response_msg_idx": record.response_msg_idx,
        "tool_call_idx": record.call_idx,
        "arguments": dict(record.arguments) or {"path": path},
        "response_payload": dict(payload),
    }


def _update_read_observation_for_edit(
    read_observations: Dict[str, JsonDict],
    record: ToolCallRecord,
    path: str,
    context: str,
    replacement: str,
) -> bool:
    observation = read_observations.get(path)
    if not observation:
        return False
    payload = observation.get("response_payload")
    if not isinstance(payload, Mapping):
        return False
    file_obj = payload.get("file")
    if not isinstance(file_obj, Mapping):
        return False
    raw_content = str(file_obj.get("content") or "")
    if context in raw_content:
        updated_content = raw_content.replace(context, replacement, 1)
    else:
        decoded, _is_full = decode_read_file_content(raw_content, payload)
        if context not in decoded:
            return False
        updated_content = decoded.replace(context, replacement, 1)

    updated_file = dict(file_obj)
    updated_file["content"] = updated_content
    updated_payload = dict(payload)
    updated_payload["file"] = updated_file
    updated_observation = dict(observation)
    updated_observation["response_payload"] = updated_payload
    updated_observation["updated_by_edit"] = {
        "message_idx": record.message_idx,
        "response_msg_idx": record.response_msg_idx,
        "tool_call_idx": record.call_idx,
    }
    read_observations[path] = updated_observation
    return True


def _sorted_read_observations(read_observations: Mapping[str, JsonDict]) -> List[JsonDict]:
    return [
        dict(item)
        for item in sorted(
            read_observations.values(),
            key=lambda item: (
                int(item.get("message_idx") or -1),
                str(item.get("path") or ""),
            ),
        )
    ]


def normalize_project_path(path: str) -> str:
    cleaned = path.strip()
    match = _WORKSPACE_PATH_RE.match(cleaned)
    if match:
        cleaned = match.group(1)
    cleaned = cleaned.lstrip("/")
    return cleaned or "."


def _decode_str_replace_view(text: str) -> Optional[str]:
    if "cat -n" not in text or "on a snippet" in text:
        return None
    lines: List[str] = []
    saw_numbered = False
    started = False
    for raw in text.splitlines():
        if not started:
            if raw.rstrip().endswith(":"):
                started = True
            continue
        match = _CAT_NUMBERED_LINE_RE.match(raw)
        if match:
            saw_numbered = True
            lines.append(match.group(1))
            continue
        if raw.startswith("[") or raw.startswith("---"):
            break
    if not saw_numbered:
        return "" if started else None
    return "\n".join(lines)


def _parse_str_replace_directory_view(text: str) -> List[str]:
    if "files and directories" not in text:
        return []
    paths: List[str] = []
    for raw in text.splitlines():
        item = raw.strip()
        if not item or item.startswith("Here's "):
            continue
        if not item.startswith("/"):
            continue
        path = normalize_project_path(item)
        if path and path != ".":
            paths.append(path)
    return sorted(set(paths))


def _insert_at_line(content: str, insert_line: int, new_text: str) -> str:
    lines = content.splitlines()
    if insert_line <= 0:
        out = [new_text.rstrip("\n")] + lines
    elif insert_line >= len(lines):
        out = lines + [new_text.rstrip("\n")]
    else:
        out = lines[:insert_line] + [new_text.rstrip("\n")] + lines[insert_line:]
    return "\n".join(out)


def event_to_json(event: EditEvent, *, include_snapshots: bool = True) -> JsonDict:
    data: JsonDict = {
        "op_type": event.op_type,
        "file_path": event.file_path,
        "before_exists": event.before_exists,
        "after_exists": event.after_exists,
        "message_idx": event.message_idx,
        "response_msg_idx": event.response_msg_idx,
        "tool_call_idx": event.tool_call_idx,
        "tool_call_id": event.tool_call_id,
        "warnings": event.warnings,
    }
    if include_snapshots:
        data["snapshot_before"] = event.snapshot_before
        data["snapshot_after"] = event.snapshot_after
        data["read_observations_before"] = event.read_observations_before
        data["read_observations_after"] = event.read_observations_after
    return data


def dumps_json(data: object) -> str:
    return json.dumps(data, ensure_ascii=False, sort_keys=True)

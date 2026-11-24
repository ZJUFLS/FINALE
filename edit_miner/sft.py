from __future__ import annotations

import json
import hashlib
import random
from typing import Any, Dict, List, Mapping, Optional, Set, Tuple

from .base5w import content_to_text, system_prompt_from_messages
from .types import FileUnit, JsonDict


def build_sft_row(unit: FileUnit, *, tool_diversity_seed: Optional[int] = None) -> JsonDict:
    if not unit.generated_query:
        raise ValueError(f"Unit {unit.unit_id} is missing generated_query")
    messages_with_masks: List[JsonDict] = []
    system_prompt = _unit_system_prompt(unit)
    if system_prompt:
        messages_with_masks.append({"role": "system", "content": system_prompt, "loss_mask": 0})
    messages_with_masks.append({"role": "user", "content": unit.generated_query, "loss_mask": 0})
    messages_with_masks.extend(build_context_messages_for_unit(unit))
    messages_with_masks.extend(_target_messages_with_masks(unit.target_messages))
    messages_with_masks = [_normalize_message_content(m) for m in messages_with_masks]
    prompt = [_strip_loss_mask(m) for m in messages_with_masks]
    labels = [int(m.get("loss_mask") or 0) for m in messages_with_masks]
    source_name = unit.source_name or "webdev_ready"
    meta = dict(unit.row_meta.get("meta") or {})
    meta.update(
        {
            "schema_version": "EB5",
            "editminer_source": source_name,
            "editminer_source_path": unit.source_path,
            "editminer_unit_id": unit.unit_id,
            "editminer_unit_type": unit.unit_type,
            "editminer_target_files": unit.target_files,
            "editminer_line_no": unit.line_no,
        }
    )
    row = {
        "data_id": _sft_data_id(unit),
        "tools": [_normalize_tool_def(tool) for tool in unit.raw_tools if isinstance(tool, Mapping)],
        "examples": unit.row_meta.get("examples") or [],
        "agent_storage": unit.row_meta.get("agent_storage") or "",
        "options": unit.row_meta.get("options") or {},
        "ignored_key": unit.row_meta.get("ignored_key") or "",
        "category": f"editminer_{source_name}",
        "meta": meta,
        "prompt": prompt,
        "labels": labels,
        "candidates": [[{"role": "assistant", "content": _content_parts("Done.")}]],
        "scores": [],
        "pair_list": [],
        "verifier": [],
        "reward_shaping": {},
        "unit_id": unit.unit_id,
        "unit_type": unit.unit_type,
        "source_data_id": unit.data_id,
        "line_no": unit.line_no,
        "target_files": unit.target_files,
        "messages": messages_with_masks,
        "generated_query": unit.generated_query,
        "validation_signal": unit.validation_signal,
    }
    if tool_diversity_seed is not None:
        row, _stats = diversify_sft_row_tools(row, seed=tool_diversity_seed)
    return row


def diversify_sft_row_tools(row: Mapping[str, Any], *, seed: int) -> Tuple[JsonDict, JsonDict]:
    copied = dict(row)
    tools = copied.get("tools")
    if not isinstance(tools, list) or not tools:
        return copied, _tool_diversity_stats(row, tools_before=0, tools_after=0, status="no_tools")

    used_names, unresolved_calls = prompt_tool_names(copied.get("prompt"))
    if unresolved_calls:
        return copied, _tool_diversity_stats(
            row,
            tools_before=len(tools),
            tools_after=len(tools),
            status="skip_unresolved_tool_call_name",
            used_names=used_names,
            unresolved_tool_calls=unresolved_calls,
        )

    removable_indices: List[int] = []
    unnamed_tool_defs = 0
    for idx, tool in enumerate(tools):
        name = tool_object_name(tool)
        if not name:
            unnamed_tool_defs += 1
            continue
        if name not in used_names:
            removable_indices.append(idx)

    if not removable_indices:
        return copied, _tool_diversity_stats(
            row,
            tools_before=len(tools),
            tools_after=len(tools),
            status="no_unused_tools",
            used_names=used_names,
            unnamed_tool_defs=unnamed_tool_defs,
        )

    rng = random.Random(_tool_diversity_seed(seed, copied))
    drop_count = rng.randint(0, len(removable_indices))
    drop_indices = set(rng.sample(removable_indices, drop_count)) if drop_count else set()
    copied["tools"] = [tool for idx, tool in enumerate(tools) if idx not in drop_indices]
    return copied, _tool_diversity_stats(
        row,
        tools_before=len(tools),
        tools_after=len(copied["tools"]),
        status="ok",
        used_names=used_names,
        unnamed_tool_defs=unnamed_tool_defs,
        unused_tools=len(removable_indices),
        dropped_tools=drop_count,
    )


def prompt_tool_names(prompt: Any) -> Tuple[Set[str], int]:
    names: Set[str] = set()
    unresolved = 0
    if not isinstance(prompt, list):
        return names, unresolved
    for msg in prompt:
        if not isinstance(msg, Mapping):
            continue
        calls = msg.get("tool_calls") or []
        if not isinstance(calls, list):
            continue
        for call in calls:
            name = tool_object_name(call)
            if name:
                names.add(name)
            else:
                unresolved += 1
    return names, unresolved


def tool_object_name(value: Any) -> str:
    if not isinstance(value, Mapping):
        return ""
    name = _tool_name_from_mapping(value)
    if name:
        return name
    for key in ("function", "function_call", "functionCall", "tool", "tool_call", "toolCall"):
        nested = value.get(key)
        if isinstance(nested, str) and nested.strip():
            return nested.strip()
        if isinstance(nested, Mapping):
            name = _tool_name_from_mapping(nested)
            if name:
                return name
    return ""


def _tool_name_from_mapping(value: Mapping[str, Any]) -> str:
    for key in ("name", "tool_name", "function_name"):
        raw = value.get(key)
        if isinstance(raw, str) and raw.strip():
            return raw.strip()
    return ""


def row_tools_cover_prompt(row: Mapping[str, Any]) -> Tuple[bool, List[str], int]:
    used_names, unresolved_calls = prompt_tool_names(row.get("prompt"))
    if unresolved_calls:
        return False, [], unresolved_calls
    tool_names = {
        name
        for tool in row.get("tools") or []
        for name in [tool_object_name(tool)]
        if name
    }
    missing = sorted(name for name in used_names if name not in tool_names)
    return not missing, missing, 0


def _tool_diversity_seed(seed: int, row: Mapping[str, Any]) -> int:
    payload = "|".join(
        str(row.get(key) or "")
        for key in ("data_id", "source_data_id", "unit_id", "line_no")
    )
    digest = hashlib.sha256(f"{seed}|{payload}".encode("utf-8")).hexdigest()
    return int(digest[:16], 16)


def _tool_diversity_stats(
    row: Mapping[str, Any],
    *,
    tools_before: int,
    tools_after: int,
    status: str,
    used_names: Optional[Set[str]] = None,
    unresolved_tool_calls: int = 0,
    unnamed_tool_defs: int = 0,
    unused_tools: int = 0,
    dropped_tools: int = 0,
) -> JsonDict:
    return {
        "status": status,
        "data_id": row.get("data_id") or "",
        "unit_id": row.get("unit_id") or "",
        "source_data_id": row.get("source_data_id") or "",
        "tools_before": tools_before,
        "tools_after": tools_after,
        "used_tool_names": sorted(used_names or set()),
        "unresolved_tool_calls": unresolved_tool_calls,
        "unnamed_tool_defs": unnamed_tool_defs,
        "unused_tools": unused_tools,
        "dropped_tools": dropped_tools,
    }


def build_context_messages_for_unit(unit: FileUnit) -> List[JsonDict]:
    return build_synthetic_context_messages(
        unit.context_snapshot,
        unit.context_paths,
        unit.context_read_observations,
        tool_style=_context_tool_style(unit),
        workspace_root=_infer_workspace_root(unit),
    )


def build_synthetic_context_messages(
    snapshot: Mapping[str, str],
    paths: Optional[List[str]] = None,
    read_observations: Optional[List[Mapping[str, Any]]] = None,
    *,
    tool_style: str = "webdev",
    workspace_root: Optional[str] = None,
) -> List[JsonDict]:
    if tool_style == "str_replace_editor":
        return build_str_replace_editor_context_messages(
            snapshot,
            paths,
            read_observations,
            workspace_root=workspace_root,
        )
    if tool_style == "none":
        return []

    listed_paths = set(paths if paths is not None else snapshot)
    listed_paths.update(snapshot)
    for observation in read_observations or []:
        path = str(observation.get("path") or "")
        if path:
            listed_paths.add(path)
    paths = sorted(listed_paths)
    read_paths = [path for path in paths if path in snapshot]
    allow_list = tool_style in {"webdev", "webdev_list_only"}
    allow_read = tool_style in {"webdev", "webdev_read_only"}
    messages: List[JsonDict] = []
    if allow_list:
        messages.extend(
            [
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{"name": "list_files", "arguments": {}}],
                    "loss_mask": 0,
                },
                {
                    "role": "tool",
                    "content": json.dumps(
                        {"status": "success", "files": [{"path": p} for p in paths]},
                        ensure_ascii=False,
                    ),
                    "loss_mask": 0,
                },
            ]
        )

    read_requests: List[JsonDict] = [
        {
            "arguments": {"path": path},
            "response_payload": {
                "status": "success",
                "file": {
                    "path": path,
                    "contentType": "text/plain",
                    "content": snapshot[path],
                },
            },
        }
        for path in read_paths
    ]
    for observation in sorted(
        read_observations or [],
        key=lambda item: (
            int(item.get("message_idx") or -1),
            str(item.get("path") or ""),
        ),
    ):
        path = str(observation.get("path") or "")
        if not path or path in snapshot:
            continue
        args = dict(observation.get("arguments") or {"path": path})
        payload = dict(observation.get("response_payload") or {})
        read_requests.append({"arguments": args, "response_payload": payload})

    if allow_read and read_requests:
        messages.append(
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"name": "read_file", "arguments": request["arguments"]}
                    for request in read_requests
                ],
                "loss_mask": 0,
            }
        )
        for request in read_requests:
            messages.append(
                {
                    "role": "tool",
                    "content": json.dumps(request["response_payload"], ensure_ascii=False),
                    "loss_mask": 0,
                }
            )
    return messages


def build_str_replace_editor_context_messages(
    snapshot: Mapping[str, str],
    paths: Optional[List[str]] = None,
    read_observations: Optional[List[Mapping[str, Any]]] = None,
    *,
    workspace_root: Optional[str] = None,
) -> List[JsonDict]:
    root = (workspace_root or "/workspace/app").rstrip("/")
    listed_paths = set(paths if paths is not None else snapshot)
    listed_paths.update(snapshot)
    for observation in read_observations or []:
        path = str(observation.get("path") or "")
        if path:
            listed_paths.add(path)
    sorted_paths = sorted(p for p in listed_paths if p and p != ".")
    messages: List[JsonDict] = [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "ctx_list_0",
                    "name": "str_replace_editor",
                    "arguments": {"command": "view", "path": root},
                }
            ],
            "loss_mask": 0,
        },
        {
            "role": "tool",
            "tool_call_id": "ctx_list_0",
            "content": _format_str_replace_directory_view(root, sorted_paths),
            "loss_mask": 0,
        },
    ]

    read_requests: List[JsonDict] = [
        {
            "id": f"ctx_read_{idx}",
            "arguments": {"command": "view", "path": _workspace_path(root, path)},
            "response_text": _format_str_replace_file_view(root, path, snapshot[path]),
        }
        for idx, path in enumerate(path for path in sorted_paths if path in snapshot)
    ]
    for idx, observation in enumerate(
        sorted(
            read_observations or [],
            key=lambda item: (
                int(item.get("message_idx") or -1),
                str(item.get("path") or ""),
            ),
        ),
        start=len(read_requests),
    ):
        path = str(observation.get("path") or "")
        if not path or path in snapshot:
            continue
        args = dict(observation.get("arguments") or {"command": "view", "path": _workspace_path(root, path)})
        args.setdefault("command", "view")
        if "path" in args:
            args["path"] = _workspace_path(root, _project_relative_path(str(args["path"])))
        payload = dict(observation.get("response_payload") or {})
        file_obj = payload.get("file") if isinstance(payload.get("file"), Mapping) else {}
        response_text = str(file_obj.get("content") or payload.get("content") or "")
        read_requests.append(
            {
                "id": f"ctx_read_{idx}",
                "arguments": args,
                "response_text": response_text,
            }
        )

    if read_requests:
        messages.append(
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": request["id"],
                        "name": "str_replace_editor",
                        "arguments": request["arguments"],
                    }
                    for request in read_requests
                ],
                "loss_mask": 0,
            }
        )
        for request in read_requests:
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": request["id"],
                    "content": request["response_text"],
                    "loss_mask": 0,
                }
            )
    return messages


def _target_messages_with_masks(messages: List[Mapping[str, Any]]) -> List[JsonDict]:
    out: List[JsonDict] = []
    for msg in messages:
        role = str(msg.get("role") or "")
        copied = _strip_private_fields(msg)
        if role == "assistant":
            copied["loss_mask"] = 1
        else:
            copied["loss_mask"] = 0
        out.append(copied)
    return out


def _unit_system_prompt(unit: FileUnit) -> str:
    value = unit.row_meta.get("system_prompt")
    if isinstance(value, str) and value.strip():
        return value.strip()
    return system_prompt_from_messages(unit.raw_messages)


def _strip_loss_mask(msg: Mapping[str, Any]) -> JsonDict:
    copied = _strip_private_fields(msg)
    copied.pop("loss_mask", None)
    return copied


def _strip_private_fields(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {
            str(k): _strip_private_fields(v)
            for k, v in value.items()
            if k != "reasoning_content"
        }
    if isinstance(value, list):
        return [_strip_private_fields(item) for item in value]
    return value


def _normalize_message_content(msg: Mapping[str, Any]) -> JsonDict:
    copied = dict(msg)
    copied["content"] = _content_parts(copied.get("content"))
    return copied


def _content_parts(content: Any) -> List[JsonDict]:
    if content is None:
        return []
    if isinstance(content, list):
        parts: List[JsonDict] = []
        for item in content:
            if isinstance(item, Mapping) and item.get("type"):
                parts.append(dict(item))
            else:
                text = content_to_text([item])
                if text:
                    parts.append({"type": "text", "text": text})
        return parts
    if isinstance(content, str):
        return [{"type": "text", "text": content}] if content else []
    return [{"type": "text", "text": json.dumps(content, ensure_ascii=False)}]


def _normalize_tool_def(tool: Mapping[str, Any]) -> JsonDict:
    if isinstance(tool.get("function"), Mapping):
        function = dict(tool["function"])
    else:
        function = {
            str(k): v
            for k, v in tool.items()
            if k not in {"type", "function"}
        }
    name = str(function.get("name") or tool.get("name") or "")
    if name:
        function["name"] = name
    function.setdefault("description", "")
    parameters = function.get("parameters")
    if not isinstance(parameters, Mapping):
        parameters = {"type": "object", "properties": {}, "required": []}
    else:
        parameters = dict(parameters)
        parameters.setdefault("type", "object")
        if not isinstance(parameters.get("properties"), Mapping):
            parameters["properties"] = {}
        else:
            parameters["properties"] = dict(parameters["properties"])
        if not isinstance(parameters.get("required"), list):
            parameters["required"] = []
    function["parameters"] = parameters
    if "strict" not in function:
        function["strict"] = len(parameters.get("properties") or {}) == len(parameters.get("required") or [])
    return {"type": "function", "function": function}


def _sft_data_id(unit: FileUnit) -> str:
    payload = f"{unit.source_name}|{unit.data_id}|{unit.unit_id}|{unit.generated_query}"
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]
    return f"editminer-{digest}"


def _context_tool_style(unit: FileUnit) -> str:
    names = _tool_names(unit.raw_tools)
    if not names:
        return "webdev"
    if unit.source_name.startswith("miaoda") or ("str_replace_editor" in names and "read_file" not in names):
        return "str_replace_editor"
    if {"list_files", "read_file"}.issubset(names):
        return "webdev"
    if "list_files" in names:
        return "webdev_list_only"
    if "read_file" in names:
        return "webdev_read_only"
    return "none"


def _tool_names(tools: List[Mapping[str, Any]]) -> set[str]:
    names: set[str] = set()
    for tool in tools:
        name = tool.get("name")
        if not name and isinstance(tool.get("function"), Mapping):
            name = tool["function"].get("name")
        if name:
            names.add(str(name))
    return names


def _infer_workspace_root(unit: FileUnit) -> Optional[str]:
    for msg in unit.target_messages:
        calls = msg.get("tool_calls") or []
        if not isinstance(calls, list):
            continue
        for call in calls:
            if not isinstance(call, Mapping):
                continue
            args = call.get("arguments") or {}
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    args = {}
            if not isinstance(args, Mapping):
                continue
            path = str(args.get("path") or "")
            marker = "/workspace/app-"
            if marker in path:
                parts = path.split("/")
                for idx, part in enumerate(parts):
                    if part.startswith("app-"):
                        return "/" + "/".join(parts[1 : idx + 1])
    return None


def _format_str_replace_directory_view(root: str, paths: List[str]) -> str:
    full_paths = [root] + [_workspace_path(root, path) for path in paths]
    return (
        f"Here's the files and directories up to 2 levels deep in {root}, excluding hidden:\n"
        + "\n".join(full_paths)
    )


def _format_str_replace_file_view(root: str, path: str, content: str) -> str:
    numbered = "\n".join(f"{idx:6d} {line}" for idx, line in enumerate(content.splitlines(), 1))
    return f"Here's the result of running `cat -n` on the file: {_workspace_path(root, path)}:\n{numbered}"


def _workspace_path(root: str, path: str) -> str:
    rel = _project_relative_path(path)
    if not rel or rel == ".":
        return root
    return f"{root}/{rel.lstrip('/')}"


def _project_relative_path(path: str) -> str:
    cleaned = path.strip()
    marker = "/workspace/app-"
    if cleaned.startswith(marker):
        parts = cleaned.split("/")
        for idx, part in enumerate(parts):
            if part.startswith("app-"):
                return "/".join(parts[idx + 1 :]) or "."
    return cleaned.lstrip("/") or "."

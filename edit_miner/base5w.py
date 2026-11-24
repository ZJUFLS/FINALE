from __future__ import annotations

import json
import random
import re
from pathlib import Path
from typing import Any, Iterable, List, Mapping, Optional, Tuple

from .types import JsonDict


_CHATML_START_RE = re.compile(r"<\|im_start\|>([a-zA-Z_]+)\n(.*?)(?=<\|im_start\|>|$)", re.DOTALL)
_THINK_RE = re.compile(r"<think>\s*(.*?)\s*</think>", re.DOTALL)
_RESPONSE_RE = re.compile(r"<response>\s*(.*?)\s*</response>", re.DOTALL)
_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)
_TOOL_OUTPUT_RE = re.compile(r"<tool_output>\s*(.*?)\s*</tool_output>", re.DOTALL)


def iter_selected_rows(
    input_path: str | Path,
    *,
    limit: Optional[int] = None,
    sample_size: Optional[int] = None,
    seed: int = 0,
) -> Iterable[Tuple[int, JsonDict]]:
    """Stream JSONL rows, optionally using reservoir sampling."""
    path = Path(input_path)
    if sample_size is None or sample_size <= 0:
        with path.open(encoding="utf-8") as f:
            for line_no, line in enumerate(f, 1):
                if limit is not None and line_no > limit:
                    break
                yield line_no, json.loads(line)
        return

    rng = random.Random(seed)
    reservoir: List[Tuple[int, str]] = []
    seen = 0
    with path.open(encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if limit is not None and line_no > limit:
                break
            seen += 1
            if len(reservoir) < sample_size:
                reservoir.append((line_no, line))
                continue
            j = rng.randint(1, seen)
            if j <= sample_size:
                reservoir[j - 1] = (line_no, line)

    for line_no, line in sorted(reservoir):
        yield line_no, json.loads(line)


def full_messages(row: Mapping[str, Any]) -> List[JsonDict]:
    if isinstance(row.get("src"), list) and isinstance(row.get("tgt"), list):
        return parse_chatml_fragments(_interleaved_fragments(row.get("src") or [], row.get("tgt") or []))

    raw_messages = row.get("messages")
    if isinstance(raw_messages, list) and raw_messages:
        messages = [m for m in raw_messages if isinstance(m, Mapping)]
        if any("<|im_start|>" in content_to_text(m.get("content")) for m in messages):
            return parse_chatml_fragments(content_to_text(m.get("content")) for m in messages)
        return [dict(m) for m in messages]

    messages = [m for m in row.get("prompt") or [] if isinstance(m, Mapping)]
    candidates = row.get("candidates") or []
    if candidates:
        first = candidates[0]
        if isinstance(first, list):
            messages.extend(m for m in first if isinstance(m, Mapping))
        elif isinstance(first, Mapping):
            messages.append(first)
    return [dict(m) for m in messages]


def parse_chatml_fragments(fragments: Iterable[Any]) -> List[JsonDict]:
    text = "".join(content_to_text(fragment) for fragment in fragments)
    out: List[JsonDict] = []
    for role, body in _CHATML_START_RE.findall(text):
        body = body.replace("<|im_end|>", "").strip()
        if not body and role != "assistant":
            continue
        if role == "assistant":
            out.append(_parse_chatml_assistant(body))
        elif role == "tool":
            out.extend(_parse_chatml_tool(body))
        else:
            out.append({"role": role, "content": body})
    return _dedupe_adjacent_empty_assistant(out)


def _interleaved_fragments(src: List[Any], tgt: List[Any]) -> Iterable[Any]:
    n = max(len(src), len(tgt))
    for idx in range(n):
        if idx < len(src):
            yield src[idx]
        if idx < len(tgt):
            yield tgt[idx]


def _parse_chatml_assistant(body: str) -> JsonDict:
    reasoning = "\n\n".join(match.strip() for match in _THINK_RE.findall(body) if match.strip())
    responses = [match.strip() for match in _RESPONSE_RE.findall(body) if match.strip()]
    content = "\n\n".join(responses)
    if not content:
        content = _strip_assistant_markup(body).strip()
    calls: List[JsonDict] = []
    for call_idx, raw in enumerate(_TOOL_CALL_RE.findall(body)):
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if not isinstance(parsed, Mapping):
            continue
        name = str(parsed.get("name") or (parsed.get("function") or {}).get("name") or "")
        arguments = parsed.get("arguments")
        if arguments is None and isinstance(parsed.get("function"), Mapping):
            arguments = parsed["function"].get("arguments")
        calls.append(
            {
                "id": str(parsed.get("id") or f"call_{call_idx}"),
                "name": name,
                "arguments": _parse_tool_arguments(arguments),
            }
        )
    message: JsonDict = {"role": "assistant", "content": content}
    if reasoning:
        message["reasoning_content"] = reasoning
    if calls:
        message["tool_calls"] = calls
    return message


def _parse_chatml_tool(body: str) -> List[JsonDict]:
    outputs = _TOOL_OUTPUT_RE.findall(body)
    if not outputs:
        return [{"role": "tool", "content": body.strip()}]
    return [{"role": "tool", "content": output.strip()} for output in outputs]


def _parse_tool_arguments(arguments: Any) -> JsonDict:
    if isinstance(arguments, Mapping):
        return dict(arguments)
    if isinstance(arguments, str):
        try:
            parsed = json.loads(arguments)
        except json.JSONDecodeError:
            return {}
        return dict(parsed) if isinstance(parsed, Mapping) else {}
    return {}


def _strip_assistant_markup(body: str) -> str:
    body = _THINK_RE.sub("", body)
    body = _RESPONSE_RE.sub(lambda m: m.group(1), body)
    body = _TOOL_CALL_RE.sub("", body)
    return body


def _dedupe_adjacent_empty_assistant(messages: List[JsonDict]) -> List[JsonDict]:
    out: List[JsonDict] = []
    for msg in messages:
        if (
            msg.get("role") == "assistant"
            and not str(msg.get("content") or "").strip()
            and not msg.get("tool_calls")
        ):
            continue
        out.append(msg)
    return out


def content_to_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: List[str] = []
        for item in content:
            if isinstance(item, Mapping):
                if item.get("type") == "text":
                    parts.append(str(item.get("text") or ""))
                elif item.get("text") is not None:
                    parts.append(str(item.get("text") or ""))
            elif item is not None:
                parts.append(str(item))
        return "\n".join(p for p in parts if p)
    if content is None:
        return ""
    return str(content)


def first_user_query(messages: List[Mapping[str, Any]]) -> str:
    for msg in messages:
        if msg.get("role") == "user":
            return content_to_text(msg.get("content")).strip()
    return ""


def system_prompt_from_messages(messages: List[Mapping[str, Any]]) -> str:
    parts: List[str] = []
    for msg in messages:
        if msg.get("role") != "system":
            continue
        text = content_to_text(msg.get("content")).strip()
        if text:
            parts.append(text)
    return "\n\n".join(parts).strip()


def message_text(msg: Mapping[str, Any]) -> str:
    return content_to_text(msg.get("content")).strip()

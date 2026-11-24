from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from typing import Dict, Iterable, List, Mapping, Optional, Tuple

from .base5w import first_user_query, full_messages, system_prompt_from_messages
from .events import detect_validation_signal, tool_arguments, tool_call_path, tool_call_writes, tool_name
from .replay import normalize_project_path, replay_row
from .types import EditEvent, FileUnit, JsonDict


def mine_row(
    row: Mapping[str, object],
    *,
    line_no: int,
    merge_spans: bool = True,
) -> Tuple[List[FileUnit], List[JsonDict]]:
    if row.get("category") not in {None, "tool_calling"}:
        return [], [{"line_no": line_no, "reason": "non_tool_calling_category"}]

    messages = full_messages(row)
    replay = replay_row(messages)
    if not replay.events:
        return [], [{"line_no": line_no, "reason": "no_replayable_edit_events", "audit": replay.audit}]

    file_units, unit_audit = _mine_file_units(
        data_id=_source_id(row, line_no),
        line_no=line_no,
        messages=messages,
        events=replay.events,
        final_files=replay.final_files,
        source_name=str(row.get("_editminer_source_name") or ""),
        source_path=str(row.get("_editminer_source_path") or ""),
        raw_tools=_raw_tools(row.get("tools")),
        row_meta=_row_meta(row, messages),
    )
    merged = (
        merge_overlapping_spans(merge_identical_spans(file_units))
        if merge_spans
        else file_units
    )
    closed_units, closure_audit = filter_write_closed_units(merged)
    audit = [{"line_no": line_no, **item} for item in replay.audit + unit_audit + closure_audit]
    return closed_units, audit


def _mine_file_units(
    *,
    data_id: str,
    line_no: int,
    messages: List[JsonDict],
    events: List[EditEvent],
    final_files: Dict[str, str],
    source_name: str = "",
    source_path: str = "",
    raw_tools: Optional[List[JsonDict]] = None,
    row_meta: Optional[JsonDict] = None,
) -> Tuple[List[FileUnit], List[JsonDict]]:
    by_file: Dict[str, List[Tuple[int, EditEvent]]] = defaultdict(list)
    for idx, event in enumerate(events):
        by_file[event.file_path].append((idx, event))

    units: List[FileUnit] = []
    audit: List[JsonDict] = []
    for path, file_events in by_file.items():
        final = final_files.get(path)
        if final is None:
            continue
        final_hash = _hash(final)
        end_pos = _earliest_stable_final_pos(file_events, final_hash)
        if end_pos is None:
            continue
        first_idx, first = file_events[0]
        end_idx, end = file_events[end_pos]

        anchor = _nearest_non_final_anchor(file_events, end_pos, final_hash)
        if anchor is None:
            context_event = _first_event_in_tool_block(events, end) or end
            context_snapshot = dict(context_event.snapshot_before)
            context_paths = list(context_event.snapshot_paths_before)
            context_read_observations = list(context_event.read_observations_before)
            start_msg = end.message_idx
            event_indices = [end_idx]
        else:
            anchor_pos, _anchor_idx, anchor_event = anchor
            anchor_block_end = _tool_block_end_msg(messages, anchor_event.message_idx)
            end_msg = _event_end_msg(end)
            if anchor_block_end >= end_msg:
                audit.append(
                    {
                        "reason": "skipped_unisolatable_same_tool_block",
                        "data_id": data_id,
                        "path": path,
                        "anchor_msg_idx": anchor_event.message_idx,
                        "target_start_msg_idx": anchor_event.message_idx,
                        "target_end_msg_idx": _tool_block_end_msg(messages, end.message_idx),
                    }
                )
                continue
            context_event = _latest_event_at_or_before_msg(events, anchor_block_end) or anchor_event
            context_snapshot = dict(context_event.snapshot_after)
            context_paths = list(context_event.snapshot_paths_after)
            context_read_observations = list(context_event.read_observations_after)
            start_msg = anchor_block_end + 1
            event_indices = [idx for idx, _ in file_events[anchor_pos + 1 : end_pos + 1]]

        if path in context_snapshot:
            unit_type = "Refine" if first.before_exists else "AddRepair"
        elif first.before_exists:
            audit.append(
                {
                    "reason": "skipped_unknown_before_content",
                    "data_id": data_id,
                    "path": path,
                    "target_start_msg_idx": start_msg,
                    "target_end_msg_idx": _event_end_msg(end),
                }
            )
            continue
        else:
            unit_type = "Add"
        end_msg = _tool_block_end_msg(messages, end.message_idx)
        if start_msg > end_msg:
            audit.append(
                {
                    "reason": "skipped_empty_tool_block_aligned_span",
                    "data_id": data_id,
                    "path": path,
                    "target_start_msg_idx": start_msg,
                    "target_end_msg_idx": end_msg,
                }
            )
            continue
        target_messages = messages[start_msg : end_msg + 1]
        unit_id = f"{line_no}:{path}:{start_msg}-{end_msg}"
        units.append(
            FileUnit(
                unit_id=unit_id,
                unit_type=unit_type,
                data_id=data_id,
                line_no=line_no,
                target_files=[path],
                context_snapshot=context_snapshot,
                context_paths=sorted(context_paths),
                target_start_msg_idx=start_msg,
                target_end_msg_idx=end_msg,
                event_indices=event_indices,
                raw_messages=messages,
                target_messages=target_messages,
                context_read_observations=context_read_observations,
                original_user_query=first_user_query(messages),
                validation_signal=detect_validation_signal(target_messages),
                source_name=source_name,
                source_path=source_path,
                raw_tools=raw_tools or [],
                row_meta=row_meta or {},
            )
        )
    return units, audit


def merge_identical_spans(units: List[FileUnit]) -> List[FileUnit]:
    groups: Dict[Tuple[int, int], List[FileUnit]] = defaultdict(list)
    for unit in units:
        groups[(unit.target_start_msg_idx, unit.target_end_msg_idx)].append(unit)

    out: List[FileUnit] = []
    for (_start, _end), group in sorted(groups.items()):
        if len(group) == 1:
            out.append(group[0])
            continue
        first = group[0]
        target_files = sorted({p for unit in group for p in unit.target_files})
        context_paths = sorted({p for unit in group for p in unit.context_paths})
        context_snapshot: Dict[str, str] = {}
        for unit in group:
            context_snapshot.update(unit.context_snapshot)
        context_read_observations = _merge_read_observations(
            unit.context_read_observations for unit in group
        )
        merged_type = "MultiFile" if len(target_files) > 1 else first.unit_type
        out.append(
            FileUnit(
                unit_id=f"{first.line_no}:multi:{first.target_start_msg_idx}-{first.target_end_msg_idx}",
                unit_type=merged_type,
                data_id=first.data_id,
                line_no=first.line_no,
                target_files=target_files,
                context_snapshot=context_snapshot,
                context_paths=context_paths,
                target_start_msg_idx=first.target_start_msg_idx,
                target_end_msg_idx=first.target_end_msg_idx,
                event_indices=sorted({i for unit in group for i in unit.event_indices}),
                raw_messages=first.raw_messages,
                target_messages=first.target_messages,
                context_read_observations=context_read_observations,
                original_user_query=first.original_user_query,
                validation_signal=first.validation_signal,
                source_name=first.source_name,
                source_path=first.source_path,
                raw_tools=first.raw_tools,
                row_meta=first.row_meta,
            )
        )
    return out


def merge_overlapping_spans(units: List[FileUnit]) -> List[FileUnit]:
    by_row: Dict[Tuple[str, int], List[FileUnit]] = defaultdict(list)
    for unit in units:
        by_row[(unit.data_id, unit.line_no)].append(unit)

    out: List[FileUnit] = []
    for _row_key, row_units in sorted(by_row.items(), key=lambda item: item[0]):
        ordered = sorted(row_units, key=lambda u: (u.target_start_msg_idx, u.target_end_msg_idx, u.unit_id))
        cluster: List[FileUnit] = []
        cluster_end = -1
        for unit in ordered:
            if not cluster or unit.target_start_msg_idx > cluster_end:
                if cluster:
                    out.append(_merge_unit_cluster(cluster))
                cluster = [unit]
                cluster_end = unit.target_end_msg_idx
                continue
            cluster.append(unit)
            cluster_end = max(cluster_end, unit.target_end_msg_idx)
        if cluster:
            out.append(_merge_unit_cluster(cluster))
    return out


def _merge_unit_cluster(cluster: List[FileUnit]) -> FileUnit:
    if len(cluster) == 1:
        return cluster[0]
    first = cluster[0]
    start = min(unit.target_start_msg_idx for unit in cluster)
    end = max(unit.target_end_msg_idx for unit in cluster)
    target_files = sorted({p for unit in cluster for p in unit.target_files})
    context_paths = sorted({p for unit in cluster for p in unit.context_paths})
    context_snapshot: Dict[str, str] = {}
    for unit in cluster:
        context_snapshot.update(unit.context_snapshot)
    context_read_observations = _merge_read_observations(
        unit.context_read_observations for unit in cluster
    )
    if first.raw_messages and end < len(first.raw_messages):
        target_messages = first.raw_messages[start : end + 1]
    else:
        target_messages = []
        seen = set()
        for unit in sorted(cluster, key=lambda u: (u.target_start_msg_idx, u.target_end_msg_idx)):
            for msg in unit.target_messages:
                key = json.dumps(msg, ensure_ascii=False, sort_keys=True)
                if key in seen:
                    continue
                seen.add(key)
                target_messages.append(msg)
    merged_type = "MultiFile" if len(target_files) > 1 else first.unit_type
    return FileUnit(
        unit_id=f"{first.line_no}:overlap:{start}-{end}",
        unit_type=merged_type,
        data_id=first.data_id,
        line_no=first.line_no,
        target_files=target_files,
        context_snapshot=context_snapshot,
        context_paths=context_paths,
        target_start_msg_idx=start,
        target_end_msg_idx=end,
        event_indices=sorted({i for unit in cluster for i in unit.event_indices}),
        raw_messages=first.raw_messages,
        target_messages=target_messages,
        context_read_observations=context_read_observations,
        original_user_query=first.original_user_query,
        validation_signal=first.validation_signal,
        source_name=first.source_name,
        source_path=first.source_path,
        raw_tools=first.raw_tools,
        row_meta=first.row_meta,
    )


def filter_write_closed_units(units: List[FileUnit]) -> Tuple[List[FileUnit], List[JsonDict]]:
    out: List[FileUnit] = []
    audit: List[JsonDict] = []
    for unit in units:
        write_paths = target_write_paths(unit)
        actual = set(write_paths)
        target = set(unit.target_files)
        if actual == target:
            out.append(unit)
            continue
        audit.append(
            {
                "reason": "filtered_non_closed_target_writes",
                "data_id": unit.data_id,
                "unit_id": unit.unit_id,
                "unit_type": unit.unit_type,
                "target_files": sorted(target),
                "actual_write_paths": sorted(actual),
                "extra_write_paths": sorted(actual - target),
                "missing_target_write_paths": sorted(target - actual),
                "target_write_call_count": len(write_paths),
                "target_start_msg_idx": unit.target_start_msg_idx,
                "target_end_msg_idx": unit.target_end_msg_idx,
            }
        )
    return out, audit


def target_write_paths(unit: FileUnit) -> List[str]:
    paths: List[str] = []
    for msg in unit.target_messages:
        if msg.get("role") != "assistant":
            continue
        calls = msg.get("tool_calls") or []
        if not isinstance(calls, list):
            continue
        for raw_call in calls:
            if not isinstance(raw_call, Mapping):
                continue
            name = tool_name(raw_call)
            args = tool_arguments(raw_call)
            if not tool_call_writes(name, args):
                continue
            path = normalize_project_path(tool_call_path(name, args))
            if path:
                paths.append(path)
    return paths


def unit_to_json(unit: FileUnit) -> JsonDict:
    return {
        "unit_id": unit.unit_id,
        "unit_type": unit.unit_type,
        "data_id": unit.data_id,
        "line_no": unit.line_no,
        "original_user_query": unit.original_user_query or first_user_query(unit.raw_messages),
        "target_files": unit.target_files,
        "context_snapshot": unit.context_snapshot,
        "context_paths": unit.context_paths or sorted(unit.context_snapshot),
        "target_start_msg_idx": unit.target_start_msg_idx,
        "target_end_msg_idx": unit.target_end_msg_idx,
        "event_indices": unit.event_indices,
        "target_messages": unit.target_messages,
        "context_read_observations": unit.context_read_observations,
        "generated_query": unit.generated_query,
        "query_notes": unit.query_notes,
        "query_status": unit.query_status,
        "leak_warnings": unit.leak_warnings,
        "validation_signal": unit.validation_signal,
        "audit_warnings": unit.audit_warnings,
        "source_name": unit.source_name,
        "source_path": unit.source_path,
        "raw_tools": unit.raw_tools,
        "row_meta": unit.row_meta,
    }


def unit_from_json(data: Mapping[str, object]) -> FileUnit:
    return FileUnit(
        unit_id=str(data["unit_id"]),
        unit_type=str(data["unit_type"]),
        data_id=str(data["data_id"]),
        line_no=int(data["line_no"]),
        target_files=[str(p) for p in data.get("target_files") or []],
        context_snapshot=dict(data.get("context_snapshot") or {}),
        context_paths=[str(p) for p in data.get("context_paths") or sorted((data.get("context_snapshot") or {}).keys())],
        target_start_msg_idx=int(data.get("target_start_msg_idx") or 0),
        target_end_msg_idx=int(data.get("target_end_msg_idx") or 0),
        event_indices=[int(i) for i in data.get("event_indices") or []],
        raw_messages=[],
        target_messages=[dict(m) for m in data.get("target_messages") or []],
        context_read_observations=[dict(m) for m in data.get("context_read_observations") or []],
        original_user_query=str(data.get("original_user_query") or ""),
        generated_query=str(data.get("generated_query") or ""),
        query_notes=str(data.get("query_notes") or ""),
        query_status=str(data.get("query_status") or "missing"),
        leak_warnings=[str(w) for w in data.get("leak_warnings") or []],
        validation_signal=str(data.get("validation_signal") or "n/a"),
        audit_warnings=[str(w) for w in data.get("audit_warnings") or []],
        source_name=str(data.get("source_name") or ""),
        source_path=str(data.get("source_path") or ""),
        raw_tools=[dict(t) for t in data.get("raw_tools") or [] if isinstance(t, Mapping)],
        row_meta=dict(data.get("row_meta") or {}),
    )


def _earliest_stable_final_pos(
    file_events: List[Tuple[int, EditEvent]],
    final_hash: str,
) -> Optional[int]:
    for pos, (_idx, event) in enumerate(file_events):
        if event.after_content is None or _hash(event.after_content) != final_hash:
            continue
        later = file_events[pos:]
        if all(e.after_content is not None and _hash(e.after_content) == final_hash for _i, e in later):
            return pos
    return None


def _nearest_non_final_anchor(
    file_events: List[Tuple[int, EditEvent]],
    end_pos: int,
    final_hash: str,
) -> Optional[Tuple[int, int, EditEvent]]:
    for pos in range(end_pos - 1, -1, -1):
        idx, event = file_events[pos]
        if event.after_content is None or _hash(event.after_content) != final_hash:
            return pos, idx, event
    return None


def _event_end_msg(event: EditEvent) -> int:
    return event.response_msg_idx if event.response_msg_idx is not None else event.message_idx


def _tool_block_end_msg(messages: List[JsonDict], assistant_msg_idx: int) -> int:
    end = assistant_msg_idx
    for idx in range(assistant_msg_idx + 1, len(messages)):
        if messages[idx].get("role") != "tool":
            break
        end = idx
    return end


def _latest_event_at_or_before_msg(events: List[EditEvent], msg_idx: int) -> Optional[EditEvent]:
    latest: Optional[EditEvent] = None
    for event in events:
        event_end = _event_end_msg(event)
        if event_end <= msg_idx and (latest is None or event_end >= _event_end_msg(latest)):
            latest = event
    return latest


def _first_event_in_tool_block(events: List[EditEvent], event: EditEvent) -> Optional[EditEvent]:
    candidates = [
        item
        for item in events
        if item.message_idx == event.message_idx
        and _event_end_msg(item) <= _event_end_msg(event)
    ]
    if not candidates:
        return None
    return min(candidates, key=lambda item: (item.tool_call_idx, _event_end_msg(item)))


def _hash(text: str) -> str:
    normalized = text.replace("\r\n", "\n").rstrip()
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def _source_id(row: Mapping[str, object], line_no: int) -> str:
    direct = row.get("data_id") or row.get("eng_data_id")
    if direct:
        return str(direct)
    meta = row.get("meta")
    if isinstance(meta, Mapping):
        source_id = meta.get("source_id") or meta.get("source_base_id")
        if source_id:
            return str(source_id)
    return str(line_no)


def _raw_tools(value: object) -> List[JsonDict]:
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            return []
    if not isinstance(value, list):
        return []
    return [dict(item) for item in value if isinstance(item, Mapping)]


def _row_meta(row: Mapping[str, object], messages: Optional[List[Mapping[str, object]]] = None) -> JsonDict:
    keep = {}
    for key in ("examples", "agent_storage", "options", "ignored_key", "category", "meta"):
        value = row.get(key)
        if value is not None:
            keep[key] = value
    system_prompt = system_prompt_from_messages(messages or [])
    if system_prompt:
        keep["system_prompt"] = system_prompt
    return keep


def _merge_read_observations(groups: Iterable[List[JsonDict]]) -> List[JsonDict]:
    by_path: Dict[str, JsonDict] = {}
    for observations in groups:
        for item in observations:
            path = str(item.get("path") or "")
            if not path:
                continue
            current = by_path.get(path)
            if current is None or int(item.get("message_idx") or -1) >= int(current.get("message_idx") or -1):
                by_path[path] = dict(item)
    return [
        by_path[path]
        for path in sorted(
            by_path,
            key=lambda p: (
                int(by_path[p].get("message_idx") or -1),
                p,
            ),
        )
    ]


def write_jsonl(path: str, rows: Iterable[Mapping[str, object]]) -> int:
    count = 0
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
    return count

from __future__ import annotations

import json
import random
import re
import threading
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, TextIO, Tuple

from tqdm import tqdm

from .base5w import full_messages
from .events import iter_tool_call_records, tool_call_writes, tool_name
from .mining import mine_row, unit_from_json, unit_to_json
from .query import (
    OpenAICompatibleClient,
    check_query_leakage,
    generate_query_for_unit,
    load_llm_config,
)
from .sft import build_sft_row
from .types import FileUnit, JsonDict


@dataclass
class DatasetSource:
    name: str
    paths: List[Path]
    skipped_files: List[JsonDict] = field(default_factory=list)


def parse_sources(values: Optional[List[str]]) -> List[DatasetSource]:
    if not values:
        raise SystemExit("Provide --source name=/path/to/file_or_dir")
    grouped: Dict[str, List[Path]] = defaultdict(list)
    order: List[str] = []
    for value in values:
        if "=" not in value:
            raise SystemExit("--source must be formatted as name=/path/to/file_or_dir")
        name, path = value.split("=", 1)
        clean_name = name.strip()
        if clean_name not in grouped:
            order.append(clean_name)
        grouped[clean_name].append(Path(path.strip()))
    return [_build_source(name, grouped[name]) for name in order]


def run_build_dataset(args) -> JsonDict:
    sources = parse_sources(args.source)
    root = Path(args.output_root)
    root.mkdir(parents=True, exist_ok=True)
    stages = _expand_stages(args.stage)
    if args.final_total and "build-eb5-sft" in stages and "final-sft" not in stages:
        stages.append("final-sft")
    results: Dict[str, JsonDict] = {}
    for source in sources:
        _ensure_source_dirs(root, source.name)
        result: JsonDict = {
            "source": source.name,
            "paths": [str(path) for path in source.paths],
            "skipped_files": source.skipped_files,
        }
        if "preselect-rows" in stages:
            result["preselect_rows"] = preselect_rows(source, root, args)
        if "mine-units" in stages:
            result["mine_units"] = mine_units(source.name, root, args)
        if "filter-units" in stages:
            result["filter_units"] = filter_units(source.name, root, args)
        if "generate-queries" in stages:
            result["generate_queries"] = generate_queries(source.name, root, args)
        if "build-eb5-sft" in stages:
            result["build_eb5_sft"] = build_eb5_sft(source.name, root, args)
        results[source.name] = result
    final_result = None
    if "final-sft" in stages:
        final_result = finalize_sft(sources, root, args)
    output = {"output_root": str(root), "stages": stages, "sources": results}
    if final_result is not None:
        output["final_sft"] = final_result
    _write_json(root / "manifest.json", output)
    return output


def preselect_rows(source: DatasetSource, root: Path, args) -> JsonDict:
    out_dir = _source_dir(root, source.name) / "row_shards"
    manifest_path = _source_dir(root, source.name) / "manifests" / "preselect_rows.json"
    if args.resume and _manifest_done(manifest_path):
        return _read_json(manifest_path)
    _clear_jsonl_dir(out_dir)
    target_rows = int(args.preselect_rows or args.per_source_limit or 200)
    line_limit = int(args.per_source_scan_limit or args.per_source_limit or 5000)
    shard_size = max(1, int(args.row_shard_size or target_rows or 1))
    stats: Counter[str] = Counter()
    seen: set[str] = set()
    writer = _JsonlShardWriter(out_dir, "rows", shard_size)

    scanned_lines = 0
    files_scanned = 0
    progress = tqdm(total=line_limit, desc=f"preselect {source.name}")
    try:
        for input_path in source.paths:
            if scanned_lines >= line_limit or writer.count >= target_rows:
                break
            files_scanned += 1
            with input_path.open(encoding="utf-8") as f:
                for line_no, line in enumerate(f, 1):
                    if scanned_lines >= line_limit or writer.count >= target_rows:
                        break
                    scanned_lines += 1
                    progress.update(1)
                    row, reason = _load_candidate_row(line, source.name, input_path, line_no)
                    if row is None:
                        stats[reason] += 1
                        continue
                    reason = _row_skip_reason(row, line)
                    if reason:
                        stats[reason] += 1
                        continue
                    key = _row_dedupe_key(row)
                    if key in seen:
                        stats["duplicate_row"] += 1
                        continue
                    seen.add(key)
                    writer.write(row)
                    stats["selected"] += 1
    finally:
        progress.close()
        written = writer.close()

    manifest = {
        "status": "done",
        "source": source.name,
        "input_files": [str(path) for path in source.paths],
        "skipped_input_files": source.skipped_files,
        "files_scanned": files_scanned,
        "lines_scanned": scanned_lines,
        "rows_selected": int(stats["selected"]),
        "row_shards": written,
        "skip_counts": dict(stats.most_common()),
    }
    _write_json(manifest_path, manifest)
    return manifest


def mine_units(source_name: str, root: Path, args) -> JsonDict:
    base = _source_dir(root, source_name)
    manifest_path = base / "manifests" / "mine_units.json"
    if args.resume and _manifest_done(manifest_path):
        return _read_json(manifest_path)
    out_dir = base / "unit_shards"
    _clear_jsonl_dir(out_dir)
    audit_path = base / "reports" / "mine_audit.jsonl"
    if audit_path.exists():
        audit_path.unlink()
    writer = _JsonlShardWriter(out_dir, "units", max(1, int(args.unit_shard_size or 1000)))
    n_units = 0
    audit_rows = 0
    type_counts: Counter[str] = Counter()
    for row_path in sorted((base / "row_shards").glob("*.jsonl")):
        for row in _iter_jsonl(row_path):
            line_no = int(row.get("_editminer_source_line_no") or row.get("line_no") or 0)
            units, audit = mine_row(row, line_no=line_no)
            for unit in units:
                writer.write(unit_to_json(unit))
                n_units += 1
                type_counts[unit.unit_type] += 1
            audit_rows += len(audit)
            _append_jsonl(audit_path, audit)
            if args.max_units_per_source and n_units >= int(args.max_units_per_source):
                break
        if args.max_units_per_source and n_units >= int(args.max_units_per_source):
            break
    written = writer.close()
    manifest = {
        "status": "done",
        "source": source_name,
        "n_units": n_units,
        "unit_shards": written,
        "n_audit_rows": audit_rows,
        "unit_type_counts": dict(type_counts.most_common()),
    }
    _write_json(manifest_path, manifest)
    return manifest


def filter_units(source_name: str, root: Path, args) -> JsonDict:
    base = _source_dir(root, source_name)
    manifest_path = base / "manifests" / "filter_units.json"
    if args.resume and _manifest_done(manifest_path):
        return _read_json(manifest_path)
    out_dir = base / "filtered_unit_shards"
    _clear_jsonl_dir(out_dir)
    stats: Counter[str] = Counter()
    units: List[FileUnit] = []
    seen: set[str] = set()
    for unit_path in sorted((base / "unit_shards").glob("*.jsonl")):
        for data in _iter_jsonl(unit_path):
            unit = unit_from_json(data)
            reason = _unit_skip_reason(unit, args)
            if reason:
                stats[reason] += 1
                continue
            key = _unit_signature(unit)
            if key in seen:
                stats["duplicate_unit_signature"] += 1
                continue
            seen.add(key)
            units.append(unit)
            stats["kept"] += 1
    units = _diverse_sample(units, int(args.max_units_per_source or 0), int(args.seed or 0))
    rows = [unit_to_json(unit) for unit in units]
    written = _write_shards(out_dir, "filtered-units", rows, max(1, int(args.unit_shard_size or 1000)))
    manifest = {
        "status": "done",
        "source": source_name,
        "n_units": len(rows),
        "unit_shards": written,
        "filter_counts": dict(stats.most_common()),
    }
    _write_json(manifest_path, manifest)
    return manifest


def generate_queries(source_name: str, root: Path, args) -> JsonDict:
    base = _source_dir(root, source_name)
    manifest_path = base / "manifests" / "generate_queries.json"
    if args.resume and _manifest_done(manifest_path):
        return _read_json(manifest_path)
    out_dir = base / "query_shards"
    if not args.resume:
        _clear_jsonl_dir(out_dir)
    if not args.mock_query:
        config = load_llm_config(args.llm_config)
        if args.model:
            config.model = args.model
    else:
        config = None

    workers = max(1, int(args.workers or 1))
    thread_local = threading.local()

    def client_for_thread() -> OpenAICompatibleClient:
        client = getattr(thread_local, "client", None)
        if client is None:
            client = OpenAICompatibleClient(config)
            thread_local.client = client
        return client

    def process(unit: FileUnit) -> JsonDict:
        if args.mock_query:
            unit.generated_query = _mock_query(unit)
            unit.query_notes = "mock"
            unit.query_status = "ok"
        else:
            _generate_with_retries(unit, client_for_thread(), int(args.max_retries or 2))
        return unit_to_json(unit)

    limit = _source_target_limit(args, source_name)
    remaining = limit if limit > 0 else None
    query_shard_size = max(1, int(args.query_shard_size or args.unit_shard_size or 1000))
    written: List[str] = []
    status_counts: Counter[str] = Counter()
    shard_manifests: List[JsonDict] = []
    total_units = 0
    query_shard_idx = 0
    for input_shard_idx, unit_path in enumerate(sorted((base / "filtered_unit_shards").glob("*.jsonl"))):
        if remaining is not None and remaining <= 0:
            break
        units = [unit_from_json(data) for data in _iter_jsonl(unit_path)]
        if remaining is not None:
            units = units[:remaining]
        if not units:
            continue

        for chunk_start in range(0, len(units), query_shard_size):
            chunk = units[chunk_start : chunk_start + query_shard_size]
            query_path = out_dir / f"queries-{query_shard_idx:05d}.jsonl"
            shard_manifest_path = base / "manifests" / f"generate_queries-{query_shard_idx:05d}.json"
            chunk_end = chunk_start + len(chunk)
            if args.resume and _manifest_done(shard_manifest_path):
                shard_manifest = _read_json(shard_manifest_path)
                if _query_shard_manifest_matches(
                    shard_manifest,
                    input_shard=str(unit_path),
                    input_start=chunk_start,
                    input_end=chunk_end,
                    query_shard_size=query_shard_size,
                ):
                    shard_units = int(shard_manifest.get("n_units") or 0)
                    total_units += shard_units
                    if remaining is not None:
                        remaining -= shard_units
                    status_counts.update(shard_manifest.get("query_status_counts") or {})
                    written.append(str(query_path))
                    shard_manifests.append(shard_manifest)
                    query_shard_idx += 1
                    continue
            if workers == 1:
                queried = [
                    process(unit)
                    for unit in tqdm(
                        chunk,
                        desc=f"queries {source_name}:{query_shard_idx:05d}",
                    )
                ]
            else:
                with ThreadPoolExecutor(max_workers=workers) as executor:
                    queried = list(
                        tqdm(
                            executor.map(process, chunk),
                            total=len(chunk),
                            desc=f"queries {source_name}:{query_shard_idx:05d}",
                        )
                    )
            _write_jsonl_atomic(query_path, queried)
            shard_status_counts = Counter(str(row.get("query_status") or "") for row in queried)
            shard_manifest = {
                "status": "done",
                "source": source_name,
                "input_shard": str(unit_path),
                "input_shard_index": input_shard_idx,
                "input_start": chunk_start,
                "input_end": chunk_end,
                "query_shard": str(query_path),
                "query_shard_index": query_shard_idx,
                "query_shard_size": query_shard_size,
                "n_units": len(queried),
                "query_status_counts": dict(shard_status_counts.most_common()),
            }
            _write_json(shard_manifest_path, shard_manifest)
            written.append(str(query_path))
            shard_manifests.append(shard_manifest)
            status_counts.update(shard_status_counts)
            total_units += len(queried)
            if remaining is not None:
                remaining -= len(queried)
            query_shard_idx += 1
            if remaining is not None and remaining <= 0:
                break
    manifest = {
        "status": "done",
        "source": source_name,
        "n_units": total_units,
        "query_shards": written,
        "shard_manifests": shard_manifests,
        "query_status_counts": dict(status_counts.most_common()),
    }
    _write_json(manifest_path, manifest)
    return manifest


def build_eb5_sft(source_name: str, root: Path, args) -> JsonDict:
    base = _source_dir(root, source_name)
    manifest_path = base / "manifests" / "build_eb5_sft.json"
    if args.resume and _manifest_done(manifest_path):
        return _read_json(manifest_path)
    out_dir = base / "sft_shards"
    _clear_jsonl_dir(out_dir)
    writer = _JsonlShardWriter(out_dir, "sft", max(1, int(args.sft_shard_size or 1000)))
    skipped = 0
    rows = 0
    limit = _source_target_limit(args, source_name)
    for unit in _iter_units(base / "query_shards"):
        if unit.query_status != "ok" or not unit.generated_query:
            skipped += 1
            continue
        tool_seed = None if getattr(args, "disable_tool_diversity", False) else int(args.seed or 0)
        writer.write(build_sft_row(unit, tool_diversity_seed=tool_seed))
        rows += 1
        if limit > 0 and rows >= limit:
            break
    written = writer.close()
    manifest = {
        "status": "done",
        "source": source_name,
        "n_sft_rows": rows,
        "n_skipped": skipped,
        "sft_shards": written,
    }
    _write_json(manifest_path, manifest)
    return manifest


def finalize_sft(sources: List[DatasetSource], root: Path, args) -> JsonDict:
    manifest_path = root / "manifests" / "final_sft.json"
    if args.resume and _manifest_done(manifest_path):
        return _read_json(manifest_path)
    source_names = [source.name for source in sources]
    quotas = _final_source_quotas(args, source_names)
    available = {
        source_name: _count_jsonl_rows(_source_dir(root, source_name) / "sft_shards")
        for source_name in source_names
    }
    quotas = _rebalance_quotas(quotas, available, source_names)
    result_sources: Dict[str, JsonDict] = {}
    total_written = 0
    for source_name in source_names:
        base = _source_dir(root, source_name)
        out_dir = base / "final_sft_shards"
        _clear_jsonl_dir(out_dir)
        writer = _JsonlShardWriter(out_dir, "sft-final", max(1, int(args.sft_shard_size or 1000)))
        target = int(quotas.get(source_name, 0))
        written_rows = 0
        for row in _iter_jsonl_dir(base / "sft_shards"):
            if written_rows >= target:
                break
            writer.write(row)
            written_rows += 1
        shards = writer.close()
        total_written += written_rows
        result_sources[source_name] = {
            "quota": target,
            "available": available.get(source_name, 0),
            "n_sft_rows": written_rows,
            "sft_shards": shards,
        }
    manifest = {
        "status": "done",
        "output_root": str(root),
        "final_total_requested": int(args.final_total or sum(quotas.values())),
        "final_total_written": total_written,
        "final_miaoda_share": float(args.final_miaoda_share or 0),
        "source_quotas": quotas,
        "source_available": available,
        "sources": result_sources,
    }
    _write_json(manifest_path, manifest)
    return manifest


def _generate_with_retries(unit: FileUnit, client: OpenAICompatibleClient, max_retries: int) -> None:
    last_error = ""
    for _attempt in range(max_retries + 1):
        try:
            query, notes = generate_query_for_unit(unit, client)
            leaks = check_query_leakage(query, unit)
            unit.generated_query = query
            unit.query_notes = notes
            unit.leak_warnings = leaks
            unit.query_status = "ok" if not leaks else "leak_failed"
            if not leaks:
                return
        except Exception as exc:  # pragma: no cover - network path
            last_error = str(exc)
    if unit.query_status == "leak_failed":
        return
    unit.query_status = "llm_error"
    unit.query_notes = last_error


def _mock_query(unit: FileUnit) -> str:
    files = ", ".join(unit.target_files)
    return f"Complete the focused code change for {files}."


def _build_source(name: str, paths: List[Path]) -> DatasetSource:
    files, skipped = _resolve_source_files(name, paths)
    return DatasetSource(name=name, paths=files, skipped_files=skipped)


def _resolve_source_files(name: str, paths: List[Path]) -> Tuple[List[Path], List[JsonDict]]:
    files: List[Path] = []
    skipped: List[JsonDict] = []
    seen_by_key: Dict[str, Path] = {}
    for input_path in paths:
        for candidate in _source_candidates(input_path):
            key = _normalized_source_filename(candidate)
            if name == "webdev_ready" and key in seen_by_key:
                skipped.append(
                    {
                        "path": str(candidate),
                        "reason": "duplicate_normalized_filename",
                        "normalized_filename": key,
                        "kept_path": str(seen_by_key[key]),
                    }
                )
                continue
            seen_by_key[key] = candidate
            files.append(candidate)
    if not files:
        raise SystemExit(f"source {name} has no jsonl input files")
    return files, skipped


def _source_candidates(path: Path) -> List[Path]:
    if path.is_file():
        return [path]
    if path.is_dir():
        return sorted(p for p in path.rglob("*.jsonl") if p.is_file())
    raise SystemExit(f"input path does not exist: {path}")


def _normalized_source_filename(path: Path) -> str:
    stem = path.name[:-6] if path.name.endswith(".jsonl") else path.stem
    suffixes = (
        ".toolclean.lint_p95_removed",
        ".original_query.margin_fixed",
        ".ori_query",
        ".toolclean",
        ".lint_p95_removed",
        ".margin_fixed",
    )
    changed = True
    while changed:
        changed = False
        for suffix in suffixes:
            if stem.endswith(suffix):
                stem = stem[: -len(suffix)]
                changed = True
    return re.sub(r"[^a-z0-9]+", "_", stem.lower()).strip("_")


def _load_candidate_row(
    line: str,
    source_name: str,
    source_path: Path,
    line_no: int,
) -> Tuple[Optional[JsonDict], str]:
    try:
        row = json.loads(line)
    except json.JSONDecodeError:
        return None, "json_error"
    if not isinstance(row, Mapping):
        return None, "non_object_row"
    out = dict(row)
    out["_editminer_source_name"] = source_name
    out["_editminer_source_path"] = str(source_path)
    out["_editminer_source_line_no"] = line_no
    out["tools"] = _row_tools(out)
    return out, ""


def _row_skip_reason(row: Mapping[str, object], raw_line: str) -> str:
    if len(raw_line) > 5_000_000:
        return "row_too_large"
    labels = row.get("labels", row.get("label"))
    if labels is not None and isinstance(labels, list) and any(v not in {0, 1} for v in labels):
        return "invalid_labels"
    messages = full_messages(row)
    if len(messages) < 3:
        return "too_few_messages"
    message_chars = len(json.dumps(messages, ensure_ascii=False))
    if message_chars < 200:
        return "row_too_short"
    if message_chars > 2_000_000:
        return "row_text_too_long"
    records = list(iter_tool_call_records(messages))
    if not records:
        return "missing_assistant_tool_calls"
    if not any(tool_call_writes(record.name, record.arguments) for record in records):
        return "missing_write_tool_calls"
    source_name = str(row.get("_editminer_source_name") or "")
    tool_names = _tool_names_from_defs(row.get("tools") or [])
    if source_name.startswith("miaoda"):
        if "str_replace_editor" not in tool_names:
            return "missing_str_replace_editor_tool"
    elif not {"list_files", "read_file"}.issubset(tool_names):
        return "missing_list_read_tools"
    text = json.dumps(messages[:20], ensure_ascii=False)
    if _looks_garbled(text):
        return "garbled_text"
    return ""


def _row_dedupe_key(row: Mapping[str, object]) -> str:
    for key in ("data_id", "conv_id", "physical_id", "eng_data_id", "content_hash"):
        value = row.get(key)
        if value:
            return f"{key}:{value}"
    return "hash:" + sha256(json.dumps(row, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()


def _unit_skip_reason(unit: FileUnit, args) -> str:
    target_chars = len(json.dumps(unit.target_messages, ensure_ascii=False))
    context_chars = sum(len(v) for v in unit.context_snapshot.values())
    if target_chars < int(args.min_target_chars or 20):
        return "target_too_short"
    if target_chars > int(args.max_target_chars or 200_000):
        return "target_too_long"
    if context_chars > int(args.max_context_chars or 400_000):
        return "context_too_large"
    if not unit.target_files:
        return "missing_target_files"
    tool_names = _tool_names_from_defs(unit.raw_tools)
    if unit.source_name.startswith("miaoda"):
        if "str_replace_editor" not in tool_names:
            return "missing_str_replace_editor_tool"
    elif unit.source_name and not {"list_files", "read_file"}.issubset(tool_names):
        return "missing_list_read_tools"
    if _target_contains_shell_target(unit):
        return "target_contains_shell_target"
    return ""


SHELL_TOOL_NAMES = {"bash", "execute_bash"}
SHELL_TARGET_SUFFIXES = {".sh", ".bash", ".zsh"}
SHELL_SHEBANG_RE = re.compile(r"#![^\n]*(?:bash|zsh|/sh|env\s+sh)\b", re.IGNORECASE)


def _target_contains_shell_tool(unit: FileUnit) -> bool:
    for msg in unit.target_messages:
        if msg.get("role") != "assistant":
            continue
        calls = msg.get("tool_calls") or []
        if not isinstance(calls, list):
            continue
        for raw_call in calls:
            if isinstance(raw_call, Mapping) and tool_name(raw_call) in SHELL_TOOL_NAMES:
                return True
    return False


def _target_contains_shell_target(unit: FileUnit) -> bool:
    if _target_contains_shell_tool(unit):
        return True
    for path in unit.target_files:
        if Path(str(path)).suffix.lower() in SHELL_TARGET_SUFFIXES:
            return True
    target_text = json.dumps(unit.target_messages, ensure_ascii=False)
    if "execute_bash" in target_text:
        return True
    return bool(SHELL_SHEBANG_RE.search(target_text))


def _unit_signature(unit: FileUnit) -> str:
    payload = {
        "target_files": unit.target_files,
        "target_messages": unit.target_messages,
        "context_paths": unit.context_paths,
    }
    return sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()


def _diverse_sample(units: List[FileUnit], limit: int, seed: int) -> List[FileUnit]:
    if not limit or len(units) <= limit:
        return units
    groups: Dict[Tuple[str, str, str, str], List[FileUnit]] = defaultdict(list)
    for unit in units:
        ext = Path(unit.target_files[0]).suffix or "(none)"
        length_bucket = _length_bucket(len(json.dumps(unit.target_messages, ensure_ascii=False)))
        context_bucket = "ctx" if unit.context_snapshot or unit.context_read_observations else "noctx"
        groups[(unit.source_name, unit.unit_type, ext, length_bucket + ":" + context_bucket)].append(unit)
    rng = random.Random(seed)
    for group in groups.values():
        rng.shuffle(group)
    selected: List[FileUnit] = []
    while len(selected) < limit and any(groups.values()):
        for key in sorted(groups):
            group = groups[key]
            if not group:
                continue
            selected.append(group.pop())
            if len(selected) >= limit:
                break
    return selected


def _length_bucket(n: int) -> str:
    if n < 1000:
        return "s"
    if n < 8000:
        return "m"
    return "l"


def _looks_garbled(text: str) -> bool:
    if not text:
        return True
    replacement = text.count("\ufffd")
    return replacement > 10 and replacement / max(1, len(text)) > 0.01


def _row_tools(row: Mapping[str, object]) -> List[JsonDict]:
    raw_tools = row.get("tools")
    if isinstance(raw_tools, list) and raw_tools:
        return [_normalize_tool_def(tool) for tool in raw_tools if isinstance(tool, Mapping)]
    return []


def _normalize_tool_def(tool: Mapping[str, object]) -> JsonDict:
    if isinstance(tool.get("function"), Mapping):
        function = dict(tool["function"])
    else:
        function = {
            str(k): v
            for k, v in tool.items()
            if k not in {"type", "function"}
        }
    name = str(function.get("name") or tool.get("name") or "")
    if not name:
        return {"type": "function", "function": function}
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
        properties = parameters.get("properties") if isinstance(parameters, Mapping) else {}
        required = parameters.get("required") if isinstance(parameters, Mapping) else []
        function["strict"] = len(properties or {}) == len(required or [])
    return {"type": "function", "function": function}


def _tool_names_from_defs(tools: object) -> set[str]:
    names: set[str] = set()
    if not isinstance(tools, list):
        return names
    for tool in tools:
        if not isinstance(tool, Mapping):
            continue
        name = tool.get("name")
        if not name and isinstance(tool.get("function"), Mapping):
            name = tool["function"].get("name")
        if name:
            names.add(str(name))
    return names


def _expand_stages(stage: str) -> List[str]:
    all_stages = ["preselect-rows", "mine-units", "filter-units", "generate-queries", "build-eb5-sft"]
    if stage in {"all", "sample-3x3"}:
        return all_stages
    return [stage]


def _ensure_source_dirs(root: Path, source_name: str) -> None:
    for name in (
        "manifests",
        "row_shards",
        "unit_shards",
        "filtered_unit_shards",
        "query_shards",
        "sft_shards",
        "final_sft_shards",
        "reports",
    ):
        (_source_dir(root, source_name) / name).mkdir(parents=True, exist_ok=True)


def _source_dir(root: Path, source_name: str) -> Path:
    return root / source_name


def _manifest_done(path: Path) -> bool:
    return path.exists() and _read_json(path).get("status") == "done"


def _query_shard_manifest_matches(
    manifest: Mapping[str, object],
    *,
    input_shard: str,
    input_start: int,
    input_end: int,
    query_shard_size: int,
) -> bool:
    return (
        manifest.get("input_shard") == input_shard
        and int(manifest.get("input_start") or -1) == input_start
        and int(manifest.get("input_end") or -1) == input_end
        and int(manifest.get("query_shard_size") or -1) == query_shard_size
    )


def _clear_jsonl_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    for item in path.glob("*.jsonl"):
        item.unlink()


class _JsonlShardWriter:
    def __init__(self, out_dir: Path, prefix: str, shard_size: int):
        self.out_dir = out_dir
        self.prefix = prefix
        self.shard_size = max(1, int(shard_size))
        self.count = 0
        self._shard_idx = 0
        self._rows_in_shard = 0
        self._fh: Optional[TextIO] = None
        self.paths: List[str] = []
        self.out_dir.mkdir(parents=True, exist_ok=True)

    def write(self, row: Mapping[str, object]) -> None:
        if self._fh is None or self._rows_in_shard >= self.shard_size:
            self._open_next()
        assert self._fh is not None
        self._fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        self.count += 1
        self._rows_in_shard += 1

    def close(self) -> List[str]:
        if self._fh is not None:
            self._fh.close()
            self._fh = None
        if not self.paths:
            shard = self.out_dir / f"{self.prefix}-00000.jsonl"
            shard.write_text("", encoding="utf-8")
            self.paths.append(str(shard))
        return self.paths

    def _open_next(self) -> None:
        if self._fh is not None:
            self._fh.close()
        shard = self.out_dir / f"{self.prefix}-{self._shard_idx:05d}.jsonl"
        self._fh = shard.open("w", encoding="utf-8")
        self.paths.append(str(shard))
        self._shard_idx += 1
        self._rows_in_shard = 0


def _write_shards(out_dir: Path, prefix: str, rows: List[Mapping[str, object]], shard_size: int) -> List[str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: List[str] = []
    for idx in range(0, len(rows), shard_size):
        shard = out_dir / f"{prefix}-{idx // shard_size:05d}.jsonl"
        with shard.open("w", encoding="utf-8") as f:
            for row in rows[idx : idx + shard_size]:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        paths.append(str(shard))
    if not rows:
        shard = out_dir / f"{prefix}-00000.jsonl"
        shard.write_text("", encoding="utf-8")
        paths.append(str(shard))
    return paths


def _write_jsonl_atomic(path: Path, rows: Iterable[Mapping[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp_path.replace(path)


def _append_jsonl(path: Path, rows: Iterable[Mapping[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _iter_jsonl(path: Path) -> Iterable[JsonDict]:
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def _iter_jsonl_dir(path: Path) -> Iterable[JsonDict]:
    for item in sorted(path.glob("*.jsonl")):
        yield from _iter_jsonl(item)


def _iter_units(path: Path) -> Iterable[FileUnit]:
    for data in _iter_jsonl_dir(path):
        yield unit_from_json(data)


def _load_units(path: Path) -> List[FileUnit]:
    return list(_iter_units(path))


def _count_jsonl_rows(path: Path) -> int:
    count = 0
    for item in sorted(path.glob("*.jsonl")):
        with item.open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    count += 1
    return count


def _final_source_quotas(args, source_names: List[str]) -> Dict[str, int]:
    explicit = _parse_source_quotas(args.final_source_quota or [], "--final-source-quota")
    if explicit:
        return {name: int(explicit.get(name, 0)) for name in source_names}
    total = int(args.final_total or args.target_per_source or 0)
    if total <= 0:
        return {name: 0 for name in source_names}
    miaoda_sources = [name for name in source_names if name.startswith("miaoda")]
    fill_sources = [name for name in source_names if name not in miaoda_sources]
    miaoda_total = int(round(total * float(args.final_miaoda_share or 0)))
    miaoda_total = min(total, max(0, miaoda_total))
    quotas = {name: 0 for name in source_names}
    _spread_quota(quotas, miaoda_sources, miaoda_total)
    _spread_quota(quotas, fill_sources or source_names, total - sum(quotas.values()))
    return quotas


def _source_target_limit(args, source_name: str) -> int:
    quotas = _parse_source_quotas(args.source_target_quota or [], "--source-target-quota")
    if source_name in quotas:
        return max(0, int(quotas[source_name]))
    return max(0, int(args.target_per_source or 0))


def _parse_source_quotas(values: List[str], option_name: str) -> Dict[str, int]:
    quotas: Dict[str, int] = {}
    for value in values:
        if "=" not in value:
            raise SystemExit(f"{option_name} must be formatted as source_name=count")
        name, raw_count = value.split("=", 1)
        quotas[name.strip()] = int(raw_count.strip())
    return quotas


def _spread_quota(quotas: Dict[str, int], source_names: List[str], total: int) -> None:
    if total <= 0 or not source_names:
        return
    base = total // len(source_names)
    remainder = total % len(source_names)
    for idx, name in enumerate(source_names):
        quotas[name] = quotas.get(name, 0) + base + (1 if idx < remainder else 0)


def _rebalance_quotas(
    quotas: Dict[str, int],
    available: Mapping[str, int],
    source_names: List[str],
) -> Dict[str, int]:
    balanced = {name: min(int(quotas.get(name, 0)), int(available.get(name, 0))) for name in source_names}
    deficit = sum(max(0, int(quotas.get(name, 0)) - int(available.get(name, 0))) for name in source_names)
    if deficit <= 0:
        return balanced
    for name in source_names:
        capacity = max(0, int(available.get(name, 0)) - balanced.get(name, 0))
        if capacity <= 0:
            continue
        add = min(deficit, capacity)
        balanced[name] += add
        deficit -= add
        if deficit <= 0:
            break
    return balanced


def _write_json(path: Path, data: Mapping[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def _read_json(path: Path) -> JsonDict:
    return json.loads(path.read_text(encoding="utf-8"))

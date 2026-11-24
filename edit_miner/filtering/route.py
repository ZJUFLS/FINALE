from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import tempfile
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from pathlib import Path, PurePosixPath
from typing import Any, Callable, Dict, Iterable, Iterator, List, Mapping, Optional, Tuple

from tqdm import tqdm

from edit_miner.base5w import content_to_text, message_text
from edit_miner.events import tool_arguments, tool_call_writes, tool_name
from edit_miner.replay import normalize_project_path, replay_row
from edit_miner.types import JsonDict


DEFAULT_SOURCE_FILES = (
    "miaoda_non_required.jsonl",
    "miaoda_toolcalls.jsonl",
    "webdev_ready.jsonl",
)
PLACEHOLDER_SCRIPT_PATTERNS = (
    "do not use this command",
    "only use lint",
    "prebuilt dist",
)
PACKAGE_MANAGER_RE = re.compile(r"\b(?:npm|pnpm|yarn|bun)\b")
PACKAGE_BUILD_SCRIPT_RE = re.compile(r"\bfilter_atomic_package_build\.sh\b")
NPM_RUN_RE = re.compile(r"\bnpm\s+(?:run|run-script)\s+([^\s;&|]+)")
IMPORT_REF_RE = re.compile(
    r"\b(?:import|export)\s+(?:type\s+)?(?:[^'\"\n]*?\s+from\s+)?['\"]([^'\"]+)['\"]"
    r"|\brequire\(\s*['\"]([^'\"]+)['\"]\s*\)"
    r"|\bimport\(\s*['\"]([^'\"]+)['\"]\s*\)"
)
LOCAL_SCRIPT_REF_RE = re.compile(
    r"(?:^|[\s;&|])"
    r"((?:\./|\.rules/|scripts/|config/|configs/|src/|app/|pages/|public/|"
    r"tsconfig[^\s;&|)]*|vite\.config[^\s;&|)]*|next\.config[^\s;&|)]*|"
    r"tailwind\.config[^\s;&|)]*|postcss\.config[^\s;&|)]*|biome\.json)"
    r"[^\s;&|)]*)"
)
SOURCE_CODE_EXTENSIONS = (".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs")
LOCAL_IMPORT_EXTENSIONS = (
    ".ts",
    ".tsx",
    ".js",
    ".jsx",
    ".mjs",
    ".cjs",
    ".json",
    ".css",
    ".scss",
    ".sass",
    ".svg",
    ".png",
    ".jpg",
    ".jpeg",
    ".gif",
    ".webp",
)
ALIAS_CONFIG_FILES = (
    "tsconfig.json",
    "jsconfig.json",
    "next.config.js",
    "next.config.mjs",
    "next.config.cjs",
    "vite.config.ts",
    "vite.config.js",
    "vite.config.mjs",
)
ALIAS_BASE_DIRS = ("src", "")


def route_atomic_rows(args: argparse.Namespace) -> JsonDict:
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "routed.jsonl"
    manifest_path = output_dir / "manifest.json"
    stats: Counter[str] = Counter()
    input_paths = list(resolve_input_paths(Path(args.input)))
    limit = int(args.limit or 0)
    include_source_row = bool(getattr(args, "include_source_row", False)) and not bool(
        getattr(args, "omit_source_row", False)
    )
    include_file_snapshots = bool(getattr(args, "include_file_snapshots", False))
    workers = max(1, int(getattr(args, "workers", 1) or 1))
    build_timeout_s = float(getattr(args, "build_timeout_s", 600) or 600)
    build_command = getattr(args, "build_command", None)
    input_totals = {path: count_jsonl_rows(path, limit=limit or None) for path in input_paths}

    with output_path.open("w", encoding="utf-8") as out:
        for input_path in input_paths:
            remaining = max(0, limit - stats["rows"]) if limit else None
            total = min(input_totals[input_path], remaining) if remaining is not None else input_totals[input_path]
            current_limit = remaining if remaining is not None else None
            rows = iter_jsonl(input_path, limit=current_limit)

            def route_one(item: Tuple[int, JsonDict]) -> JsonDict:
                line_no, row = item
                return build_routed_row(
                    row,
                    source_path=str(input_path),
                    source_line_no=line_no,
                    include_source_row=include_source_row,
                    include_file_snapshots=include_file_snapshots,
                    build_command=build_command,
                    timeout_s=build_timeout_s,
                )

            for _line_no, routed in tqdm(
                iter_routed_rows(rows, route_one, workers=workers),
                total=total,
                desc=f"route {input_path.name}",
            ):
                stats[routed["stage1_route"]] += 1
                stats["rows"] += 1
                out.write(json.dumps(routed, ensure_ascii=False) + "\n")
            if limit and stats["rows"] >= limit:
                break

    manifest = {
        "status": "done",
        "stage": "route",
        "input": str(args.input),
        "input_paths": [str(path) for path in input_paths],
        "output": str(output_path),
        "build_command": getattr(args, "build_command", None),
        "build_timeout_s": build_timeout_s,
        "workers": workers,
        "limit": getattr(args, "limit", None),
        "include_source_row": include_source_row,
        "include_file_snapshots": include_file_snapshots,
        "output_schema": "full" if include_source_row or include_file_snapshots else "slim",
        "counts": dict(stats.most_common()),
    }
    write_json(manifest_path, manifest)
    return manifest


def build_routed_row(
    row: Mapping[str, Any],
    *,
    source_path: str,
    source_line_no: int,
    include_source_row: bool,
    include_file_snapshots: bool,
    build_command: Optional[str],
    timeout_s: float,
) -> JsonDict:
    routed = parse_atomic_row(
        row,
        source_path=source_path,
        source_line_no=source_line_no,
        include_source_row=include_source_row,
    )
    build_status = run_build_comparison(
        routed["without_edit_files"],
        routed["with_edit_files"],
        build_command,
        timeout_s=timeout_s,
    )
    routed["build_result"] = build_status
    routed["build_before_result"] = build_status["before"]
    routed["build_after_result"] = build_status["after"]
    routed["build_before_status"] = build_status["before"]["status"]
    routed["build_after_status"] = build_status["after"]["status"]
    routed["build_comparison_status"] = build_status["status"]
    routed["build_counterfactual_status"] = build_status["before"]["status"]
    routed["build_preflight"] = build_status.get("preflight", {})
    routed["build_preflight_status"] = (build_status.get("preflight") or {}).get("status", "")
    routed["build_preflight_reason"] = (build_status.get("preflight") or {}).get("reason", "")
    routed["stage1_route"] = route_from_build_status(routed)
    if not include_file_snapshots:
        routed.pop("without_edit_files", None)
        routed.pop("with_edit_files", None)
    return routed


def iter_routed_rows(
    rows: Iterable[Tuple[int, JsonDict]],
    route_one: Callable[[Tuple[int, JsonDict]], JsonDict],
    *,
    workers: int = 1,
) -> Iterator[Tuple[int, JsonDict]]:
    """Yield routed rows in input order while allowing bounded per-row parallelism."""

    if workers <= 1:
        for line_no, row in rows:
            yield line_no, route_one((line_no, row))
        return

    source_iter = iter(rows)
    max_pending = max(1, workers * 2)
    pending: dict[Future[JsonDict], int] = {}
    completed: dict[int, Tuple[int, JsonDict]] = {}
    line_numbers: dict[int, int] = {}
    next_submit = 0
    next_yield = 0
    exhausted = False

    def submit_until_full(executor: ThreadPoolExecutor) -> None:
        nonlocal next_submit, exhausted
        while not exhausted and len(pending) < max_pending:
            try:
                line_no, row = next(source_iter)
            except StopIteration:
                exhausted = True
                return
            future = executor.submit(route_one, (line_no, row))
            pending[future] = next_submit
            line_numbers[next_submit] = line_no
            next_submit += 1

    with ThreadPoolExecutor(max_workers=workers) as executor:
        submit_until_full(executor)
        while pending:
            done, _not_done = wait(set(pending), return_when=FIRST_COMPLETED)
            for future in done:
                index = pending.pop(future)
                completed[index] = (line_numbers.pop(index), future.result())
            while next_yield in completed:
                yield completed.pop(next_yield)
                next_yield += 1
            submit_until_full(executor)


def parse_atomic_row(
    row: Mapping[str, Any],
    *,
    source_path: str = "",
    source_line_no: int = 0,
    include_source_row: bool = True,
) -> JsonDict:
    prompt = [dict(msg) for msg in row.get("prompt") or [] if isinstance(msg, Mapping)]
    context_replay = replay_row(prompt)
    target_messages = candidate_messages(row)
    without_edit_files = dict(context_replay.final_files)
    with_edit_files, edits, audit = apply_target_edits(without_edit_files, target_messages)
    meta = dict(row.get("meta") or {})
    target_files = sorted({str(path) for edit in edits for path in [edit.get("path")] if path})
    if not target_files:
        raw_target_files = meta.get("editminer_target_files") or row.get("target_files") or []
        target_files = sorted(str(path) for path in raw_target_files if path)
    target_text = target_messages_text(target_messages)
    sample_id = str(
        row.get("data_id")
        or meta.get("editminer_data_id")
        or stable_hash(f"{source_path}:{source_line_no}:{target_text}")[:24]
    )
    source_name = str(meta.get("editminer_source") or source_from_path(source_path))
    unit_type = str(meta.get("editminer_unit_type") or row.get("unit_type") or "")
    result: JsonDict = {
        "sample_id": sample_id,
        "data_id": row.get("data_id") or sample_id,
        "source": source_name,
        "source_path": source_path,
        "source_line_no": source_line_no,
        "source_data_id": meta.get("editminer_source_data_id") or row.get("source_data_id") or "",
        "unit_id": meta.get("editminer_unit_id") or row.get("unit_id") or "",
        "unit_type": unit_type,
        "query": extract_query(prompt, meta),
        "target_files": target_files,
        "target_messages": target_messages,
        "target_edits": edits,
        "target_apply_audit": audit,
        "without_edit_files": without_edit_files,
        "with_edit_files": with_edit_files,
        "context_file_paths": sorted(without_edit_files),
        "token_proxy": max(1, len(target_text) // 4),
        "target_chars": len(target_text),
        "length_bucket": length_bucket(len(target_text)),
        "primary_dimension": "",
        "cluster_key": cluster_key(source_name, unit_type, target_files, edits),
        "meta": meta,
    }
    if include_source_row:
        result["source_row"] = dict(row)
    return result


def apply_target_edits(
    context_files: Mapping[str, str],
    target_messages: List[Mapping[str, Any]],
) -> Tuple[Dict[str, str], List[JsonDict], List[JsonDict]]:
    files = dict(context_files)
    edits: List[JsonDict] = []
    audit: List[JsonDict] = []
    for message_idx, msg in enumerate(target_messages):
        if msg.get("role") != "assistant":
            continue
        calls = msg.get("tool_calls") or []
        if not isinstance(calls, list):
            continue
        for call_idx, raw_call in enumerate(calls):
            if not isinstance(raw_call, Mapping):
                continue
            name = tool_name(raw_call)
            args = tool_arguments(raw_call)
            if not tool_call_writes(name, args):
                audit.append(
                    {
                        "status": "ignored",
                        "reason": "non_write_tool",
                        "tool_name": name,
                        "message_idx": message_idx,
                        "tool_call_idx": call_idx,
                    }
                )
                continue
            edit, reason = apply_one_edit(files, name, args)
            edit.update(
                {
                    "tool_name": name,
                    "message_idx": message_idx,
                    "tool_call_idx": call_idx,
                }
            )
            if reason:
                edit["status"] = "skipped"
                edit["reason"] = reason
                audit.append(edit)
            else:
                edit["status"] = "applied"
                edits.append(edit)
    return files, edits, audit


def apply_one_edit(files: Dict[str, str], name: str, args: Mapping[str, Any]) -> Tuple[JsonDict, str]:
    path = project_path(str(args.get("path") or args.get("file_path") or ""))
    edit: JsonDict = {"path": path, "op": name}
    if not path:
        return edit, "missing_path"

    before_exists = path in files
    before_content = files.get(path)
    edit["before_exists"] = before_exists

    if name == "create_file":
        after = str(args.get("content") or "")
        files[path] = after
        edit.update({"after_exists": True, "after_content": after, "op": "create_file"})
        return edit, ""
    if name == "delete_file":
        files.pop(path, None)
        edit.update({"after_exists": False, "op": "delete_file"})
        return edit, ""
    if name == "edit_file":
        context = str(args.get("context") or "")
        replacement = str(args.get("replacement") or "")
        if before_content is None:
            return edit, "edit_without_known_before_content"
        if not context:
            return edit, "edit_missing_context"
        if context not in before_content:
            return edit, "edit_context_not_found"
        after = before_content.replace(context, replacement, 1)
        files[path] = after
        edit.update({"after_exists": True, "after_content": after, "op": "edit_file"})
        return edit, ""
    if name == "str_replace_editor":
        return apply_str_replace_editor_edit(files, path, args, edit)
    return edit, "unsupported_write_tool"


def apply_str_replace_editor_edit(
    files: Dict[str, str],
    path: str,
    args: Mapping[str, Any],
    edit: JsonDict,
) -> Tuple[JsonDict, str]:
    command = str(args.get("command") or "")
    edit["op"] = f"str_replace_editor.{command}"
    before_content = files.get(path)
    if command == "create":
        after = str(args.get("file_text") or args.get("content") or "")
        files[path] = after
        edit.update({"after_exists": True, "after_content": after})
        return edit, ""
    if command == "str_replace":
        old = str(args.get("old_str") or "")
        new = str(args.get("new_str") or "")
        if before_content is None:
            return edit, "edit_without_known_before_content"
        if not old:
            return edit, "edit_missing_context"
        if old not in before_content:
            return edit, "edit_context_not_found"
        after = before_content.replace(old, new, 1)
        files[path] = after
        edit.update({"after_exists": True, "after_content": after})
        return edit, ""
    if command == "insert":
        new = str(args.get("new_str") or "")
        if before_content is None:
            return edit, "edit_without_known_before_content"
        after = insert_at_line(before_content, int(args.get("insert_line") or 0), new)
        files[path] = after
        edit.update({"after_exists": True, "after_content": after})
        return edit, ""
    return edit, "unsupported_str_replace_editor_command"


def route_from_build_status(routed: Mapping[str, Any]) -> str:
    if not routed.get("target_edits"):
        return "invalid_no_target_edits"
    comparison = str(routed.get("build_comparison_status") or "")
    if comparison == "fixed_by_target":
        return "keep_build_required"
    if comparison == "broken_by_target":
        return "reject_build_regression"
    if comparison == "unchanged_pass":
        return "needs_llm"
    if comparison == "unchanged_fail":
        return "needs_llm_build_inconclusive"
    if comparison == "not_run":
        return "needs_llm_without_build"
    if comparison == "skipped_incomplete_project":
        return "needs_llm_without_build"
    status = str(routed.get("build_counterfactual_status") or "")
    if status == "failed":
        return "keep_build_required"
    if status == "passed":
        return "needs_llm"
    return "needs_llm_without_build"


def run_build_comparison(
    before_files: Mapping[str, str],
    after_files: Mapping[str, str],
    build_command: Optional[str],
    *,
    timeout_s: float = 120,
) -> JsonDict:
    if not build_command:
        result = {"status": "not_run", "reason": "missing_build_command"}
        return {
            "status": "not_run",
            "reason": "missing_build_command",
            "before": result,
            "after": result,
        }

    preflight = analyze_build_preflight(before_files, after_files, build_command)
    if preflight["status"] != "ready":
        result = {
            "status": "not_run",
            "reason": "build_preflight_skipped",
            "build_preflight": preflight,
        }
        return {
            "status": "skipped_incomplete_project",
            "reason": preflight["reason"],
            "before": result,
            "after": result,
            "preflight": preflight,
        }

    before = run_build_on_files(before_files, build_command, timeout_s=timeout_s)
    after = run_build_on_files(after_files, build_command, timeout_s=timeout_s)
    comparison = compare_build_status(before["status"], after["status"])
    return {
        "status": comparison,
        "before": before,
        "after": after,
        "preflight": preflight,
    }


def compare_build_status(before_status: str, after_status: str) -> str:
    if before_status == "failed" and after_status == "passed":
        return "fixed_by_target"
    if before_status == "passed" and after_status == "failed":
        return "broken_by_target"
    if before_status == "passed" and after_status == "passed":
        return "unchanged_pass"
    if before_status == "failed" and after_status == "failed":
        return "unchanged_fail"
    if before_status == "not_run" and after_status == "not_run":
        return "not_run"
    return f"{before_status}_to_{after_status}"


def analyze_build_preflight(
    before_files: Mapping[str, str],
    after_files: Mapping[str, str],
    build_command: str,
) -> JsonDict:
    if not needs_package_project_preflight(build_command):
        return {
            "status": "ready",
            "reason": "non_package_manager_command",
            "before": {"status": "ready", "reason": "non_package_manager_command"},
            "after": {"status": "ready", "reason": "non_package_manager_command"},
        }

    before = analyze_package_project_readiness(before_files, build_command)
    after = analyze_package_project_readiness(after_files, build_command)
    if before["status"] == "ready" and after["status"] == "ready":
        return {"status": "ready", "reason": "package_project_ready", "before": before, "after": after}
    if before["status"] != "ready" and after["status"] != "ready":
        reason = "before_after_incomplete_project"
    elif before["status"] != "ready":
        reason = "before_incomplete_project"
    else:
        reason = "after_incomplete_project"
    return {"status": "skipped", "reason": reason, "before": before, "after": after}


def needs_package_project_preflight(build_command: str) -> bool:
    return PACKAGE_MANAGER_RE.search(build_command) is not None or PACKAGE_BUILD_SCRIPT_RE.search(build_command) is not None


def analyze_package_project_readiness(files: Mapping[str, str], build_command: str) -> JsonDict:
    package_text = files.get("package.json")
    if package_text is None:
        return {"status": "incomplete", "reason": "missing_root_package_json"}
    try:
        package = json.loads(package_text)
    except json.JSONDecodeError as exc:
        return {"status": "incomplete", "reason": "invalid_package_json", "error": str(exc)}
    if not isinstance(package, Mapping):
        return {"status": "incomplete", "reason": "package_json_not_object"}

    scripts = package.get("scripts")
    if not isinstance(scripts, Mapping):
        scripts = {}
    script_name = npm_script_from_command(build_command)
    if script_name is None or script_name.startswith("$"):
        script_name = preferred_package_script(scripts)
    if script_name is None:
        return {"status": "incomplete", "reason": "missing_build_or_lint_script"}
    script = scripts.get(script_name)
    if not isinstance(script, str) or not script.strip():
        return {"status": "incomplete", "reason": "missing_npm_script", "script": script_name}
    if is_placeholder_script(script):
        return {"status": "incomplete", "reason": "placeholder_npm_script", "script": script_name}

    missing_refs = missing_local_script_refs(script, files)
    if missing_refs:
        return {
            "status": "incomplete",
            "reason": "missing_script_local_refs",
            "script": script_name,
            "missing_refs": missing_refs,
        }
    missing_imports = missing_local_import_refs(files)
    if missing_imports:
        return {
            "status": "incomplete",
            "reason": "missing_local_import_refs",
            "script": script_name,
            "missing_imports": missing_imports,
        }
    return {"status": "ready", "reason": "package_script_ready", "script": script_name}


def npm_script_from_command(build_command: str) -> Optional[str]:
    match = NPM_RUN_RE.search(build_command)
    if match:
        return normalize_script_token(match.group(1))
    if re.search(r"\bnpm\s+test\b", build_command):
        return "test"
    if re.search(r"\bnpm\s+start\b", build_command):
        return "start"
    return None


def normalize_script_token(token: str) -> str:
    return token.strip().strip("'\"")


def preferred_package_script(scripts: Mapping[str, Any]) -> Optional[str]:
    build = scripts.get("build")
    if isinstance(build, str) and build.strip() and not is_placeholder_script(build):
        return "build"
    lint = scripts.get("lint")
    if isinstance(lint, str) and lint.strip() and not is_placeholder_script(lint):
        return "lint"
    return None


def is_placeholder_script(script: str) -> bool:
    lowered = script.lower()
    if not lowered.strip().startswith("echo"):
        return False
    return any(pattern in lowered for pattern in PLACEHOLDER_SCRIPT_PATTERNS)


def missing_local_script_refs(script: str, files: Mapping[str, str]) -> List[str]:
    missing: List[str] = []
    seen: set[str] = set()
    for match in LOCAL_SCRIPT_REF_RE.finditer(script):
        ref = normalize_local_ref(match.group(1))
        if not ref or ref in seen:
            continue
        seen.add(ref)
        if ref not in files:
            missing.append(ref)
    return missing


def normalize_local_ref(ref: str) -> str:
    ref = ref.strip().strip("'\"")
    ref = ref.rstrip(",.:")
    if ref.startswith("./"):
        ref = ref[2:]
    return project_path(ref)


def missing_local_import_refs(files: Mapping[str, str], *, limit: int = 20) -> List[JsonDict]:
    file_paths = {project_path(str(path)) for path in files if project_path(str(path))}
    has_alias_config = any(path in file_paths for path in ALIAS_CONFIG_FILES)
    missing: List[JsonDict] = []
    seen: set[Tuple[str, str, str]] = set()

    for raw_path, raw_text in files.items():
        source_path = project_path(str(raw_path))
        if not source_path.endswith(SOURCE_CODE_EXTENSIONS):
            continue
        source_dir = str(PurePosixPath(source_path).parent)
        if source_dir == ".":
            source_dir = ""
        text = str(raw_text)
        for spec in iter_import_specs(text):
            if spec.startswith("."):
                ref = join_posix_path(source_dir, spec)
                if module_ref_exists(ref, file_paths):
                    continue
                key = (source_path, spec, ref)
                if key not in seen:
                    seen.add(key)
                    missing.append({"from": source_path, "import": spec, "resolved": ref})
            elif spec.startswith("@/"):
                if not has_alias_config:
                    key = (source_path, spec, "missing_alias_config")
                    if key not in seen:
                        seen.add(key)
                        missing.append(
                            {
                                "from": source_path,
                                "import": spec,
                                "reason": "missing_alias_config",
                            }
                        )
                    if len(missing) >= limit:
                        return missing
                    continue
                ref = spec[2:]
                if alias_module_ref_exists(ref, file_paths):
                    continue
                resolved = project_path("src/" + ref)
                key = (source_path, spec, resolved)
                if key not in seen:
                    seen.add(key)
                    missing.append({"from": source_path, "import": spec, "resolved": resolved})
            if len(missing) >= limit:
                return missing
    return missing


def iter_import_specs(text: str) -> Iterable[str]:
    for match in IMPORT_REF_RE.finditer(text):
        spec = next((group for group in match.groups() if group), "")
        spec = spec.split("?", 1)[0].strip()
        if spec:
            yield spec


def join_posix_path(base_dir: str, ref: str) -> str:
    joined = PurePosixPath(base_dir) / ref if base_dir else PurePosixPath(ref)
    return project_path(str(joined))


def module_ref_exists(ref: str, file_paths: set[str]) -> bool:
    ref = project_path(ref)
    if not ref:
        return False
    if ref in file_paths:
        return True
    if ref.endswith(LOCAL_IMPORT_EXTENSIONS):
        return ref in file_paths
    for ext in LOCAL_IMPORT_EXTENSIONS:
        if f"{ref}{ext}" in file_paths:
            return True
    for ext in SOURCE_CODE_EXTENSIONS:
        if f"{ref}/index{ext}" in file_paths:
            return True
    return False


def alias_module_ref_exists(ref: str, file_paths: set[str]) -> bool:
    for base_dir in ALIAS_BASE_DIRS:
        candidate = project_path(f"{base_dir}/{ref}" if base_dir else ref)
        if module_ref_exists(candidate, file_paths):
            return True
    return False


def run_build_on_files(
    files: Mapping[str, str],
    build_command: Optional[str],
    *,
    timeout_s: float = 120,
) -> JsonDict:
    if not build_command:
        return {"status": "not_run", "reason": "missing_build_command"}
    with tempfile.TemporaryDirectory(prefix="editminer-filter-build-") as tmp:
        root = Path(tmp)
        materialize_files(root, files)
        try:
            proc = subprocess.run(
                build_command,
                shell=True,
                cwd=str(root),
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=timeout_s,
            )
        except subprocess.TimeoutExpired as exc:
            return {
                "status": "failed",
                "reason": "timeout",
                "returncode": None,
                "stdout": tail_text(exc.stdout),
                "stderr": tail_text(exc.stderr),
            }
        return {
            "status": "passed" if proc.returncode == 0 else "failed",
            "reason": "returncode",
            "returncode": proc.returncode,
            "stdout": tail_text(proc.stdout),
            "stderr": tail_text(proc.stderr),
        }


def materialize_files(root: Path, files: Mapping[str, str]) -> None:
    root_resolved = root.resolve()
    for raw_path, content in files.items():
        path = project_path(str(raw_path))
        if not path or path == ".":
            continue
        target = root / path
        if not is_relative_to(target.resolve(), root_resolved):
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(str(content), encoding="utf-8")


def is_relative_to(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
    except ValueError:
        return False
    return True


def resolve_input_paths(path: Path) -> Iterable[Path]:
    if path.is_file():
        yield path
        return
    for name in DEFAULT_SOURCE_FILES:
        candidate = path / name
        if candidate.exists():
            yield candidate
    for candidate in sorted(path.glob("*.jsonl")):
        if candidate.name not in DEFAULT_SOURCE_FILES:
            yield candidate


def iter_jsonl(path: Path, *, limit: Optional[int] = None) -> Iterable[Tuple[int, JsonDict]]:
    with path.open(encoding="utf-8") as f:
        seen = 0
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            if limit is not None and seen >= limit:
                break
            seen += 1
            yield line_no, json.loads(line)


def count_jsonl_rows(path: Path, *, limit: Optional[int] = None) -> int:
    count = 0
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            count += 1
            if limit is not None and count >= limit:
                break
    return count


def candidate_messages(row: Mapping[str, Any]) -> List[JsonDict]:
    candidates = row.get("candidates") or []
    if not candidates:
        return []
    first = candidates[0]
    if isinstance(first, list):
        return [dict(msg) for msg in first if isinstance(msg, Mapping)]
    if isinstance(first, Mapping):
        return [dict(first)]
    return []


def target_messages_text(messages: List[Mapping[str, Any]]) -> str:
    chunks: List[str] = []
    for msg in messages:
        text = message_text(msg)
        if text:
            chunks.append(text)
        for call in msg.get("tool_calls") or []:
            if isinstance(call, Mapping):
                chunks.append(json.dumps(call, ensure_ascii=False, sort_keys=True))
    return "\n".join(chunks)


def extract_query(prompt: List[Mapping[str, Any]], meta: Mapping[str, Any]) -> str:
    generated = meta.get("editminer_generated_query")
    if isinstance(generated, str) and generated.strip():
        return generated.strip()
    for msg in prompt:
        if msg.get("role") == "user":
            text = content_to_text(msg.get("content")).strip()
            if text:
                return text
    return ""


def cluster_key(source: str, unit_type: str, target_files: List[str], edits: List[Mapping[str, Any]]) -> str:
    payload = {
        "source": source,
        "unit_type": unit_type,
        "target_files": sorted(target_files),
        "ops": [edit.get("op") or edit.get("tool_name") for edit in edits],
        "content_digest": stable_hash("\n".join(str(edit.get("after_content") or "")[:2000] for edit in edits))[:16],
    }
    return stable_hash(json.dumps(payload, ensure_ascii=False, sort_keys=True))[:24]


def primary_dimension_from_scores(scores: Mapping[str, Any]) -> str:
    best = ""
    best_score = -1
    for dim in ("D1", "D2", "D3", "D4", "D5", "D6"):
        try:
            score = int(scores.get(dim) or 0)
        except (TypeError, ValueError):
            score = 0
        if score > best_score:
            best = dim
            best_score = score
    return best if best_score > 0 else ""


def length_bucket(chars: int) -> str:
    if chars < 1000:
        return "short"
    if chars < 6000:
        return "medium"
    if chars < 20000:
        return "long"
    return "xlong"


def insert_at_line(content: str, insert_line: int, new_text: str) -> str:
    lines = content.splitlines()
    value = new_text.rstrip("\n")
    if insert_line <= 0:
        out = [value] + lines
    elif insert_line >= len(lines):
        out = lines + [value]
    else:
        out = lines[:insert_line] + [value] + lines[insert_line:]
    return "\n".join(out)


def stable_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def tail_text(value: Any, *, limit: int = 4000) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        text = value.decode("utf-8", errors="replace")
    else:
        text = str(value)
    return text[-limit:]


def project_path(path: str) -> str:
    normalized = normalize_project_path(path)
    if normalized == "workspace/app":
        return "."
    if normalized.startswith("workspace/app/"):
        normalized = normalized[len("workspace/app/") :].lstrip("/") or "."
    pure = PurePosixPath(normalized)
    if pure.is_absolute() or any(part == ".." for part in pure.parts):
        return ""
    return pure.as_posix()


def source_from_path(path: str) -> str:
    name = Path(path).stem
    return name or "unknown"


def write_json(path: Path, data: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

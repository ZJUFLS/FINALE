from __future__ import annotations

import argparse
import json
import random
import re
import threading
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean
from typing import Any, Iterable, Mapping, Optional

from tqdm import tqdm

from edit_miner.query import OpenAICompatibleClient, load_llm_config


MODEL_ALIASES = {
    "claude_ops_4.7": "claude-opus-4-7",
    "claude_ops_4_7": "claude-opus-4-7",
}

QUALITY_SCORE_FIELDS = [
    "precision_score",
    "coverage_score",
    "actionability_score",
    "overall_score",
]
RISK_SCORE_FIELDS = [
    "unnatural_user_request_score",
    "too_generic_score",
    "adjacent_step_drift_score",
    "leakage_risk_score",
]
LEGACY_SCORE_ALIASES = {
    "precision_score": "accuracy_score",
    "coverage_score": "completeness_score",
}


JUDGE_SYSTEM_PROMPT = """You are a query-quality judge for synthetic SFT data mined from web-development edit trajectories.

You will receive one mined unit with:
- the original user request for the whole trajectory;
- the current repository context summary at the start of this unit;
- the target files and compact target span, including assistant tool calls and edited content excerpts;
- the generated query that would be used as the SFT user message.

Judge the generated query against the target span. Focus on whether the query would naturally cause an assistant, starting from the provided repository state, to make the target change.

Judge at the task-intent level, not by requiring the query to list every edited line. A good query can be user-facing and concise, but it must request the same work as the target span. Penalize adjacent-step drift: asking for work that happens before or after this target span is still wrong, even if it fits the larger app.

Treat file/component/API names as acceptable when they are the natural way to ask for the task. Treat exact target code, hidden constants, final implementation text, or overly internal instructions as leakage.

Return only JSON with this schema:
{
  "precision_score": 1,
  "coverage_score": 1,
  "actionability_score": 1,
  "overall_score": 1,
  "verdict": "keep | minor_rewrite | major_rewrite | reject",
  "failure_modes": ["short diagnostic tag"],
  "target_intent": "one sentence describing what the target span actually does",
  "query_intent": "one sentence describing what the generated query asks for",
  "missing_or_understated": ["important target intent absent from the query"],
  "unsupported_or_wrong": ["query request not supported by the target span"],
  "generation_prompt_feedback": ["short instruction that would help the query generator"],
  "rationale": "1-3 concise sentences explaining the judgment.",
  "suggested_query": "A better query if verdict is not keep, otherwise empty string."
}

Primary scoring:
- precision_score: whether the query asks only for work supported by the target span. Penalize wrong files/components/APIs, wrong behavior, unsupported extra work, or adjacent-step drift.
- coverage_score: whether the query covers the target span's core semantic units. Penalize missing core behavior, missing multi-file scope, a query that only names a file/component, or underspecified AddRepair/Refine fixes.

Reference scoring:
- actionability_score: whether an assistant could start the target change from the current repository state using this query.

Use 1-5 for all scores:
- 5: excellent.
- 4: good with small issues.
- 3: usable but materially incomplete, vague, or slightly overbroad.
- 2: weak; only partial overlap or hard to act on.
- 1: wrong or unusable.

Set overall_score only from the quality metrics: precision_score, coverage_score, and actionability_score. Do not separately score naturalness, genericness, adjacent-step drift, or leakage risk; reflect those issues only through precision, coverage, actionability, failure_modes, and rationale when they affect task quality.

Verdict guide:
- keep: same task, complete enough, and actionable.
- minor_rewrite: same task but needs small scope or wording fixes.
- major_rewrite: related but misses key scope, overreaches, or is too generic.
- reject: different task, adjacent-step drift with little target coverage, or unusable.

Useful failure mode tags include:
- wrong_target_file
- adjacent_previous_step
- adjacent_next_step
- overbroad_scope
- missing_core_behavior
- missing_semantic_unit
- too_generic
- wrong_domain_or_language
- missing_multifile_scope
"""


def judge_queries(args: argparse.Namespace) -> dict[str, Any]:
    input_path = Path(args.input)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    units = [row for row in read_jsonl(input_path) if row.get("query_status") == "ok"]
    selected = stratified_sample(units, sample_size=args.sample_size, seed=args.seed)
    write_jsonl(output_dir / "judge_sample.jsonl", selected)
    result_path = output_dir / "judge_results.jsonl"

    if args.dry_run:
        if selected:
            dry_run_payload = build_judge_messages(
                selected[0],
                max_target_chars=args.max_target_chars,
                max_field_chars=args.max_field_chars,
            )
            (output_dir / "dry_run_prompt.json").write_text(
                json.dumps(dry_run_payload, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
        return write_summary(output_dir, selected, [], args, dry_run=True)

    config = load_llm_config(args.llm_config)
    requested_model = args.model or config.model
    if args.model:
        config.model = MODEL_ALIASES.get(args.model, args.model)
    if config.model.startswith("claude-"):
        config.temperature = None
        config.top_p = None
    if args.temperature is not None:
        config.temperature = args.temperature
    if args.max_retries is not None:
        config.max_retries = args.max_retries

    thread_local = threading.local()

    def client_for_thread() -> OpenAICompatibleClient:
        client = getattr(thread_local, "client", None)
        if client is None:
            client = OpenAICompatibleClient(config)
            thread_local.client = client
        return client

    def judge_one(unit: dict[str, Any]) -> dict[str, Any]:
        messages = build_judge_messages(
            unit,
            max_target_chars=args.max_target_chars,
            max_field_chars=args.max_field_chars,
        )
        response = client_for_thread().create_message(messages)
        if "error" in response:
            return result_with_error(unit, str(response["error"]))
        content = extract_openai_content(response)
        parsed, parse_error = parse_judge_json(content)
        if parse_error:
            return result_with_error(unit, parse_error, raw_response=content)
        return normalize_result(unit, parsed, raw_response=content)

    workers = max(1, int(args.workers or 1))
    existing_results = prepare_resume_results(result_path, selected) if args.resume else []
    done_ids = {str(row.get("unit_id")) for row in existing_results if row.get("judge_status") == "ok"}
    pending = [unit for unit in selected if str(unit.get("unit_id")) not in done_ids]
    results: list[dict[str, Any]] = list(existing_results)
    mode = "a" if args.resume else "w"

    with result_path.open(mode, encoding="utf-8") as f:
        if workers == 1:
            iterator: Iterable[dict[str, Any]] = (judge_one(unit) for unit in pending)
            for result in tqdm(
                iterator,
                total=len(selected),
                initial=len(existing_results),
                desc="judge",
            ):
                write_result_line(f, result)
                results.append(result)
        else:
            with ThreadPoolExecutor(max_workers=workers) as executor:
                iterator = executor.map(judge_one, pending)
                for result in tqdm(
                    iterator,
                    total=len(selected),
                    initial=len(existing_results),
                    desc="judge",
                ):
                    write_result_line(f, result)
                    results.append(result)

    return write_summary(
        output_dir,
        selected,
        results,
        args,
        model=config.model,
        requested_model=requested_model,
    )


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_result_line(handle: Any, result: Mapping[str, Any]) -> None:
    handle.write(json.dumps(result, ensure_ascii=False) + "\n")
    handle.flush()


def prepare_resume_results(path: Path, selected: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    backup = path.with_name(path.stem + ".pre_resume.jsonl")
    if not backup.exists():
        backup.write_text(path.read_text(encoding="utf-8"), encoding="utf-8")

    selected_ids = [str(row.get("unit_id")) for row in selected]
    selected_id_set = set(selected_ids)
    by_id: dict[str, dict[str, Any]] = {}
    for row in read_jsonl(path):
        unit_id = str(row.get("unit_id") or "")
        if unit_id in selected_id_set and row.get("judge_status") == "ok":
            by_id[unit_id] = row
    kept = [by_id[unit_id] for unit_id in selected_ids if unit_id in by_id]
    write_jsonl(path, kept)
    return kept


def stratified_sample(rows: list[dict[str, Any]], *, sample_size: int, seed: int) -> list[dict[str, Any]]:
    by_type: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for idx, row in enumerate(rows):
        copied = dict(row)
        copied["_source_index"] = idx
        by_type[str(copied.get("unit_type") or "unknown")].append(copied)

    total = sum(len(items) for items in by_type.values())
    if total == 0:
        return []
    sample_size = min(sample_size, total)

    quotas: dict[str, int] = {}
    remainders: list[tuple[float, str]] = []
    assigned = 0
    for unit_type, items in sorted(by_type.items()):
        raw = sample_size * len(items) / total
        quota = int(raw)
        if quota == 0 and items and sample_size >= len(by_type):
            quota = 1
        quota = min(quota, len(items))
        quotas[unit_type] = quota
        assigned += quota
        remainders.append((raw - int(raw), unit_type))

    for _remainder, unit_type in sorted(remainders, reverse=True):
        if assigned >= sample_size:
            break
        if quotas[unit_type] < len(by_type[unit_type]):
            quotas[unit_type] += 1
            assigned += 1

    while assigned > sample_size:
        for unit_type in sorted(quotas, key=lambda key: quotas[key], reverse=True):
            if assigned <= sample_size:
                break
            if quotas[unit_type] > 0:
                quotas[unit_type] -= 1
                assigned -= 1

    rng = random.Random(seed)
    selected: list[dict[str, Any]] = []
    for unit_type, quota in sorted(quotas.items()):
        selected.extend(rng.sample(by_type[unit_type], quota))
    return sorted(selected, key=lambda row: int(row["_source_index"]))


def build_judge_messages(
    unit: Mapping[str, Any],
    *,
    max_target_chars: int,
    max_field_chars: int,
) -> list[dict[str, Any]]:
    payload = {
        "unit_id": unit.get("unit_id"),
        "unit_type": unit.get("unit_type"),
        "target_files": unit.get("target_files") or [],
        "original_user_query": unit.get("original_user_query") or "",
        "generated_query": unit.get("generated_query") or "",
        "context_summary": context_summary(unit),
        "target_span": compact_target_span(
            unit.get("target_messages") or [],
            max_target_chars=max_target_chars,
            max_field_chars=max_field_chars,
        ),
    }
    return [
        {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
        {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
    ]


def context_summary(unit: Mapping[str, Any]) -> dict[str, Any]:
    snapshot = unit.get("context_snapshot") or {}
    context_paths = unit.get("context_paths") or []
    return {
        "snapshot_file_count": len(snapshot),
        "context_path_count": len(context_paths),
        "snapshot_paths": sorted(snapshot)[:40],
        "context_paths": sorted(context_paths)[:80],
        "context_paths_truncated": len(context_paths) > 80,
        "has_target_files_in_context": {
            path: path in snapshot for path in unit.get("target_files") or []
        },
    }


def compact_target_span(
    messages: list[Mapping[str, Any]],
    *,
    max_target_chars: int,
    max_field_chars: int,
) -> dict[str, Any]:
    compacted: list[dict[str, Any]] = []
    for msg in messages:
        role = str(msg.get("role") or "")
        if role == "assistant":
            item: dict[str, Any] = {
                "role": role,
                "content": clip_value(msg.get("content"), max_field_chars),
            }
            if msg.get("reasoning_content"):
                item["reasoning_content"] = clip_value(msg.get("reasoning_content"), max_field_chars)
            item["tool_calls"] = [
                compact_tool_call(call, max_field_chars=max_field_chars)
                for call in msg.get("tool_calls") or []
            ]
            compacted.append(item)
        elif role == "tool":
            compacted.append(
                {
                    "role": role,
                    "content": compact_tool_content(msg.get("content"), max_field_chars=max_field_chars),
                }
            )
        else:
            compacted.append({"role": role, "content": clip_value(msg.get("content"), max_field_chars)})

    serialized = json.dumps(compacted, ensure_ascii=False)
    if len(serialized) <= max_target_chars:
        return {"messages": compacted, "truncated": False, "serialized_chars": len(serialized)}
    return {
        "messages_json_excerpt": clip_text(serialized, max_target_chars),
        "truncated": True,
        "serialized_chars": len(serialized),
    }


def compact_tool_call(call: Mapping[str, Any], *, max_field_chars: int) -> dict[str, Any]:
    function = call.get("function") if isinstance(call.get("function"), Mapping) else {}
    name = str(call.get("name") or function.get("name") or "")
    args = call.get("arguments")
    if args is None:
        args = function.get("arguments")
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except json.JSONDecodeError:
            args = {"raw_arguments": args}
    if not isinstance(args, Mapping):
        args = {}
    return {
        "name": name,
        "arguments": compact_mapping(args, max_field_chars=max_field_chars),
    }


def compact_tool_content(content: Any, *, max_field_chars: int) -> Any:
    text = content_to_text(content)
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        return clip_text(text, max_field_chars)
    return compact_mapping(payload, max_field_chars=max_field_chars)


def compact_mapping(value: Any, *, max_field_chars: int) -> Any:
    if isinstance(value, Mapping):
        return {str(k): compact_mapping(v, max_field_chars=max_field_chars) for k, v in value.items()}
    if isinstance(value, list):
        return [compact_mapping(item, max_field_chars=max_field_chars) for item in value]
    if isinstance(value, str):
        return clip_text(value, max_field_chars)
    return value


def clip_value(value: Any, max_chars: int) -> str:
    return clip_text(content_to_text(value), max_chars)


def clip_text(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    head = max_chars * 3 // 4
    tail = max_chars - head
    return text[:head] + f"\n...<truncated {len(text) - max_chars} chars>...\n" + text[-tail:]


def content_to_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        chunks: list[str] = []
        for item in value:
            if isinstance(item, Mapping) and item.get("type") == "text":
                chunks.append(str(item.get("text") or ""))
            else:
                chunks.append(json.dumps(item, ensure_ascii=False))
        return "\n".join(chunks)
    return json.dumps(value, ensure_ascii=False)


def extract_openai_content(response: Mapping[str, Any]) -> str:
    choices = response.get("choices") or []
    if not choices:
        return ""
    message = choices[0].get("message") or {}
    return str(message.get("content") or "")


def parse_judge_json(text: str) -> tuple[dict[str, Any], str]:
    cleaned = text.strip()
    fenced = re.search(r"```(?:json)?\s*(.*?)```", cleaned, flags=re.DOTALL)
    if fenced:
        cleaned = fenced.group(1).strip()
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        return {}, f"json_parse_error: {exc}"
    if not isinstance(parsed, dict):
        return {}, "json_parse_error: response is not an object"
    return parsed, ""


def result_with_error(unit: Mapping[str, Any], error: str, *, raw_response: str = "") -> dict[str, Any]:
    return {
        "unit_id": unit.get("unit_id"),
        "unit_type": unit.get("unit_type"),
        "target_files": unit.get("target_files") or [],
        "generated_query": unit.get("generated_query") or "",
        "judge_status": "error",
        "judge_error": error,
        "raw_response": raw_response,
    }


def normalize_result(unit: Mapping[str, Any], parsed: Mapping[str, Any], *, raw_response: str) -> dict[str, Any]:
    result: dict[str, Any] = {
        "unit_id": unit.get("unit_id"),
        "unit_type": unit.get("unit_type"),
        "target_files": unit.get("target_files") or [],
        "generated_query": unit.get("generated_query") or "",
        "judge_status": "ok",
        "precision_score": parsed_score(parsed, "precision_score"),
        "coverage_score": parsed_score(parsed, "coverage_score"),
        "actionability_score": int_or_none(parsed.get("actionability_score")),
        "overall_score": int_or_none(parsed.get("overall_score")),
        "verdict": str(parsed.get("verdict") or ""),
        "failure_modes": list_of_str(parsed.get("failure_modes")),
        "target_intent": str(parsed.get("target_intent") or ""),
        "query_intent": str(parsed.get("query_intent") or ""),
        "missing_or_understated": list_of_str(parsed.get("missing_or_understated")),
        "unsupported_or_wrong": list_of_str(parsed.get("unsupported_or_wrong")),
        "generation_prompt_feedback": list_of_str(parsed.get("generation_prompt_feedback")),
        "rationale": str(parsed.get("rationale") or ""),
        "suggested_query": str(parsed.get("suggested_query") or ""),
        "raw_response": raw_response,
    }
    for field in RISK_SCORE_FIELDS:
        value = int_or_none(parsed.get(field))
        if value is not None:
            result[field] = value
    return result


def parsed_score(parsed: Mapping[str, Any], field: str) -> Optional[int]:
    value = int_or_none(parsed.get(field))
    if value is not None:
        return value
    legacy = LEGACY_SCORE_ALIASES.get(field)
    if legacy:
        return int_or_none(parsed.get(legacy))
    return None


def int_or_none(value: Any) -> Optional[int]:
    try:
        if value is None or value == "":
            return None
        return int(value)
    except (TypeError, ValueError):
        return None


def list_of_str(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    return [str(item) for item in value]


def write_summary(
    output_dir: Path,
    selected: list[dict[str, Any]],
    results: list[dict[str, Any]],
    args: argparse.Namespace,
    *,
    dry_run: bool = False,
    model: Optional[str] = None,
    requested_model: Optional[str] = None,
) -> dict[str, Any]:
    sample_counts = Counter(str(row.get("unit_type") or "unknown") for row in selected)
    status_counts = Counter(str(row.get("judge_status") or "missing") for row in results)
    verdict_counts = Counter(
        str(row.get("verdict") or "missing") for row in results if row.get("judge_status") == "ok"
    )
    failure_mode_counts = Counter(
        mode
        for row in results
        if row.get("judge_status") == "ok"
        for mode in row.get("failure_modes") or []
    )
    quality_score_means = score_summary(
        results,
        QUALITY_SCORE_FIELDS,
    )
    risk_score_means = score_summary(
        results,
        RISK_SCORE_FIELDS,
    )
    risk_high_counts = risk_high_summary(results) if risk_score_means else {}

    outputs = {
        "judge_sample": str(output_dir / "judge_sample.jsonl"),
        "judge_summary": str(output_dir / "judge_summary.json"),
    }
    if dry_run:
        outputs["dry_run_prompt"] = str(output_dir / "dry_run_prompt.json")
    else:
        outputs["judge_results"] = str(output_dir / "judge_results.jsonl")

    summary = {
        "input": args.input,
        "output_dir": args.output_dir,
        "model": model,
        "requested_model": requested_model,
        "dry_run": dry_run,
        "sample_size": len(selected),
        "seed": args.seed,
        "workers": args.workers,
        "sample_counts": dict(sample_counts.most_common()),
        "judge_status_counts": dict(status_counts.most_common()),
        "verdict_counts": dict(verdict_counts.most_common()),
        "failure_mode_counts": dict(failure_mode_counts.most_common()),
        "quality_score_means": quality_score_means,
        "outputs": outputs,
    }
    if risk_high_counts:
        summary["risk_high_counts"] = risk_high_counts
    if risk_score_means:
        summary["risk_score_means"] = risk_score_means
    (output_dir / "judge_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return summary


def score_summary(results: list[dict[str, Any]], fields: list[str]) -> dict[str, float]:
    out: dict[str, float] = {}
    for field in fields:
        values = [
            value
            for row in results
            if row.get("judge_status") == "ok"
            for value in [score_value(row, field)]
            if isinstance(value, int)
        ]
        if values:
            out[field] = round(mean(values), 3)
    return out


def score_value(row: Mapping[str, Any], field: str) -> Optional[int]:
    value = row.get(field)
    if isinstance(value, int):
        return value
    legacy = LEGACY_SCORE_ALIASES.get(field)
    if legacy and isinstance(row.get(legacy), int):
        return int(row[legacy])
    return None


def risk_high_summary(results: list[dict[str, Any]]) -> dict[str, int]:
    return {
        field: sum(
            1
            for row in results
            for value in [score_value(row, field)]
            if row.get("judge_status") == "ok" and isinstance(value, int) and value >= 4
        )
        for field in RISK_SCORE_FIELDS
    }

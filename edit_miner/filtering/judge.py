from __future__ import annotations

import argparse
import json
import re
import threading
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Mapping, Optional, Tuple

from tqdm import tqdm

from edit_miner.query import OpenAICompatibleClient, load_llm_config
from .route import count_jsonl_rows, primary_dimension_from_scores, target_messages_text, write_json


DIMENSIONS: Tuple[str, ...] = ("D1", "D2", "D3", "D4", "D5", "D6")
DIMENSION_LABELS = {
    "D1": "game_logic",
    "D2": "controls_interaction",
    "D3": "visual_presentation",
    "D4": "audio_assets",
    "D5": "gameplay_immersion",
    "D6": "creative_narrative",
}
MIN_SCORE = 0
MAX_SCORE = 3
STRONG_REJECT_FLAGS = frozenset(
    {
        "no_meaningful_change",
        "format_only",
        "diff_not_aligned_with_claim",
        "invalid_output",
    }
)
JUDGE_TRAJECTORY_FIELDS: Tuple[str, ...] = (
    "sample_id",
    "data_id",
    "source",
    "source_path",
    "source_line_no",
    "source_data_id",
    "unit_id",
    "unit_type",
    "query",
    "target_files",
    "context_file_paths",
    "target_messages",
    "target_edits",
    "target_apply_audit",
    "build_comparison_status",
    "build_counterfactual_status",
    "build_before_status",
    "build_after_status",
    "build_before_result",
    "build_after_result",
    "build_preflight",
    "build_preflight_status",
    "build_preflight_reason",
    "stage1_route",
    "token_proxy",
    "target_chars",
    "length_bucket",
    "cluster_key",
    "meta",
)

JUDGE_SYSTEM_PROMPT = """You are an atomic edit trajectory screening judge.

Judge whether an edit trajectory contains a meaningful, self-contained edit unit
that should be kept for downstream SFT data construction. Use only the provided
trajectory evidence. Do not reward broad intent that is not supported by the
actual diff or final state.

Return one JSON object only, with exactly these top-level fields:
- problem_solved: string; one concise sentence describing the concrete problem or user-facing need addressed by the edit
- dimension_scores: object with integer scores for D1, D2, D3, D4, D5, D6; each score must be 0, 1, 2, or 3
- dimension_evidence: object with concise evidence strings for D1, D2, D3, D4, D5, D6
- d2_loop_complete: boolean
- reject_flags: array of strings
- confidence: number from 0.0 to 1.0

Dimensions:
- D1 game_logic: does the edit improve, fix, or add concrete game/application logic, rules, scoring, state transitions, data flow, validation, or behavior?
- D2 controls_interaction: does it improve input handling, controls, buttons, drag/click/keyboard behavior, navigation, responsiveness, or interaction loop completeness?
- D3 visual_presentation: does it improve layout, styling, animation, graphics, spatial clarity, visual feedback, or presentation polish?
- D4 audio_assets: does it add or improve audio, sound effects, music, media assets, loading of assets, or asset wiring?
- D5 gameplay_immersion: does it improve pacing, challenge, feedback, progression, game feel, replayability, or end-to-end play experience?
- D6 creative_narrative: does it add or improve theme, story, characters, copy, worldbuilding, content variation, or creative direction?

Strong reject flags:
- no_meaningful_change: no substantive change is visible
- format_only: the change is only formatting, whitespace, import ordering, or mechanical churn
- diff_not_aligned_with_claim: the diff does not support the claimed/inferred task
- invalid_output: use only if you cannot produce the required schema

Scoring guide:
- 0: absent, contradicted, or not judgeable
- 1: weak signal; potentially usable only as low priority
- 2: solid signal; keep if no strong reject flag applies
- 3: strong signal; clear keep if no strong reject flag applies
"""


def build_judge_messages(
    trajectory: Mapping[str, Any],
    *,
    max_payload_chars: int = 60000,
    max_field_chars: int = 12000,
) -> list[dict[str, Any]]:
    """Build OpenAI-compatible chat messages for atomic trajectory judging."""

    payload = compact_judge_payload(
        trajectory,
        max_payload_chars=max_payload_chars,
        max_field_chars=max_field_chars,
    )
    return [
        {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
        {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
    ]


def judge_atomic_trajectory(
    trajectory: Mapping[str, Any],
    client: OpenAICompatibleClient,
    *,
    max_payload_chars: int = 60000,
    max_field_chars: int = 12000,
) -> dict[str, Any]:
    """Call an OpenAI-compatible client and return a normalized judge result."""

    response = client.create_message(
        build_judge_messages(
            trajectory,
            max_payload_chars=max_payload_chars,
            max_field_chars=max_field_chars,
        )
    )
    if isinstance(response, Mapping) and response.get("error"):
        return invalid_judge_result(str(response.get("error") or ""), raw_response=json.dumps(response))
    raw_response = extract_openai_content(response if isinstance(response, Mapping) else {})
    return normalize_judge_response(raw_response)


def normalize_judge_response(text: str) -> dict[str, Any]:
    """Parse judge text and normalize it into the fixed stage-1 schema."""

    parsed, error = parse_judge_json(text)
    if error:
        return invalid_judge_result(error, raw_response=text)
    return normalize_judge_result(parsed, raw_response=text)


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


def normalize_judge_result(
    parsed: Mapping[str, Any],
    *,
    raw_response: str = "",
) -> dict[str, Any]:
    schema_errors: list[str] = []
    dimension_scores = normalize_dimension_scores(parsed.get("dimension_scores"), schema_errors)
    dimension_evidence = normalize_dimension_evidence(parsed.get("dimension_evidence"))
    reject_flags = normalize_reject_flags(parsed.get("reject_flags"))

    problem_solved = str(parsed.get("problem_solved") or "").strip()
    d2_loop_complete = bool_or_default(parsed.get("d2_loop_complete"), False)
    confidence = normalize_confidence(parsed.get("confidence"))

    required_fields = {
        "problem_solved",
        "dimension_scores",
        "dimension_evidence",
        "d2_loop_complete",
        "reject_flags",
        "confidence",
    }
    missing_fields = sorted(required_fields.difference(parsed.keys()))
    if missing_fields:
        schema_errors.append("missing_fields:" + ",".join(missing_fields))
    if not isinstance(parsed.get("dimension_scores"), Mapping):
        schema_errors.append("dimension_scores_not_object")
    if not isinstance(parsed.get("dimension_evidence"), Mapping):
        schema_errors.append("dimension_evidence_not_object")
    if not isinstance(parsed.get("reject_flags"), list):
        schema_errors.append("reject_flags_not_array")

    if schema_errors and "invalid_output" not in reject_flags:
        reject_flags.append("invalid_output")

    result: dict[str, Any] = {
        "problem_solved": problem_solved,
        "dimension_scores": dimension_scores,
        "dimension_evidence": dimension_evidence,
        "d2_loop_complete": d2_loop_complete,
        "reject_flags": reject_flags,
        "confidence": confidence,
    }
    if raw_response:
        result["raw_response"] = raw_response
    if schema_errors:
        result["schema_errors"] = schema_errors
    return result


def invalid_judge_result(error: str, *, raw_response: str = "") -> dict[str, Any]:
    result: dict[str, Any] = {
        "problem_solved": "",
        "dimension_scores": {dimension: 0 for dimension in DIMENSIONS},
        "dimension_evidence": {dimension: "" for dimension in DIMENSIONS},
        "d2_loop_complete": False,
        "reject_flags": ["invalid_output"],
        "confidence": 0.0,
        "judge_error": error,
    }
    if raw_response:
        result["raw_response"] = raw_response
    return result


def judge_routed_rows(args: argparse.Namespace) -> dict[str, Any]:
    """Judge routed atomic rows and write stage-1 labels/scores."""

    routed_path = Path(args.routed)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    result_path = output_dir / "judged.jsonl"
    manifest_path = output_dir / "manifest.json"

    decision_counts: Counter[str] = Counter()
    dimension_counts: Counter[str] = Counter()
    include_low_priority = bool(getattr(args, "include_low_priority", False))

    if getattr(args, "mock_judge", False):
        def judge_one(row: Mapping[str, Any]) -> dict[str, Any]:
            return attach_route_decision(row) or attach_stage1_decision(
                row,
                mock_judge_result(row),
                include_low_priority=include_low_priority,
            )

        workers = 1
    else:
        config = load_llm_config(args.llm_config)
        if getattr(args, "model", None):
            config.model = args.model
        if getattr(args, "max_retries", None) is not None:
            config.max_retries = int(args.max_retries)
        thread_local = threading.local()

        def client_for_thread() -> OpenAICompatibleClient:
            client = getattr(thread_local, "client", None)
            if client is None:
                client = OpenAICompatibleClient(config)
                thread_local.client = client
            return client

        def judge_one(row: Mapping[str, Any]) -> dict[str, Any]:
            route_decision = attach_route_decision(row)
            if route_decision is not None:
                return route_decision
            judge_result = judge_atomic_trajectory(
                row,
                client_for_thread(),
                max_payload_chars=int(getattr(args, "max_payload_chars", 60000) or 60000),
                max_field_chars=int(getattr(args, "max_field_chars", 12000) or 12000),
            )
            return attach_stage1_decision(
                row,
                judge_result,
                include_low_priority=include_low_priority,
            )

        workers = max(1, int(getattr(args, "workers", 1) or 1))

    written = 0
    limit = getattr(args, "limit", None)
    total = count_jsonl_rows(routed_path, limit=int(limit) if limit else None)
    rows = read_jsonl(routed_path, limit=limit)
    iterator = iter_judged_rows(rows, judge_one, workers=workers)
    with result_path.open("w", encoding="utf-8") as handle:
        for judged in tqdm(iterator, total=total, desc="judge atomic"):
            decision_counts[str(judged.get("stage1_decision") or "")] += 1
            dimension_counts[str(judged.get("primary_dimension") or "none")] += 1
            handle.write(json.dumps(judged, ensure_ascii=False) + "\n")
            written += 1

    manifest = {
        "status": "done",
        "stage": "judge",
        "input": str(routed_path),
        "output": str(result_path),
        "rows": written,
        "mock_judge": bool(getattr(args, "mock_judge", False)),
        "include_low_priority": bool(getattr(args, "include_low_priority", False)),
        "decision_counts": dict(decision_counts.most_common()),
        "primary_dimension_counts": dict(dimension_counts.most_common()),
    }
    write_json(manifest_path, manifest)
    return manifest


def iter_judged_rows(
    rows: Iterable[Mapping[str, Any]],
    judge_one: Callable[[Mapping[str, Any]], dict[str, Any]],
    *,
    workers: int = 1,
) -> Iterator[dict[str, Any]]:
    """Yield judged rows without materializing the full routed file."""

    if workers <= 1:
        for row in rows:
            yield judge_one(row)
        return

    source_iter = iter(rows)
    max_pending = max(1, workers * 2)
    pending: dict[Future[dict[str, Any]], int] = {}
    completed: dict[int, dict[str, Any]] = {}
    next_submit = 0
    next_yield = 0
    exhausted = False

    def submit_until_full(executor: ThreadPoolExecutor) -> None:
        nonlocal next_submit, exhausted
        while not exhausted and len(pending) < max_pending:
            try:
                row = next(source_iter)
            except StopIteration:
                exhausted = True
                return
            future = executor.submit(judge_one, row)
            pending[future] = next_submit
            next_submit += 1

    with ThreadPoolExecutor(max_workers=workers) as executor:
        submit_until_full(executor)
        while pending:
            done, _not_done = wait(set(pending), return_when=FIRST_COMPLETED)
            for future in done:
                completed[pending.pop(future)] = future.result()
            while next_yield in completed:
                yield completed.pop(next_yield)
                next_yield += 1
            submit_until_full(executor)


def attach_route_decision(row: Mapping[str, Any]) -> Optional[dict[str, Any]]:
    route = str(row.get("stage1_route") or "")
    if route == "keep_build_required":
        out = dict(row)
        out["judge_result"] = {
            "problem_solved": str(row.get("query") or ""),
            "dimension_scores": {dimension: 0 for dimension in DIMENSIONS},
            "dimension_evidence": {dimension: "" for dimension in DIMENSIONS},
            "d2_loop_complete": False,
            "reject_flags": [],
            "confidence": 1.0,
            "route_short_circuit": route,
        }
        out["dimension_labels"] = [
            {"dimension": dim, "label": DIMENSION_LABELS[dim], "score": 0, "evidence": ""}
            for dim in DIMENSIONS
        ]
        out["dimension_scores"] = {dimension: 0 for dimension in DIMENSIONS}
        out["dimension_evidence"] = {dimension: "" for dimension in DIMENSIONS}
        out["d2_loop_complete"] = False
        out["primary_dimension"] = ""
        out["primary_dimension_label"] = ""
        out["primary_dimension_score"] = 0
        out["stage1_keep"] = True
        out["stage1_priority"] = "keep"
        out["stage1_reason"] = "build_fixed_by_target"
        out["stage1_decision"] = "keep"
        out["strong_reject_flags"] = []
        out["max_dimension_score"] = 0
        return out
    if route in {"reject_build_regression", "invalid_no_target_edits"}:
        out = dict(row)
        out["judge_result"] = invalid_judge_result(route)
        out["dimension_labels"] = [
            {"dimension": dim, "label": DIMENSION_LABELS[dim], "score": 0, "evidence": ""}
            for dim in DIMENSIONS
        ]
        out["dimension_scores"] = {dimension: 0 for dimension in DIMENSIONS}
        out["dimension_evidence"] = {dimension: "" for dimension in DIMENSIONS}
        out["d2_loop_complete"] = False
        out["primary_dimension"] = ""
        out["primary_dimension_label"] = ""
        out["primary_dimension_score"] = 0
        out["stage1_keep"] = False
        out["stage1_priority"] = "reject"
        out["stage1_reason"] = route
        out["stage1_decision"] = "reject"
        out["strong_reject_flags"] = [route]
        out["max_dimension_score"] = 0
        return out
    return None


def attach_stage1_decision(
    row: Mapping[str, Any],
    judge_result: Mapping[str, Any],
    *,
    include_low_priority: bool = False,
) -> dict[str, Any]:
    normalized = normalize_judge_result(judge_result)
    decision = decide_stage1_keep(normalized, include_low_priority=include_low_priority)
    scores = normalized["dimension_scores"]
    primary_dimension = primary_dimension_from_scores(scores)
    out = dict(row)
    out["judge_result"] = normalized
    out["dimension_labels"] = [
        {
            "dimension": dim,
            "label": DIMENSION_LABELS[dim],
            "score": scores[dim],
            "evidence": normalized["dimension_evidence"].get(dim, ""),
        }
        for dim in DIMENSIONS
    ]
    out["dimension_scores"] = scores
    out["dimension_evidence"] = normalized["dimension_evidence"]
    out["d2_loop_complete"] = bool(normalized["d2_loop_complete"])
    out["primary_dimension"] = primary_dimension
    out["primary_dimension_label"] = DIMENSION_LABELS.get(primary_dimension, "")
    out["primary_dimension_score"] = scores.get(primary_dimension, 0) if primary_dimension else 0
    out["stage1_keep"] = bool(decision["keep"])
    out["stage1_priority"] = decision["priority"]
    out["stage1_reason"] = decision["reason"]
    out["stage1_decision"] = "keep" if decision["keep"] else decision["priority"]
    out["strong_reject_flags"] = decision["strong_reject_flags"]
    out["max_dimension_score"] = decision["max_score"]
    return out


def mock_judge_result(row: Mapping[str, Any]) -> dict[str, Any]:
    target_text = target_messages_text(list(row.get("target_messages") or []))
    target_files = [str(path) for path in row.get("target_files") or []]
    scores = {dim: 0 for dim in DIMENSIONS}
    evidence = {dim: "" for dim in DIMENSIONS}
    if row.get("target_edits"):
        scores["D1"] = 2
        evidence["D1"] = "target edits change project files"
    visual_exts = (".css", ".scss", ".sass", ".tsx", ".jsx", ".html", ".svg")
    if any(path.endswith(visual_exts) for path in target_files):
        scores["D3"] = 2
        evidence["D3"] = "target files include presentation-facing frontend files"
    lowered = target_text.lower()
    d2_loop_complete = any(word in lowered for word in ("click", "drag", "keyboard", "button", "input", "control"))
    if d2_loop_complete:
        scores["D2"] = 2
        evidence["D2"] = "target text references interaction or controls"
    reject_flags = [] if row.get("target_edits") else ["no_meaningful_change"]
    return {
        "problem_solved": str(row.get("query") or "Atomic edit candidate"),
        "dimension_scores": scores,
        "dimension_evidence": evidence,
        "d2_loop_complete": d2_loop_complete,
        "reject_flags": reject_flags,
        "confidence": 0.5,
    }


def read_jsonl(path: Path, *, limit: Optional[int] = None) -> Iterator[dict[str, Any]]:
    seen = 0
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"{path} contains a non-object JSONL row")
            yield row
            seen += 1
            if limit is not None and seen >= limit:
                break


def decide_stage1_keep(
    judge_result: Mapping[str, Any],
    *,
    include_low_priority: bool = False,
) -> dict[str, Any]:
    """Return a deterministic stage-1 keep decision for a normalized result."""

    normalized = normalize_judge_result(judge_result)
    scores = normalized["dimension_scores"]
    max_score = max(scores.values()) if scores else 0
    strong_rejects = sorted(set(normalized["reject_flags"]).intersection(STRONG_REJECT_FLAGS))

    if strong_rejects:
        return {
            "keep": False,
            "priority": "reject",
            "reason": "strong_reject",
            "max_score": max_score,
            "strong_reject_flags": strong_rejects,
        }
    if max_score >= 2:
        return {
            "keep": True,
            "priority": "keep",
            "reason": "max_score_ge_2",
            "max_score": max_score,
            "strong_reject_flags": [],
        }
    if max_score == 1:
        return {
            "keep": bool(include_low_priority),
            "priority": "low_priority",
            "reason": "max_score_eq_1",
            "max_score": max_score,
            "strong_reject_flags": [],
        }
    return {
        "keep": False,
        "priority": "reject",
        "reason": "max_score_eq_0",
        "max_score": max_score,
        "strong_reject_flags": [],
    }


def compact_judge_payload(
    trajectory: Mapping[str, Any],
    *,
    max_payload_chars: int,
    max_field_chars: int,
) -> dict[str, Any]:
    slim_trajectory = {
        field: trajectory[field]
        for field in JUDGE_TRAJECTORY_FIELDS
        if field in trajectory
    }
    payload = {
        "instruction": "Judge this atomic edit trajectory with the fixed D1-D6 schema.",
        "trajectory": compact_value(slim_trajectory, max_field_chars=max_field_chars),
    }
    serialized = json.dumps(payload, ensure_ascii=False)
    if len(serialized) <= max_payload_chars:
        payload["truncated"] = False
        return payload
    return {
        "instruction": payload["instruction"],
        "trajectory_json_excerpt": clip_text(serialized, max_payload_chars),
        "truncated": True,
        "serialized_chars": len(serialized),
    }


def compact_value(value: Any, *, max_field_chars: int) -> Any:
    if isinstance(value, Mapping):
        return {str(k): compact_value(v, max_field_chars=max_field_chars) for k, v in value.items()}
    if isinstance(value, list):
        return [compact_value(item, max_field_chars=max_field_chars) for item in value]
    if isinstance(value, str):
        return clip_text(value, max_field_chars)
    return value


def normalize_dimension_scores(value: Any, schema_errors: Optional[list[str]] = None) -> dict[str, int]:
    source = value if isinstance(value, Mapping) else {}
    scores: dict[str, int] = {}
    for dimension in DIMENSIONS:
        score = int_or_none(source.get(dimension))
        if score is None:
            score = 0
            if schema_errors is not None:
                schema_errors.append(f"missing_or_invalid_score:{dimension}")
        scores[dimension] = max(MIN_SCORE, min(MAX_SCORE, score))
    return scores


def normalize_dimension_evidence(value: Any) -> dict[str, str]:
    source = value if isinstance(value, Mapping) else {}
    return {dimension: str(source.get(dimension) or "") for dimension in DIMENSIONS}


def normalize_reject_flags(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    flags: list[str] = []
    seen: set[str] = set()
    for item in value:
        flag = str(item).strip()
        if not flag or flag in seen:
            continue
        seen.add(flag)
        flags.append(flag)
    return flags


def bool_or_default(value: Any, default: bool) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"true", "yes", "1"}:
            return True
        if lowered in {"false", "no", "0"}:
            return False
    return default


def normalize_confidence(value: Any) -> float:
    try:
        confidence = float(value)
    except (TypeError, ValueError):
        return 0.0
    return max(0.0, min(1.0, confidence))


def int_or_none(value: Any) -> Optional[int]:
    try:
        if value is None or value == "":
            return None
        return int(value)
    except (TypeError, ValueError):
        return None


def extract_openai_content(response: Mapping[str, Any]) -> str:
    choices = response.get("choices") or []
    if not choices:
        return ""
    message = choices[0].get("message") or {}
    return str(message.get("content") or "")


def clip_text(text: str, max_chars: int) -> str:
    if max_chars <= 0 or len(text) <= max_chars:
        return text
    head = max_chars * 3 // 4
    tail = max_chars - head
    return text[:head] + f"\n...<truncated {len(text) - max_chars} chars>...\n" + text[-tail:]

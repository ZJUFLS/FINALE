from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple

from tqdm import tqdm

from .route import count_jsonl_rows, write_json


JsonDict = Dict[str, Any]


@dataclass(frozen=True)
class SelectionConfig:
    token_budget: Optional[int] = None
    cluster_key_limit: Optional[int] = 1
    select_non_keep: bool = False
    select_low_priority: bool = False
    d3_weight: float = 0.8
    d2_loop_complete_weight: float = 1.2
    d2_incomplete_weight: float = 0.5
    default_delta_score: float = 0.0
    strong_reject_values: Tuple[str, ...] = (
        "strong_reject",
        "reject_strong",
        "hard_reject",
    )
    keep_values: Tuple[str, ...] = ("keep", "stage1_keep", "accept")
    low_priority_values: Tuple[str, ...] = ("low_priority",)
    loop_complete_values: Tuple[str, ...] = ("complete", "loop_complete", "closed")
    incomplete_values: Tuple[str, ...] = ("incomplete", "partial", "open", "loop_incomplete")


@dataclass
class SelectionResult:
    selected: List[JsonDict]
    rejected: List[JsonDict] = field(default_factory=list)
    total_token_proxy: int = 0
    selected_by_group: Dict[Tuple[str, str, str], int] = field(default_factory=dict)
    selected_by_cluster: Dict[str, int] = field(default_factory=dict)


def _nested(row: Mapping[str, Any], field: str) -> Any:
    atomic_filter = row.get("atomic_filter")
    if isinstance(atomic_filter, Mapping) and field in atomic_filter:
        return atomic_filter[field]
    return row.get(field)


def _norm(value: Any) -> str:
    return str(value or "").strip().lower()


def stage1_decision(row: Mapping[str, Any]) -> str:
    for field in ("stage1_decision", "stage1_result", "filter_decision", "decision", "verdict"):
        value = _nested(row, field)
        if value is not None:
            return _norm(value)
    return ""


def is_strong_reject(row: Mapping[str, Any], config: SelectionConfig = SelectionConfig()) -> bool:
    decision = stage1_decision(row)
    if decision in set(config.strong_reject_values):
        return True
    reject_level = _norm(_nested(row, "reject_level"))
    return reject_level in set(config.strong_reject_values)


def is_stage1_keep(row: Mapping[str, Any], config: SelectionConfig = SelectionConfig()) -> bool:
    explicit = _nested(row, "stage1_keep")
    if isinstance(explicit, bool):
        return explicit
    return stage1_decision(row) in set(config.keep_values)


def group_key(row: Mapping[str, Any]) -> Tuple[str, str, str]:
    return (
        str(_nested(row, "unit_type") or "unknown"),
        str(_nested(row, "length_bucket") or "unknown"),
        str(_nested(row, "primary_dimension") or _nested(row, "primary_type") or "unknown"),
    )


def cluster_key(row: Mapping[str, Any]) -> str:
    value = _nested(row, "cluster_key")
    if value is not None:
        return str(value)
    value = _nested(row, "cluster_id")
    if value is not None:
        return str(value)
    data_id = _nested(row, "data_id")
    sample_id = _nested(row, "sample_id")
    return str(data_id or sample_id or "")


def token_proxy(row: Mapping[str, Any]) -> int:
    for field in ("token_proxy", "token_count", "tokens"):
        value = _nested(row, field)
        if value is not None:
            return max(0, int(float(value)))
    return 0


def dimension_weight(row: Mapping[str, Any], config: SelectionConfig = SelectionConfig()) -> float:
    primary = _norm(_nested(row, "primary_dimension") or _nested(row, "primary_type"))
    secondary_value = _nested(row, "secondary_dimensions") or _nested(row, "secondary_types") or []
    if isinstance(secondary_value, str):
        secondary = _norm(secondary_value)
    else:
        secondary = " ".join(_norm(item) for item in secondary_value)
    joined = f"{primary} {secondary}"

    weight = 1.0
    if "d3" in primary or "d3" in joined:
        weight *= config.d3_weight
    if "d2" in joined:
        status = _norm(
            _nested(row, "loop_status")
            or _nested(row, "d2_loop_status")
            or _nested(row, "loop_complete")
            or _nested(row, "d2_loop_complete")
        )
        if status in set(config.loop_complete_values) or status == "true":
            weight *= config.d2_loop_complete_weight
        elif status in set(config.incomplete_values) or status == "false":
            weight *= config.d2_incomplete_weight
    return weight


def adjusted_delta_score(row: Mapping[str, Any], config: SelectionConfig = SelectionConfig()) -> float:
    raw = row.get("delta_score", config.default_delta_score)
    if raw is None:
        raw = config.default_delta_score
    return float(raw) * dimension_weight(row, config)


def eligible_rows(
    rows: Iterable[Mapping[str, Any]],
    config: SelectionConfig = SelectionConfig(),
) -> Tuple[List[Mapping[str, Any]], List[JsonDict]]:
    eligible: List[Mapping[str, Any]] = []
    rejected: List[JsonDict] = []
    for row in rows:
        reason = eligibility_rejection_reason(row, config)
        if reason:
            rejected.append({"row": dict(row), "reason": reason})
            continue
        eligible.append(row)
    return eligible, rejected


def eligibility_rejection_reason(
    row: Mapping[str, Any],
    config: SelectionConfig = SelectionConfig(),
) -> str:
    if is_strong_reject(row, config):
        return "strong_reject"
    if not is_stage1_keep(row, config):
        if config.select_low_priority and stage1_decision(row) in set(config.low_priority_values):
            return ""
        if config.select_non_keep:
            return ""
        return "not_stage1_keep"
    return ""


def rank_rows(
    rows: Iterable[Mapping[str, Any]],
    config: SelectionConfig = SelectionConfig(),
) -> List[JsonDict]:
    ranked: List[JsonDict] = []
    for row in rows:
        out = dict(row)
        out["adjusted_delta_score"] = adjusted_delta_score(row, config)
        out["selection_group_key"] = group_key(row)
        out["selection_cluster_key"] = cluster_key(row)
        out["selection_token_proxy"] = token_proxy(row)
        ranked.append(out)
    ranked.sort(
        key=lambda row: (
            -float(row["adjusted_delta_score"]),
            -float(row.get("delta_score", config.default_delta_score) or config.default_delta_score),
            row["selection_group_key"],
            str(row.get("data_id") or row.get("sample_id") or ""),
        )
    )
    return ranked


def select_atomic_samples(
    rows: Iterable[Mapping[str, Any]],
    config: SelectionConfig = SelectionConfig(),
) -> SelectionResult:
    """Select atomic trajectory samples from stage-1 and delta-score rows."""
    eligible, rejected = eligible_rows(rows, config)
    ranked = rank_rows(eligible, config)
    result = SelectionResult(selected=[], rejected=rejected)

    for row in ranked:
        cluster = str(row["selection_cluster_key"])
        group = row["selection_group_key"]
        tokens = int(row["selection_token_proxy"])

        if config.cluster_key_limit is not None and cluster:
            if result.selected_by_cluster.get(cluster, 0) >= config.cluster_key_limit:
                result.rejected.append({"row": row, "reason": "cluster_limit"})
                continue

        if config.token_budget is not None and result.total_token_proxy + tokens > config.token_budget:
            result.rejected.append({"row": row, "reason": "token_budget"})
            continue

        result.selected.append(row)
        result.total_token_proxy += tokens
        result.selected_by_group[group] = result.selected_by_group.get(group, 0) + 1
        if cluster:
            result.selected_by_cluster[cluster] = result.selected_by_cluster.get(cluster, 0) + 1

    return result


def select_by_stage1_and_delta(
    stage1_rows: Iterable[Mapping[str, Any]],
    delta_rows: Optional[Iterable[Mapping[str, Any]]] = None,
    config: SelectionConfig = SelectionConfig(),
) -> SelectionResult:
    """Merge optional delta rows into stage-1 rows, then run default selection."""
    if delta_rows is None:
        return select_atomic_samples(stage1_rows, config)

    delta_index: Dict[str, Mapping[str, Any]] = {}
    for row in delta_rows:
        for key in _alignment_keys(row):
            delta_index[key] = row

    merged: List[JsonDict] = []
    for row in stage1_rows:
        out = dict(row)
        match = next((delta_index[key] for key in _alignment_keys(row) if key in delta_index), None)
        if match is not None:
            for field in ("base_loss", "teacher_loss", "delta_score", "delta_score_key"):
                if field in match:
                    out[field] = match[field]
        merged.append(out)
    return select_atomic_samples(merged, config)


def _alignment_keys(row: Mapping[str, Any]) -> Tuple[str, ...]:
    keys: List[str] = []
    for value in (row.get("data_id"), row.get("sample_id")):
        if value is not None:
            keys.append(str(value))
    atomic_filter = row.get("atomic_filter")
    if isinstance(atomic_filter, Mapping):
        for value in (atomic_filter.get("sample_id"), atomic_filter.get("data_id")):
            if value is not None:
                keys.append(str(value))
    seen = set()
    out: List[str] = []
    for key in keys:
        if key and key not in seen:
            seen.add(key)
            out.append(key)
    return tuple(out)


def select_scored_rows(args: Any) -> JsonDict:
    scored_path = Path(args.scored)
    config = SelectionConfig(
        token_budget=int(args.max_token_proxy),
        cluster_key_limit=int(args.cluster_cap) if args.cluster_cap is not None else None,
        select_low_priority=bool(getattr(args, "include_low_priority", False)),
        d3_weight=float(getattr(args, "d3_weight", 0.8)),
        d2_loop_complete_weight=float(getattr(args, "d2_complete_weight", 1.2)),
        d2_incomplete_weight=float(getattr(args, "d2_incomplete_weight", 0.9)),
    )
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    rejected_path = output_path.with_suffix(output_path.suffix + ".rejected.jsonl")
    eligible: List[Mapping[str, Any]] = []
    rows_in = 0
    rows_rejected = 0
    total_rows = count_jsonl_rows(scored_path)

    with rejected_path.open("w", encoding="utf-8") as rejected_handle:
        for row in tqdm(read_jsonl(scored_path), total=total_rows, desc="select scan"):
            rows_in += 1
            reason = eligibility_rejection_reason(row, config)
            if reason:
                write_jsonl_row(rejected_handle, {"row": dict(row), "reason": reason})
                rows_rejected += 1
            else:
                eligible.append(row)

        ranked = rank_rows(eligible, config)
        total_token_proxy = 0
        rows_selected = 0
        selected_by_group: Dict[Tuple[str, str, str], int] = {}
        selected_by_cluster: Dict[str, int] = {}
        with output_path.open("w", encoding="utf-8") as output_handle:
            for row in tqdm(ranked, total=len(ranked), desc="select rank"):
                cluster = str(row["selection_cluster_key"])
                group = row["selection_group_key"]
                tokens = int(row["selection_token_proxy"])

                if config.cluster_key_limit is not None and cluster:
                    if selected_by_cluster.get(cluster, 0) >= config.cluster_key_limit:
                        write_jsonl_row(rejected_handle, {"row": row, "reason": "cluster_limit"})
                        rows_rejected += 1
                        continue

                if config.token_budget is not None and total_token_proxy + tokens > config.token_budget:
                    write_jsonl_row(rejected_handle, {"row": row, "reason": "token_budget"})
                    rows_rejected += 1
                    continue

                write_jsonl_row(output_handle, row)
                rows_selected += 1
                total_token_proxy += tokens
                selected_by_group[group] = selected_by_group.get(group, 0) + 1
                if cluster:
                    selected_by_cluster[cluster] = selected_by_cluster.get(cluster, 0) + 1

    manifest = {
        "status": "done",
        "stage": "select",
        "input": str(scored_path),
        "output": str(output_path),
        "rejected_output": str(rejected_path),
        "rows_in": rows_in,
        "rows_selected": rows_selected,
        "rows_rejected": rows_rejected,
        "total_token_proxy": total_token_proxy,
        "selected_by_group": {"|".join(key): value for key, value in selected_by_group.items()},
        "selected_by_cluster": selected_by_cluster,
    }
    write_json(output_path.with_suffix(output_path.suffix + ".manifest.json"), manifest)
    return manifest


def read_jsonl(path: Path) -> Iterable[JsonDict]:
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError(f"{path} contains a non-object JSONL row")
                yield row


def write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            write_jsonl_row(handle, row)


def write_jsonl_row(handle: Any, row: Mapping[str, Any]) -> None:
    handle.write(json.dumps(row, ensure_ascii=False) + "\n")

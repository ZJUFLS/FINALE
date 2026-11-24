from __future__ import annotations

from contextlib import ExitStack
import json
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence, Tuple

from tqdm import tqdm

from .route import count_jsonl_rows, write_json


JsonDict = Dict[str, Any]

LOSS_FIELD_CANDIDATES = (
    "loss",
    "avg_loss",
    "mean_loss",
    "nll_loss",
    "sequence_loss",
)


def iter_jsonl_rows(path: Path) -> Iterator[JsonDict]:
    """Yield JSON objects from a JSONL file, skipping blank lines."""
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            text = line.strip()
            if not text:
                continue
            row = json.loads(text)
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_no} is not a JSON object")
            yield row


def row_alignment_keys(row: Mapping[str, Any]) -> Tuple[str, ...]:
    """Return stable row keys in preference order for loss/sample joins."""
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


def primary_alignment_key(row: Mapping[str, Any]) -> Optional[str]:
    keys = row_alignment_keys(row)
    return keys[0] if keys else None


def index_rows_by_alignment_key(rows: Iterable[Mapping[str, Any]]) -> Dict[str, Mapping[str, Any]]:
    """Index rows by all known alignment keys.

    If duplicate keys point to different rows, fail fast because loss joins would
    otherwise be order-dependent.
    """
    index: Dict[str, Mapping[str, Any]] = {}
    for row in rows:
        for key in row_alignment_keys(row):
            existing = index.get(key)
            if existing is not None and existing is not row:
                raise ValueError(f"duplicate loss/sample alignment key: {key}")
            index[key] = row
    return index


def load_jsonl_index(path: Path, *, desc: Optional[str] = None) -> Dict[str, Mapping[str, Any]]:
    rows: Iterable[JsonDict] = iter_jsonl_rows(path)
    if desc:
        rows = tqdm(rows, total=count_jsonl_rows(path), desc=desc)
    return index_rows_by_alignment_key(rows)


def extract_loss(row: Mapping[str, Any], loss_fields: Sequence[str] = LOSS_FIELD_CANDIDATES) -> float:
    """Extract a numeric loss from common flat or nested result shapes."""
    for field in loss_fields:
        value = row.get(field)
        if value is not None:
            return float(value)

    for parent in ("metrics", "result", "results", "score"):
        nested = row.get(parent)
        if isinstance(nested, Mapping):
            for field in loss_fields:
                value = nested.get(field)
                if value is not None:
                    return float(value)

    raise KeyError(f"missing loss field in row keyed by {row_alignment_keys(row) or '<unknown>'}")


def build_loss_request_row(
    sample_row: Mapping[str, Any],
    *,
    model_role: str,
    request_id: Optional[str] = None,
    messages_field: str = "prompt",
    candidates_field: str = "candidates",
) -> JsonDict:
    """Build one pure loss-evaluation request row for a mined sample.

    The returned shape intentionally keeps the original conversation payload
    fields instead of assuming a specific evaluator transport. CLI code can add
    provider-specific metadata around this object.
    """
    key = primary_alignment_key(sample_row)
    if key is None:
        raise ValueError("sample row needs data_id or atomic_filter.sample_id")

    out: JsonDict = {
        "request_id": request_id or f"{model_role}:{key}",
        "data_id": sample_row.get("data_id"),
        "model_role": model_role,
    }
    atomic_filter = sample_row.get("atomic_filter")
    if isinstance(atomic_filter, Mapping):
        out["atomic_filter"] = dict(atomic_filter)
    elif sample_row.get("sample_id") is not None:
        out["atomic_filter"] = {"sample_id": sample_row.get("sample_id")}

    for field in (messages_field, candidates_field):
        if field in sample_row:
            out[field] = sample_row[field]

    return out


def build_loss_request_rows(
    sample_rows: Iterable[Mapping[str, Any]],
    *,
    model_role: str,
    messages_field: str = "prompt",
    candidates_field: str = "candidates",
) -> List[JsonDict]:
    return [
        build_loss_request_row(
            row,
            model_role=model_role,
            messages_field=messages_field,
            candidates_field=candidates_field,
        )
        for row in sample_rows
    ]


def merge_delta_scores(
    sample_rows: Iterable[Mapping[str, Any]],
    base_loss_rows: Iterable[Mapping[str, Any]],
    teacher_loss_rows: Iterable[Mapping[str, Any]],
    *,
    loss_fields: Sequence[str] = LOSS_FIELD_CANDIDATES,
    strict: bool = True,
) -> List[JsonDict]:
    """Attach base/teacher losses and delta_score to sample rows.

    delta_score is defined as base_loss - teacher_loss. Positive values mean the
    teacher has lower loss than the base model for the aligned sample.
    """
    base_index = index_rows_by_alignment_key(base_loss_rows)
    teacher_index = index_rows_by_alignment_key(teacher_loss_rows)
    merged: List[JsonDict] = []

    for sample in sample_rows:
        out = merge_delta_score_row(
            sample,
            base_index,
            teacher_index,
            loss_fields=loss_fields,
            strict=strict,
        )
        if out is not None:
            merged.append(out)

    return merged


def merge_delta_score_row(
    sample: Mapping[str, Any],
    base_index: Mapping[str, Mapping[str, Any]],
    teacher_index: Mapping[str, Mapping[str, Any]],
    *,
    loss_fields: Sequence[str] = LOSS_FIELD_CANDIDATES,
    strict: bool = True,
) -> Optional[JsonDict]:
    keys = row_alignment_keys(sample)
    base_row = next((base_index[key] for key in keys if key in base_index), None)
    teacher_row = next((teacher_index[key] for key in keys if key in teacher_index), None)
    if base_row is None or teacher_row is None:
        if strict:
            missing = []
            if base_row is None:
                missing.append("base")
            if teacher_row is None:
                missing.append("teacher")
            raise KeyError(f"missing {'/'.join(missing)} loss for keys {keys or '<none>'}")
        return None

    base_loss = extract_loss(base_row, loss_fields)
    teacher_loss = extract_loss(teacher_row, loss_fields)
    out = dict(sample)
    out["base_loss"] = base_loss
    out["teacher_loss"] = teacher_loss
    out["delta_score"] = base_loss - teacher_loss
    out["delta_score_key"] = next((key for key in keys if key in base_index and key in teacher_index), None)
    return out


def merge_delta_score_jsonl(
    sample_path: Path,
    base_loss_path: Path,
    teacher_loss_path: Path,
    *,
    loss_fields: Sequence[str] = LOSS_FIELD_CANDIDATES,
    strict: bool = True,
) -> List[JsonDict]:
    return merge_delta_scores(
        iter_jsonl_rows(sample_path),
        iter_jsonl_rows(base_loss_path),
        iter_jsonl_rows(teacher_loss_path),
        loss_fields=loss_fields,
        strict=strict,
    )


def score_delta_rows(args: Any) -> JsonDict:
    """CLI wrapper for generating loss requests or merging loss outputs."""

    sample_path = Path(args.kept)
    request_output = getattr(args, "request_output", None)
    base_loss = getattr(args, "base_loss", None)
    teacher_loss = getattr(args, "teacher_loss", None)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    request_path = Path(request_output) if request_output else None
    if request_path is not None:
        request_path.parent.mkdir(parents=True, exist_ok=True)

    if bool(base_loss) != bool(teacher_loss):
        raise ValueError("--base-loss and --teacher-loss must be provided together")
    if not base_loss and not teacher_loss and not request_output:
        raise ValueError("--base-loss and --teacher-loss are required unless --request-output is set")

    sample_total = count_jsonl_rows(sample_path)
    if base_loss and teacher_loss:
        base_index = load_jsonl_index(Path(base_loss), desc="index base loss")
        teacher_index = load_jsonl_index(Path(teacher_loss), desc="index teacher loss")
        status = "scored"
        rows_written = 0
        requests_written = 0
        with ExitStack() as stack:
            output_handle = stack.enter_context(output_path.open("w", encoding="utf-8"))
            request_handle = (
                stack.enter_context(request_path.open("w", encoding="utf-8"))
                if request_path is not None
                else None
            )
            for row in tqdm(iter_jsonl_rows(sample_path), total=sample_total, desc="delta-score samples"):
                if request_handle is not None:
                    write_jsonl_row(request_handle, build_loss_request_row(row, model_role="base"))
                    write_jsonl_row(request_handle, build_loss_request_row(row, model_role="teacher"))
                    requests_written += 2
                merged = merge_delta_score_row(row, base_index, teacher_index)
                if merged is None:
                    continue
                write_jsonl_row(output_handle, merged)
                rows_written += 1
    else:
        status = "loss_requests_written"
        rows_written = 0
        requests_written = 0
        assert request_path is not None
        with output_path.open("w", encoding="utf-8") as output_handle, request_path.open(
            "w",
            encoding="utf-8",
        ) as request_handle:
            for row in tqdm(iter_jsonl_rows(sample_path), total=sample_total, desc="delta-score requests"):
                write_jsonl_row(request_handle, build_loss_request_row(row, model_role="base"))
                write_jsonl_row(request_handle, build_loss_request_row(row, model_role="teacher"))
                requests_written += 2
                write_jsonl_row(output_handle, dict(row, delta_score_status="pending_loss"))
                rows_written += 1

    manifest = {
        "status": status,
        "stage": "delta-score",
        "input": str(sample_path),
        "output": str(output_path),
        "request_output": str(request_output or ""),
        "base_loss": str(base_loss or ""),
        "teacher_loss": str(teacher_loss or ""),
        "rows": rows_written,
        "request_rows": requests_written,
    }
    write_json(output_path.with_suffix(output_path.suffix + ".manifest.json"), manifest)
    return manifest


def write_jsonl_row(handle: Any, row: Mapping[str, Any]) -> None:
    handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            write_jsonl_row(handle, row)

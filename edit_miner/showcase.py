from __future__ import annotations

import difflib
import json
from pathlib import Path
from typing import Iterable, List, Mapping

from .mining import unit_from_json
from .types import FileUnit, JsonDict


def select_showcase_units(units: List[FileUnit], *, max_cases: int = 8) -> List[FileUnit]:
    selected: List[FileUnit] = []
    buckets = [
        lambda u: u.unit_type == "Add",
        lambda u: u.unit_type == "AddRepair",
        lambda u: u.unit_type == "Refine",
        lambda u: u.unit_type == "MultiFile",
        lambda u: u.validation_signal == "fail",
        lambda u: u.validation_signal == "pass",
    ]
    for pred in buckets:
        for unit in units:
            if unit in selected:
                continue
            if pred(unit):
                selected.append(unit)
                break
        if len(selected) >= max_cases:
            break
    for unit in units:
        if len(selected) >= max_cases:
            break
        if unit not in selected:
            selected.append(unit)
    return selected


def render_showcase_markdown(units: List[FileUnit]) -> str:
    lines = ["# EditMiner Showcase", ""]
    for i, unit in enumerate(units, start=1):
        lines.extend(
            [
                f"## Case {i}: {unit.unit_type} `{unit.unit_id}`",
                "",
                f"- Line: `{unit.line_no}`",
                f"- Data ID: `{unit.data_id}`",
                f"- Target files: `{', '.join(unit.target_files)}`",
                f"- Validation signal: `{unit.validation_signal}`",
                f"- Generated query: {unit.generated_query or '(missing)'}",
                "",
                "### Context Snapshot",
                "",
                "```text",
                "\n".join(sorted(unit.context_paths or unit.context_snapshot)) or "(empty repository)",
                "```",
                "",
                "### Target Span Preview",
                "",
                "```text",
                _target_preview(unit),
                "```",
                "",
            ]
        )
    return "\n".join(lines)


def write_showcase(units: List[FileUnit], output_dir: str, *, max_cases: int = 8) -> dict:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    selected = select_showcase_units(units, max_cases=max_cases)
    md_path = out / "showcase.md"
    jsonl_path = out / "showcase_cases.jsonl"
    md_path.write_text(render_showcase_markdown(selected), encoding="utf-8")
    with jsonl_path.open("w", encoding="utf-8") as f:
        for unit in selected:
            f.write(json.dumps(_case_json(unit), ensure_ascii=False) + "\n")
    return {"showcase_markdown": str(md_path), "showcase_cases_jsonl": str(jsonl_path), "n_cases": len(selected)}


def load_units_jsonl(path: str) -> List[FileUnit]:
    out: List[FileUnit] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                out.append(unit_from_json(json.loads(line)))
    return out


def _target_preview(unit: FileUnit, max_chars: int = 3500) -> str:
    text = json.dumps(unit.target_messages, ensure_ascii=False, indent=2)
    return text[:max_chars] + ("\n...<truncated>" if len(text) > max_chars else "")


def _case_json(unit: FileUnit) -> JsonDict:
    return {
        "unit_id": unit.unit_id,
        "unit_type": unit.unit_type,
        "line_no": unit.line_no,
        "data_id": unit.data_id,
        "target_files": unit.target_files,
        "generated_query": unit.generated_query,
        "context_paths": sorted(unit.context_paths or unit.context_snapshot),
        "context_read_observations": unit.context_read_observations,
        "validation_signal": unit.validation_signal,
        "target_messages": unit.target_messages,
    }

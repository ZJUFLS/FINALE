"""Selected deterministic workflow functions; bodies copied without changes."""
from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

from .model import BuildEvent, Json, ParsedTrajectory
from .util import normalize_path


def normalize_groups(
    raw: Mapping[str, Any],
    *,
    candidate_files: Sequence[str],
    project_files: Sequence[str],
    project_scope_complete: bool = True,
) -> Tuple[List[Json], Json]:
    allowed = set(candidate_files)
    project = set(project_files)
    groups = raw.get("groups")
    if not isinstance(groups, list):
        raise ValueError("invalid_group_json")
    normalized: List[Json] = []
    seen: Set[Tuple[str, ...]] = set()
    duplicate_count = 0
    whole_project_rejected = 0
    invalid_count = 0
    covered: Set[str] = set()
    surviving_covered: Set[str] = set()
    for raw_group in groups:
        if not isinstance(raw_group, Mapping):
            invalid_count += 1
            continue
        files_value = raw_group.get("files")
        roles = raw_group.get("file_roles")
        shared = str(raw_group.get("shared_function") or "").strip()
        if not isinstance(files_value, list) or not isinstance(roles, Mapping) or not shared:
            invalid_count += 1
            continue
        files: List[str] = []
        try:
            files = sorted({normalize_path(str(path)) for path in files_value})
        except ValueError:
            invalid_count += 1
            continue
        key = tuple(files)
        if not files or not set(files).issubset(allowed):
            invalid_count += 1
            continue
        if any(not str(roles.get(path) or "").strip() for path in files):
            invalid_count += 1
            continue
        covered.update(files)
        if key in seen:
            duplicate_count += 1
            continue
        seen.add(key)
        if project_scope_complete and len(project) > 1 and set(files) == project:
            whole_project_rejected += 1
            continue
        normalized.append({
            "files": files,
            "shared_function": shared,
            "file_roles": {path: str(roles[path]).strip() for path in files},
        })
    uncovered = sorted(allowed - covered)
    if uncovered:
        raise ValueError("group_coverage_missing:" + ",".join(uncovered))
    group_sets = [set(group["files"]) for group in normalized]
    containment_pairs = [
        {
            "subset": normalized[left]["files"],
            "superset": normalized[right]["files"],
        }
        for left in range(len(normalized))
        for right in range(len(normalized))
        if left != right and group_sets[left] < group_sets[right]
    ]
    supersets_to_drop = {
        tuple(pair["superset"])
        for pair in containment_pairs
    }
    normalized = [
        group
        for group in normalized
        if tuple(group["files"]) not in supersets_to_drop
    ]
    surviving_covered = {
        path for group in normalized for path in group["files"]
    }
    surviving_uncovered = sorted(allowed - surviving_covered)
    if surviving_uncovered:
        raise ValueError(
            "group_surviving_coverage_missing:" + ",".join(surviving_uncovered)
        )
    if any(
        set(left["files"]) < set(right["files"])
        for left in normalized
        for right in normalized
        if left is not right
    ):
        raise AssertionError("group_antichain_enforcement_failed")
    stats = {
        "raw_groups": len(groups),
        "accepted_groups": len(normalized),
        "duplicate_groups_removed": duplicate_count,
        "whole_project_groups_rejected": whole_project_rejected,
        "whole_project_rule_evaluable": project_scope_complete,
        "invalid_groups_rejected": invalid_count,
        "strict_containment_pairs_detected": len(containment_pairs),
        "strict_superset_groups_rejected": len(supersets_to_drop),
        "strict_containment_pairs": containment_pairs,
        "overlap_memberships": sum(len(group["files"]) for group in normalized) - len(surviving_covered),
        "covered_files": len(covered),
        "surviving_covered_files": len(surviving_covered),
    }
    return normalized, stats


def split_b_intervals(trajectory: ParsedTrajectory) -> List[Tuple[str, BuildEvent, BuildEvent]]:
    by_signature: Dict[Tuple[str, str, str], List[BuildEvent]] = defaultdict(list)
    for build in trajectory.builds:
        by_signature[build.signature].append(build)
    intervals: List[Tuple[str, BuildEvent, BuildEvent]] = []
    write_calls = {event.call_step for event in trajectory.writes}
    for builds in by_signature.values():
        builds.sort(key=lambda item: item.call_step)
        failure_start: Optional[BuildEvent] = None
        previous_pass: Optional[BuildEvent] = None
        for build in builds:
            if build.outcome == "U":
                failure_start = None
                previous_pass = None
                continue
            if build.outcome == "F":
                if failure_start is None:
                    failure_start = build
                continue
            if failure_start is not None:
                intervals.append(("FP", failure_start, build))
                failure_start = None
            if previous_pass is not None and any(previous_pass.return_step < idx < build.call_step for idx in write_calls):
                intervals.append(("PP", previous_pass, build))
            previous_pass = build
    intervals.sort(key=lambda value: (value[1].return_step, value[2].return_step, value[0]))
    return intervals

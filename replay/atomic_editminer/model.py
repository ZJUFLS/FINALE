from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

Json = Dict[str, Any]


@dataclass(frozen=True)
class Step:
    index: int
    source_message_index: int
    role: str
    message: Json
    kind: str
    tool_name: str = ""
    tool_arguments: Json = field(default_factory=dict)
    tool_call_id: str = ""
    paired_step_index: Optional[int] = None
    # Internal event coordinate only. ``message`` always remains the complete
    # source message; sibling tool calls are never removed from it.
    tool_call_index: Optional[int] = None

    @property
    def is_tool_return(self) -> bool:
        return self.role == "tool" or self.kind == "tool_return"


@dataclass(frozen=True)
class WriteEvent:
    call_step: int
    return_step: int
    tool_name: str
    path: str
    arguments: Json


@dataclass(frozen=True)
class BuildEvent:
    call_step: int
    return_step: int
    signature: Tuple[str, str, str]
    outcome: str
    diagnostic: str


@dataclass
class ParsedTrajectory:
    data_id_hash: str
    score: int
    original_query: str
    steps: List[Step]
    terminal_files: Dict[str, str]
    states: List[Dict[str, str]]
    state_hashes: List[str]
    writes: List[WriteEvent]
    builds: List[BuildEvent]
    source_provenance: Json
    audit: List[Json] = field(default_factory=list)
    # Canonical full-pool rows expose complete path listings but only the file
    # bytes actually read or replayed. Keep both without inventing contents.
    known_paths_states: List[List[str]] = field(default_factory=list)


@dataclass(frozen=True)
class LabelledStep:
    index: int
    message: Json
    loss: int
    source_message_index: int
    kind: str
    tool_name: str = ""
    tool_call_index: Optional[int] = None
    tool_call_id: str = ""
    paired_step_index: Optional[int] = None


@dataclass
class FileTrajectory:
    path: str
    start_index: Optional[int]
    end_index: Optional[int]
    labelled_steps: List[LabelledStep]
    positive_edit_indices: List[int]
    support_indices: List[int]
    build_indices: List[int]


@dataclass
class Candidate:
    workflow: str
    candidate_id: str
    source_data_id_hash: str
    target_files: List[str]
    interval_type: str
    start_state_index: int
    prefix: List[LabelledStep]
    target: List[LabelledStep]
    query: str = ""
    query_notes: str = ""
    metadata: Json = field(default_factory=dict)
    rejection_reasons: List[str] = field(default_factory=list)

    @property
    def accepted(self) -> bool:
        return not self.rejection_reasons


def message_text(message: Mapping[str, Any]) -> str:
    return content_text(message.get("content"))


def content_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        chunks: List[str] = []
        for item in content:
            if isinstance(item, str):
                chunks.append(item)
            elif isinstance(item, Mapping):
                if "text" in item:
                    chunks.append(str(item.get("text") or ""))
                else:
                    chunks.append(str(dict(item)))
        return "\n".join(chunks)
    if content is None:
        return ""
    return str(content)

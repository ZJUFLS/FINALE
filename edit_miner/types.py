from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


JsonDict = Dict[str, Any]


@dataclass
class ToolCallRecord:
    message_idx: int
    call_idx: int
    name: str
    arguments: JsonDict
    call_id: str = ""
    assistant_text: str = ""
    reasoning: str = ""
    response_msg_idx: Optional[int] = None
    response_text: str = ""
    response_payload: Optional[JsonDict] = None


@dataclass
class EditEvent:
    op_type: str
    file_path: str
    before_content: Optional[str]
    after_content: Optional[str]
    before_exists: bool
    after_exists: bool
    message_idx: int
    response_msg_idx: Optional[int]
    tool_call_idx: int
    tool_call_id: str = ""
    status: str = "success"
    warnings: List[str] = field(default_factory=list)
    snapshot_before: Dict[str, str] = field(default_factory=dict)
    snapshot_after: Dict[str, str] = field(default_factory=dict)
    snapshot_paths_before: List[str] = field(default_factory=list)
    snapshot_paths_after: List[str] = field(default_factory=list)
    read_observations_before: List[JsonDict] = field(default_factory=list)
    read_observations_after: List[JsonDict] = field(default_factory=list)


@dataclass
class ReplayResult:
    events: List[EditEvent]
    final_files: Dict[str, str]
    known_paths: List[str]
    audit: List[JsonDict]


@dataclass
class FileUnit:
    unit_id: str
    unit_type: str
    data_id: str
    line_no: int
    target_files: List[str]
    context_snapshot: Dict[str, str]
    context_paths: List[str]
    target_start_msg_idx: int
    target_end_msg_idx: int
    event_indices: List[int]
    raw_messages: List[JsonDict]
    target_messages: List[JsonDict]
    context_read_observations: List[JsonDict] = field(default_factory=list)
    original_user_query: str = ""
    generated_query: str = ""
    query_notes: str = ""
    query_status: str = "missing"
    leak_warnings: List[str] = field(default_factory=list)
    validation_signal: str = "n/a"
    audit_warnings: List[str] = field(default_factory=list)
    source_name: str = ""
    source_path: str = ""
    raw_tools: List[JsonDict] = field(default_factory=list)
    row_meta: JsonDict = field(default_factory=dict)

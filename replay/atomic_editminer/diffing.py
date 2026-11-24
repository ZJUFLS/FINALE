from __future__ import annotations

from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from .util import lexical_tokens, substantive


@dataclass(frozen=True)
class ChangeBlock:
    before_start: int
    before_end: int
    after_start: int
    after_end: int
    deleted_tokens: Tuple[str, ...]
    added_tokens: Tuple[str, ...]
    ambiguous_source: bool

    @property
    def is_substantive(self) -> bool:
        return any(substantive(token) for token in self.deleted_tokens + self.added_tokens)


def diff_change_blocks(before: str, after: str) -> List[ChangeBlock]:
    """Line-first, token-within-hunk Diff used by the frozen TerminalMatch."""
    before_lines = before.splitlines()
    after_lines = after.splitlines()
    before_offsets = _line_token_offsets(before_lines)
    after_offsets = _line_token_offsets(after_lines)
    blocks: List[ChangeBlock] = []
    line_matcher = SequenceMatcher(None, before_lines, after_lines, autojunk=False)
    for tag, i1, i2, j1, j2 in line_matcher.get_opcodes():
        if tag == "equal":
            continue
        before_chunk = "\n".join(before_lines[i1:i2])
        after_chunk = "\n".join(after_lines[j1:j2])
        before_tokens = lexical_tokens(before_chunk)
        after_tokens = lexical_tokens(after_chunk)
        matcher = SequenceMatcher(None, before_tokens, after_tokens, autojunk=False)
        for token_tag, bi1, bi2, aj1, aj2 in matcher.get_opcodes():
            if token_tag == "equal":
                continue
            deleted = tuple(before_tokens[bi1:bi2])
            added = tuple(after_tokens[aj1:aj2])
            global_b1 = before_offsets[i1] + bi1
            global_b2 = before_offsets[i1] + bi2
            global_a1 = after_offsets[j1] + aj1
            global_a2 = after_offsets[j1] + aj2
            ambiguous = _source_ambiguous(
                lexical_tokens(before), lexical_tokens(after),
                global_b1, global_b2, global_a1, global_a2, deleted, added,
            )
            blocks.append(
                ChangeBlock(global_b1, global_b2, global_a1, global_a2, deleted, added, ambiguous)
            )
    substantive_blocks = [block for block in blocks if block.is_substantive]
    # Repeated source fragments can make SequenceMatcher express one logical
    # replacement as a boundary insertion plus a later deletion. If either side
    # is ambiguous, neither half is a uniquely positioned terminal contribution.
    if (
        any(block.ambiguous_source for block in substantive_blocks)
        and any(block.added_tokens for block in substantive_blocks)
        and any(block.deleted_tokens for block in substantive_blocks)
    ):
        substantive_blocks = [
            ChangeBlock(
                block.before_start, block.before_end, block.after_start, block.after_end,
                block.deleted_tokens, block.added_tokens, True,
            )
            for block in substantive_blocks
        ]
    return substantive_blocks


def terminal_match(before: str, after: str, terminal: Optional[str]) -> bool:
    """Return true only for a substantive, position-aligned, unambiguous surviving change."""
    blocks = diff_change_blocks(before, after)
    if not blocks:
        return False
    if terminal is None:
        # A full-file deletion is position-unique by path. Partial edits cannot survive a missing file.
        return not after and any(block.deleted_tokens and block.is_substantive for block in blocks)
    after_tokens = lexical_tokens(after)
    terminal_tokens = lexical_tokens(terminal)
    mapping = _equal_mapping(after_tokens, terminal_tokens)
    for block in blocks:
        if block.ambiguous_source:
            continue
        if block.added_tokens and _addition_survives(block, after_tokens, terminal_tokens, mapping):
            return True
        if block.deleted_tokens and _deletion_survives(block, after_tokens, terminal_tokens, mapping):
            return True
    return False


def _line_token_offsets(lines: Sequence[str]) -> List[int]:
    offsets = [0]
    total = 0
    for line in lines:
        total += len(lexical_tokens(line))
        offsets.append(total)
    return offsets


def _source_ambiguous(
    before: Sequence[str],
    after: Sequence[str],
    b1: int,
    b2: int,
    a1: int,
    a2: int,
    deleted: Sequence[str],
    added: Sequence[str],
) -> bool:
    substantive_deleted = tuple(token for token in deleted if substantive(token))
    if substantive_deleted and _count_occurrences(before, substantive_deleted) > 1:
        return True
    if not deleted:
        # Pure insertion must have a uniquely identifiable source-side location.
        if not before:
            return False
        return not _unique_gap(before, b1)
    return False


def _equal_mapping(source: Sequence[str], target: Sequence[str]) -> Dict[int, int]:
    mapping: Dict[int, int] = {}
    matcher = SequenceMatcher(None, source, target, autojunk=False)
    for tag, i1, i2, j1, _j2 in matcher.get_opcodes():
        if tag != "equal":
            continue
        for offset in range(i2 - i1):
            mapping[i1 + offset] = j1 + offset
    return mapping


def _addition_survives(
    block: ChangeBlock,
    after: Sequence[str],
    terminal: Sequence[str],
    mapping: Dict[int, int],
) -> bool:
    for index in range(block.after_start, block.after_end):
        if index >= len(after) or not substantive(after[index]) or index not in mapping:
            continue
        if _uniquely_aligned(index, after, terminal, mapping):
            return True
    return False


def _deletion_survives(
    block: ChangeBlock,
    after: Sequence[str],
    terminal: Sequence[str],
    mapping: Dict[int, int],
) -> bool:
    deleted = tuple(token for token in block.deleted_tokens if substantive(token))
    if not deleted:
        return False
    gap = block.after_start
    left = gap - 1 if gap > 0 else None
    right = gap if gap < len(after) else None
    if left is not None and (left not in mapping or not _uniquely_aligned(left, after, terminal, mapping)):
        return False
    if right is not None and (right not in mapping or not _uniquely_aligned(right, after, terminal, mapping)):
        return False
    if left is None and right is None:
        return not terminal
    start = mapping[left] + 1 if left is not None else 0
    end = mapping[right] if right is not None else len(terminal)
    if start > end:
        return False
    local = terminal[max(0, start - 4):min(len(terminal), end + 4)]
    return _count_occurrences(local, deleted) == 0


def _uniquely_aligned(
    index: int,
    source: Sequence[str],
    target: Sequence[str],
    mapping: Dict[int, int],
) -> bool:
    target_index = mapping[index]
    for radius in range(0, 7):
        start = max(0, index - radius)
        end = min(len(source), index + radius + 1)
        mapped = [mapping.get(i) for i in range(start, end)]
        if any(item is None for item in mapped):
            continue
        mapped_int = [int(item) for item in mapped if item is not None]
        if mapped_int != list(range(mapped_int[0], mapped_int[0] + len(mapped_int))):
            continue
        phrase = tuple(source[start:end])
        if not any(substantive(token) for token in phrase):
            continue
        if _count_occurrences(source, phrase) == 1 and _count_occurrences(target, phrase) == 1:
            return True
    return False


def _unique_gap(tokens: Sequence[str], gap: int) -> bool:
    for radius in range(1, 7):
        left = tuple(tokens[max(0, gap - radius):gap])
        right = tuple(tokens[gap:min(len(tokens), gap + radius)])
        signature = left + right
        if signature and _count_occurrences(tokens, signature) == 1:
            return True
    return gap in {0, len(tokens)}


def _count_occurrences(haystack: Sequence[str], needle: Sequence[str]) -> int:
    if not needle or len(needle) > len(haystack):
        return 0
    return sum(
        1
        for index in range(0, len(haystack) - len(needle) + 1)
        if tuple(haystack[index:index + len(needle)]) == tuple(needle)
    )

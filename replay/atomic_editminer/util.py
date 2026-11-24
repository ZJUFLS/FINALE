from __future__ import annotations

import hashlib
import json
import os
import posixpath
import re
from pathlib import PurePosixPath
from typing import Any, Iterable, Mapping, Sequence


GENERATED_PARTS = {
    "node_modules", "dist", "build", ".git", ".cache", "coverage",
    ".next", ".nuxt", "vendor", "target", "__pycache__",
}
BINARY_SUFFIXES = {
    ".png", ".jpg", ".jpeg", ".gif", ".webp", ".ico", ".pdf", ".zip",
    ".tar", ".gz", ".woff", ".woff2", ".ttf", ".eot", ".mp3", ".mp4",
    ".mov", ".avi", ".bin", ".lockb",
}


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def state_hash(files: Mapping[str, str]) -> str:
    return sha256_text(canonical_json(dict(sorted(files.items()))))


def stable_id(*parts: str, length: int = 20) -> str:
    return sha256_text("\x1f".join(parts))[:length]


def normalize_path(path: str) -> str:
    cleaned = str(path or "").strip().replace("\\", "/")
    match = re.match(r"^/workspace/app-[^/]+/?(.*)$", cleaned)
    if match:
        cleaned = match.group(1)
    cleaned = cleaned.lstrip("/")
    normalized = posixpath.normpath(cleaned)
    if normalized in {"", "."}:
        return "."
    if normalized == ".." or normalized.startswith("../"):
        raise ValueError("path_traversal")
    return normalized


def is_trainable_file(path: str) -> bool:
    try:
        normalized = normalize_path(path)
    except ValueError:
        return False
    parts = PurePosixPath(normalized).parts
    if any(part in GENERATED_PARTS for part in parts):
        return False
    suffix = PurePosixPath(normalized).suffix.lower()
    return suffix not in BINARY_SUFFIXES


def redact_locator(path: str) -> dict:
    stat = os.stat(path)
    return {
        "source_basename": os.path.basename(path),
        "size_bytes": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
        "locator_sha256": sha256_text(os.path.abspath(path)),
    }


def lexical_tokens(text: str) -> list[str]:
    return re.findall(r"[A-Za-z_][A-Za-z0-9_]*|\d+(?:\.\d+)?|[^\w\s]", text, re.UNICODE)


def substantive(token: str) -> bool:
    return bool(re.search(r"[\w]", token, re.UNICODE))

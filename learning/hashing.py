"""Canonical hashing utilities for governance (Milestones 4.5 -> 5).

All hashes must be deterministic across platforms and Python versions.
We standardise on:
 - UTF-8 encoding
 - JSON serialization with sort_keys=True and no whitespace variance
 - For file aggregates: stable ordering (path relative to root, lexicographically)

Provided helpers:
 - hash_json_obj(obj) -> sha256 hex
 - hash_file(path) -> sha256 hex of raw bytes
 - hash_text_lines(lines) -> sha256 hex of joined lines with '\n'
 - hash_corpus_sessions(session_file_paths) -> (per_file: dict[path->hash], aggregate_hash)
"""

from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
from typing import Iterable, Dict, Any, Tuple


def hash_json_obj(obj: Any) -> str:
    """Return sha256 hex of a JSON-serializable object with canonical formatting."""
    data = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return sha256(data).hexdigest()


def hash_file(path: str | Path) -> str:
    h = sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def hash_text_lines(lines: Iterable[str]) -> str:
    joined = "\n".join(lines).encode("utf-8")
    return sha256(joined).hexdigest()


def hash_corpus_sessions(session_file_paths: Iterable[str | Path]) -> Tuple[Dict[str, str], str]:
    """Hash each session action JSON file and compute a deterministic aggregate.

    Aggregate strategy: lexicographically sorted list of
        "{relative_path}|{file_hash}"
    joined by newlines, hashed again.
    """

    per_file: Dict[str, str] = {}
    norm_paths = []
    for p in session_file_paths:
        p = Path(p)
        if not p.exists():
            continue
        h = hash_file(p)
        # store path relative to repository root if possible
        try:
            rel = p.relative_to(Path.cwd())
        except Exception:
            rel = p.name
        per_file[str(rel)] = h
        norm_paths.append((str(rel), h))
    norm_paths.sort(key=lambda x: x[0])
    aggregate_hash = hash_text_lines([f"{path}|{h}" for path, h in norm_paths])
    return per_file, aggregate_hash


__all__ = [
    "hash_json_obj",
    "hash_file",
    "hash_text_lines",
    "hash_corpus_sessions",
]

"""Compute per-session and aggregate corpus hashes for expert sessions.

Usage (example):
  python -m learning.hash_corpus --sessions-dir corpora/expert/sessions --out corpora/expert/corpus_hash.json

Emits JSON:
  {
    "per_file": {"corpora/expert/sessions/demo_expert_v1.actions.json": "<sha256>"},
    "aggregate": "<sha256>",
    "n_sessions": 1
  }
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List

from .hashing import hash_corpus_sessions


def discover_session_files(sessions_dir: str) -> List[Path]:
    p = Path(sessions_dir)
    if not p.exists():
        return []
    return sorted([f for f in p.glob("*.actions.json") if f.is_file()])


def main() -> None:
    ap = argparse.ArgumentParser(description="Hash expert corpus session action files")
    ap.add_argument("--sessions-dir", required=True, help="Directory containing *.actions.json")
    ap.add_argument("--out", required=True, help="Path to write corpus_hash JSON")
    args = ap.parse_args()

    files = discover_session_files(args.sessions_dir)
    per_file, aggregate = hash_corpus_sessions(files)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"per_file": per_file, "aggregate": aggregate, "n_sessions": len(per_file)}, f, sort_keys=True)
    print(json.dumps({"corpus_hash": aggregate, "n_sessions": len(per_file)}))


if __name__ == "__main__":  # pragma: no cover
    main()

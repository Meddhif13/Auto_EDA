"""Compute SHA256 hashes for expert session action sequences.

Usage:
  python scripts/hash_sessions.py --sessions corpora/expert/sessions --out metadata/session_hashes.json

Outputs a JSON mapping of session file -> {hash, count} where the hash is over the
joined action tokens separated by newlines (same convention as ground truth hashing).
"""
from __future__ import annotations

import argparse
import json
import hashlib
from pathlib import Path


def hash_actions(actions: list[str]) -> str:
    return hashlib.sha256("\n".join(actions).encode("utf-8")).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sessions", default="corpora/expert/sessions", help="Directory containing *actions.json files")
    ap.add_argument("--out", help="Optional JSON output path")
    args = ap.parse_args()

    sess_dir = Path(args.sessions)
    results = {}
    for f in sorted(sess_dir.glob("*.actions.json")):
        with f.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
        raw_actions = data.get("actions", [])
        # Ensure all are strings (defensive)
        actions = [a if isinstance(a, str) else json.dumps(a, sort_keys=True) for a in raw_actions]
        h = hash_actions(actions)
        results[str(f)] = {"hash": h, "count": len(actions)}

    print(json.dumps(results, indent=2))
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":  # pragma: no cover
    main()

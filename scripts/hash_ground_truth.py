"""Compute SHA256 hashes for ground truth YAML action lists.

Usage:
  python scripts/hash_ground_truth.py ground_truth_templates/real/titanic.yaml \
      ground_truth_templates/real/telco.yaml

Prints a JSON object mapping file-> {hash, count} and can optionally
write to a JSON file via --out.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import yaml


def hash_file(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    actions = data.get("expected_actions", []) or []
    # Keep only string tokens; ignore comments & non-strings
    tokens = [a for a in actions if isinstance(a, str)]
    joined = "\n".join(tokens).encode("utf-8")
    h = hashlib.sha256(joined).hexdigest()
    return {"hash": h, "count": len(tokens)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+", help="YAML files to hash")
    ap.add_argument("--out", help="Optional JSON output path")
    args = ap.parse_args()

    results = {}
    for p in args.paths:
        path = Path(p)
        results[str(path)] = hash_file(path)

    print(json.dumps(results, indent=2))
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":  # pragma: no cover
    main()

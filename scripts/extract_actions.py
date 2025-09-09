"""Utility to extract action::column tokens from a log JSON.

Usage:
  python scripts/extract_actions.py --log path/to/log.json [--unique]

If --unique is supplied, only the first occurrence of each token is emitted
preserving order. Otherwise all fired tokens (including duplicates) are printed.

This is ancillary tooling for Milestone 4.5 corpus/YAML alignment.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def load_tokens(log_path: str, unique: bool) -> list[str]:
    with open(log_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    seen = set()
    tokens: list[str] = []
    for step in data.get("steps", []):
        action = step.get("action", {})
        a = action.get("action")
        col = action.get("column")
        if not a:
            continue
        token = f"{a}::{col}" if col else a
        if unique:
            if token in seen:
                continue
            seen.add(token)
        tokens.append(token)
    return tokens


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", required=True, help="Path to a log JSON produced by run_pipeline")
    ap.add_argument("--unique", action="store_true", help="Only emit first occurrence of each token")
    args = ap.parse_args()
    toks = load_tokens(args.log, args.unique)
    for t in toks:
        print(t)


if __name__ == "__main__":  # pragma: no cover
    main()

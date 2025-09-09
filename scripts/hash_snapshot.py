"""Unified hash snapshot generator.

Purpose:
  Produce an auditable, deterministic snapshot JSON capturing the current
  hashes of:
    - Ground truth YAML expected action lists
    - Expert session action sequences (*.actions.json)
  Plus lightweight integrity checks and a combined root hash for quick
  change detection (suitable for gating RL training / CI steps).

Usage:
    python scripts/hash_snapshot.py \
            --ground-truth-dir ground_truth_templates \
            --sessions-dir corpora/expert/sessions \
            --out metadata/hash_snapshot_latest.json \
            --summary-csv metadata/dataset_action_summary.csv

Flags:
    --include-synthetic   Include non-real YAMLs (default: include all). Deprecated
                                                flag kept for future filtering expansion.
    --fail-on-mismatch    Non‑zero exit if any integrity check fails.
    --summary-csv         Path to write compact CSV summary (dataset, counts, hashes). Default metadata/dataset_action_summary.csv
    --no-summary-csv      Skip writing the CSV summary.
    --exclude-auto        Exclude *_auto_v# session variants in summary CSV (default)
    --include-auto        Include *_auto_v# session variants (overrides --exclude-auto)

Snapshot schema (version 1):
  {
    "snapshot_version": 1,
    "generated_utc": ISO8601Z,
    "commit_sha": <git HEAD or "UNKNOWN_GIT">,
    "ground_truth": [ {path, hash, count} ... ],
    "sessions": [ {path, hash, count} ... ],
    "integrity": {
        "session_counts_match_ground_truth": bool,
        "duplicate_session_action_hashes": [hash,...],
        "unmatched_ground_truth_basenames": [..],
        "unmatched_session_basenames": [..]
    },
    "root_hash": sha256 over canonical JSON of {ground_truth,sessions}
  }

Determinism:
  - Entries are sorted by path.
  - root_hash uses canonical (sorted keys, (",":":") separators) JSON of
    {"ground_truth": [...], "sessions": [...]} only.

Exit codes:
  0 success, 5 integrity failure (when --fail-on-mismatch), 1 unexpected error.
"""
from __future__ import annotations

import argparse, hashlib, json, os, sys, subprocess, datetime, re, csv
from pathlib import Path
from typing import List, Dict, Any

import yaml


CANON_SEP = (",", ":")


def _git_commit_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return "UNKNOWN_GIT"


def _canonical_bytes(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=CANON_SEP).encode("utf-8")


def _hash_action_list(tokens: List[str]) -> str:
    return hashlib.sha256("\n".join(tokens).encode("utf-8")).hexdigest()


def _hash_ground_truth_yaml(path: Path) -> dict:
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    actions = data.get("expected_actions", []) or []
    tokens = []
    for a in actions:
        if isinstance(a, str):
            tokens.append(a)
        else:
            # Deterministic JSON representation of structured rule actions
            try:
                tokens.append(json.dumps(a, sort_keys=True))
            except Exception:
                # Fallback: string coercion
                tokens.append(str(a))
    return {
        "path": str(path).replace("\\", "/"),
        "hash": _hash_action_list(tokens),
        "count": len(tokens),
    }


def _hash_session_file(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    raw = data.get("actions", []) or []
    tokens = [a if isinstance(a, str) else json.dumps(a, sort_keys=True) for a in raw]
    return {
        "path": str(path).replace("\\", "/"),
        "hash": _hash_action_list(tokens),
        "count": len(tokens),
    }


def _integrity_checks(gt_entries: List[dict], sess_entries: List[dict]) -> dict:
    """Compute integrity stats with normalization.

    Normalization rule: strip a trailing pattern of (_auto)?_v<digits> from the
    basename (after removing known extensions). This collapses pairs like:
      adult            <-> adult_v1
      syn_x_v1         <-> syn_x_v1_auto_v1
    so that governance reports do not spam unmatched lists purely due to
    version / auto suffix decoration.
    """

    def stem(p: str) -> str:
        base = Path(p).name
        for suf in [".actions.json", ".yaml", ".yml"]:
            if base.endswith(suf):
                base = base[: -len(suf)]
        return base

    def normalize(name: str) -> str:
        # Remove trailing (_auto)?_v# segments; also collapse double version suffixes.
        n = re.sub(r'(?:_auto)?_v\d+$', '', name)
        n = re.sub(r'_v\d+$', '', n)
        return n

    gt_raw = {stem(e["path"]): e for e in gt_entries}
    sess_raw = {stem(e["path"]): e for e in sess_entries}

    # Build normalized maps (first occurrence wins)
    gt_norm: Dict[str, dict] = {}
    for k, v in gt_raw.items():
        gt_norm.setdefault(normalize(k), v)
    sess_norm: Dict[str, dict] = {}
    for k, v in sess_raw.items():
        sess_norm.setdefault(normalize(k), v)

    shared_norm = set(gt_norm) & set(sess_norm)
    counts_match = all(gt_norm[k]["count"] == sess_norm[k]["count"] for k in shared_norm)

    duplicate_hashes = []
    seen: Dict[str, List[str]] = {}
    for e in sess_entries:
        h = e["hash"]
        seen.setdefault(h, []).append(e["path"])
    for h, paths in seen.items():
        if len(paths) > 1:
            duplicate_hashes.append(h)

    # Unmatched are those raw stems whose normalized form did not find a partner
    unmatched_gt = [k for k in gt_raw if normalize(k) not in shared_norm]
    unmatched_sess = [k for k in sess_raw if normalize(k) not in shared_norm]

    return {
        "session_counts_match_ground_truth": counts_match,
        "duplicate_session_action_hashes": sorted(duplicate_hashes),
        "unmatched_ground_truth_basenames": sorted(unmatched_gt),
        "unmatched_session_basenames": sorted(unmatched_sess),
        "normalization_rule": "strip (?:_auto)?_v<digits> suffix",
    }


def build_snapshot(ground_truth_dir: str, sessions_dir: str) -> dict:
    gt_files = sorted(Path(ground_truth_dir).rglob("*.yml")) + sorted(Path(ground_truth_dir).rglob("*.yaml"))
    gt_entries = [_hash_ground_truth_yaml(f) for f in gt_files]
    sess_files = sorted(Path(sessions_dir).glob("*.actions.json"))
    sess_entries = [_hash_session_file(f) for f in sess_files]
    # Deterministic ordering
    gt_entries = sorted(gt_entries, key=lambda d: d["path"])
    sess_entries = sorted(sess_entries, key=lambda d: d["path"])
    root_material = {"ground_truth": gt_entries, "sessions": sess_entries}
    root_hash = hashlib.sha256(_canonical_bytes(root_material)).hexdigest()
    integrity = _integrity_checks(gt_entries, sess_entries)
    snapshot = {
        "snapshot_version": 1,
        "generated_utc": datetime.datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ"),
        "commit_sha": _git_commit_sha(),
        "ground_truth": gt_entries,
        "sessions": sess_entries,
        "integrity": integrity,
        "root_hash": root_hash,
        "tooling": {
            "script": "scripts/hash_snapshot.py",
            "hash_ground_truth_script": "scripts/hash_ground_truth.py",
            "hash_sessions_script": "scripts/hash_sessions.py",
        },
    }
    return snapshot


def _summary_write_csv(snapshot: dict, csv_path: str, exclude_auto: bool = True) -> None:
    """Write compact dataset summary CSV.

    Columns:
      dataset: normalized dataset name (version/_auto suffix stripped)
      ground_truth_count/hash, session_count/hash, hash_match.
    """
    def stem(p: str) -> str:
        base = Path(p).name
        for suf in [".actions.json", ".yaml", ".yml"]:
            if base.endswith(suf):
                base = base[: -len(suf)]
        return base
    def normalize(name: str) -> str:
        n = re.sub(r'(?:_auto)?_v\d+$', '', name)
        n = re.sub(r'_v\d+$', '', n)
        return n
    gt_rows = snapshot.get("ground_truth", [])
    sess_rows = snapshot.get("sessions", [])
    gt_map = {}
    for e in gt_rows:
        gt_map.setdefault(normalize(stem(e["path"])), e)
    sess_map = {}
    for e in sess_rows:
        sname = stem(e["path"])
        if exclude_auto and re.search(r'_auto_v\d+$', sname):
            continue
        sess_map.setdefault(normalize(sname), e)
    datasets = sorted(set(gt_map) | set(sess_map))
    Path(csv_path).parent.mkdir(parents=True, exist_ok=True)
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["dataset","ground_truth_count","ground_truth_hash","session_count","session_hash","hash_match"])
        for d in datasets:
            g = gt_map.get(d); s = sess_map.get(d)
            gh = g.get("hash") if g else ""
            sh = s.get("hash") if s else ""
            gcount = g.get("count") if g else ""
            scount = s.get("count") if s else ""
            match = "" if not (gh and sh) else str(gh == sh).lower()
            w.writerow([d, gcount, gh, scount, sh, match])


def main() -> int:
    ap = argparse.ArgumentParser(description="Create unified hash snapshot for governance.")
    ap.add_argument("--ground-truth-dir", default="ground_truth_templates", help="Root directory containing YAML ground truth templates")
    ap.add_argument("--sessions-dir", default="corpora/expert/sessions", help="Directory containing *.actions.json session files")
    ap.add_argument("--out", default=None, help="Output JSON path (default metadata/hash_snapshot_<timestamp>.json)")
    ap.add_argument("--fail-on-mismatch", action="store_true", help="Exit code 5 if any integrity issue detected")
    ap.add_argument("--summary-csv", default="metadata/dataset_action_summary.csv", help="Path to write dataset summary CSV")
    ap.add_argument("--no-summary-csv", action="store_true", help="Disable writing summary CSV")
    auto_grp = ap.add_mutually_exclusive_group()
    auto_grp.add_argument("--exclude-auto", action="store_true", default=True, help="Exclude *_auto_v# session variants (default)")
    auto_grp.add_argument("--include-auto", action="store_true", help="Include *_auto_v# session variants")
    args = ap.parse_args()
    try:
        snapshot = build_snapshot(args.ground_truth_dir, args.sessions_dir)
        out_path: Path
        if args.out:
            out_path = Path(args.out)
        else:
            ts = datetime.datetime.utcnow().strftime("%Y%m%d_%H%M%S")
            out_path = Path("metadata") / f"hash_snapshot_{ts}.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(snapshot, indent=2, sort_keys=True), encoding="utf-8")
        summary_path = None
        if not args.no_summary_csv and args.summary_csv:
            try:
                _summary_write_csv(snapshot, args.summary_csv, exclude_auto=(not args.include_auto))
                summary_path = args.summary_csv
            except Exception as cse:
                print(f"Warning: failed writing summary CSV: {cse}", file=sys.stderr)
        print(json.dumps({"status": "ok", "snapshot": str(out_path), "root_hash": snapshot["root_hash"], "integrity": snapshot["integrity"], "summary_csv": summary_path}, indent=2))
        # Decide failure condition
        integ = snapshot["integrity"]
        integrity_ok = (
            integ["session_counts_match_ground_truth"]
            and not integ["duplicate_session_action_hashes"]
            and not integ["unmatched_ground_truth_basenames"]
            and not integ["unmatched_session_basenames"]
        )
        if args.fail_on_mismatch and not integrity_ok:
            return 5
        return 0
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())

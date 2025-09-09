#!/usr/bin/env python
"""Generate a lightweight manifest for supplied CSV datasets.

For each input CSV (glob or explicit path) we record:
  dataset_id (derived from filename stem)
  path (relative path stored as given)
  sha256 (file content hash)
  n_rows, n_cols
  n_numeric, n_categorical (pandas inferred dtypes)
  missing_cell_pct (overall)
  generated_utc (ISO8601 Z)
Optionally a target column can be specified via --target <col>:<dataset_id>[,<col>:<dataset_id2>...]
which will only be included if that column exists in the file.

Output: datasets/manifest.json (sorted by dataset_id) + prints resulting hash (sha256 of canonical JSON)
Exit codes: 0 success, 1 failure
"""
import argparse, json, hashlib, sys
from pathlib import Path
from datetime import datetime
import pandas as pd

CANON_SEP = (",", ":")


def canonical_bytes(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=CANON_SEP).encode("utf-8")


def hash_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_target_map(s: str):
    mapping = {}
    if not s:
        return mapping
    for part in s.split(","):
        if not part.strip():
            continue
        try:
            col, ds = part.split(":", 1)
            mapping[ds.strip()] = col.strip()
        except ValueError:
            pass
    return mapping


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+", help="CSV dataset paths or globs (quoted)")
    ap.add_argument("--out", default="datasets/manifest.json")
    ap.add_argument("--target", help="target_col:dataset_id[,target_col2:dataset_id2] mapping", default=None)
    ap.add_argument("--fail-on-missing", action="store_true", help="Fail if any path/glob yields no files")
    args = ap.parse_args()
    files = []
    for p in args.paths:
        pth = Path(p)
        if any(ch in p for ch in ["*", "?", "["]):
            import glob
            matches = [Path(m) for m in glob.glob(p)]
            files.extend(matches)
        else:
            files.append(pth)
    files = [f for f in files if f.exists()]
    if not files:
        if args.fail_on_missing:
            print("No input files found", file=sys.stderr)
            return 1
        else:
            print("No input files found; producing empty manifest")
    target_map = parse_target_map(args.target)
    entries = []
    for f in files:
        try:
            df = pd.read_csv(f, nrows=50000)  # safety cap
            n_rows, n_cols = df.shape
            num_cols = df.select_dtypes(include=["number"]).columns
            cat_cols = [c for c in df.columns if c not in num_cols]
            miss_pct = float(df.isna().sum().sum()) / float(n_rows * n_cols) if n_rows and n_cols else 0.0
            ds_id = f.stem.lower().replace(" ", "_")
            target_col = None
            if ds_id in target_map and target_map[ds_id] in df.columns:
                target_col = target_map[ds_id]
            # deterministic timestamp surrogate: derive pseudo-UTC time from first 8 hex of file hash to avoid nondeterministic rebuilds
            file_hash = hash_file(f)
            pseudo_time = datetime.utcfromtimestamp(int(file_hash[:8], 16) % (3600*24) ).strftime("%H:%M:%S")
            entry = {
                "dataset_id": ds_id,
                "path": str(f),
                "sha256": file_hash,
                "n_rows": int(n_rows),
                "n_cols": int(n_cols),
                "n_numeric": int(len(num_cols)),
                "n_categorical": int(len(cat_cols)),
                "missing_cell_pct": round(miss_pct, 6),
                "target_column": target_col,
                "generated_utc": f"1970-01-01T{pseudo_time}Z",
            }
            entries.append(entry)
        except Exception as e:
            print(f"Failed to process {f}: {e}", file=sys.stderr)
    # sort & dedupe by dataset_id keeping last occurrence
    dedup = {}
    for e in entries:
        dedup[e["dataset_id"]] = e
    ordered = [dedup[k] for k in sorted(dedup)]
    manifest = {"version": 1, "datasets": ordered}
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(canonical_bytes(manifest))
    manifest_hash = hashlib.sha256(out_path.read_bytes()).hexdigest()
    print(manifest_hash)
    return 0

if __name__ == "__main__":
    sys.exit(main())

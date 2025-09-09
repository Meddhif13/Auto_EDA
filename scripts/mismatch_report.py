"""Generate a mismatch summary CSV after normalization.

Outputs mismatch_report.csv with columns:
 dataset_id, classification, len_expected, len_observed, missing_core, unexpected_core, unexpected_benign
"""
from __future__ import annotations
import json, csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SESS_DIR = ROOT / "corpora" / "expert" / "sessions"
OUT_CSV = ROOT / "corpora" / "expert" / "mismatch_report.csv"


def main() -> None:
    rows = []
    for sess in sorted(SESS_DIR.glob("*_auto_v1.actions.json")):
        data = json.loads(sess.read_text(encoding="utf-8"))
        val = data.get("validation", {})
        rows.append({
            "dataset_id": data.get("dataset_id"),
            "classification": val.get("classification"),
            "len_expected": val.get("len_expected"),
            "len_observed": val.get("len_observed"),
            "missing_core": len(val.get("missing_core", [])),
            "unexpected_core": len(val.get("unexpected_core", [])),
            "unexpected_benign": len(val.get("unexpected_benign", [])),
        })
    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else [])
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {OUT_CSV} ({len(rows)} rows)")

if __name__ == "__main__":
    main()

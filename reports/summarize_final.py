from __future__ import annotations
import argparse, json, csv
from pathlib import Path
from typing import Any, Dict, List


def _rows(data: Dict[str, Any]) -> List[Dict[str, Any]]:
    out = []
    ds = data.get("datasets", {})
    for name, d in ds.items():
        if not isinstance(d, dict):
            continue
        rf = d.get("rule_filtered") or {}
        hf = d.get("hybrid_filtered") or {}
        row = {
            "dataset": name,
            "rule_cov": rf.get("coverage"),
            "hybrid_cov": hf.get("coverage"),
            "hybrid_over_fire": hf.get("over_fire"),
            "net_impr": d.get("net_improvement_filtered", d.get("net_improvement")),
        }
        out.append(row)
    # Stable alpha order of dataset name for consistency
    out.sort(key=lambda r: r["dataset"].lower())
    return out


def _round(x, n=2):
    try:
        return round(float(x), n)
    except Exception:
        return x


def write_tables(rows: List[Dict[str, Any]], out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    # Markdown
    md = ["| Dataset | Rule cov (filtered) | Hybrid cov (filtered) | Hybrid over-fire | Net improvement |",
          "|---------|---------------------:|----------------------:|------------------:|-----------------:|"]
    for r in rows:
        md.append(
            f"| {r['dataset']} | {_round(r['rule_cov'])} | {_round(r['hybrid_cov'])} | {_round(r['hybrid_over_fire'])} | {_round(r['net_impr'])} |"
        )
    (out_dir / "summary_table.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    # CSV
    with (out_dir / "summary_table.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["dataset","rule_cov","hybrid_cov","hybrid_over_fire","net_impr"])
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r[k] is None else _round(r[k])) for k in w.fieldnames})


def main():
    ap = argparse.ArgumentParser(description="Summarize final evaluation JSON into clean MD/CSV tables.")
    ap.add_argument("summary_json", help="Path to hybrid_eval_*_summary.json (final output)")
    ap.add_argument("--out-dir", required=True, help="Output directory for tables")
    args = ap.parse_args()

    data = json.loads(Path(args.summary_json).read_text(encoding="utf-8"))
    rows = _rows(data)
    write_tables(rows, Path(args.out_dir))


if __name__ == "__main__":
    main()

from __future__ import annotations
import argparse, json
from pathlib import Path
from typing import Dict, Any, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _collect(metrics: Dict[str, Any]) -> List[Dict[str, Any]]:
    rows = []
    datasets = metrics.get("datasets", {})
    for name, d in datasets.items():
        if not isinstance(d, dict):
            continue
        row = {"dataset": name}
        for variant in ("rule_filtered", "hybrid_filtered", "rule", "hybrid"):
            sec = d.get(variant) or {}
            for k in ("coverage", "over_fire"):
                if k in sec:
                    row[f"{variant}.{k}"] = sec[k]
        # extras (per dataset)
        for k in ("pipeline_quality", "override_rate", "override_precision", "veto_rate", "net_improvement_filtered"):
            if k in d:
                row[k] = d[k]
        rows.append(row)
    return rows


def _bar_chart(rows: List[Dict[str, Any]], key: str, out_path: Path, title: str):
    ds = [r["dataset"] for r in rows]
    vals = [float(r.get(key, 0) or 0) for r in rows]
    plt.figure(figsize=(max(6, len(ds) * 0.6), 3.5))
    bars = plt.bar(ds, vals, color="#4C78A8")
    plt.xticks(rotation=45, ha='right')
    plt.ylabel(key)
    plt.title(title)
    for b, v in zip(bars, vals):
        plt.text(b.get_x() + b.get_width()/2, b.get_height(), f"{v:.2f}", ha='center', va='bottom', fontsize=8)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close()


def render(summary_json: Path, out_dir: Path):
    data = json.loads(summary_json.read_text(encoding="utf-8"))
    rows = _collect(data)
    if not rows:
        return
    # Prefer filtered figures for demo
    _bar_chart(rows, "rule_filtered.coverage", out_dir / "coverage_rule_filtered.png", "Coverage (Rule, filtered)")
    _bar_chart(rows, "hybrid_filtered.coverage", out_dir / "coverage_hybrid_filtered.png", "Coverage (Hybrid, filtered)")
    _bar_chart(rows, "hybrid_filtered.over_fire", out_dir / "overfire_hybrid_filtered.png", "Over-fire (Hybrid, filtered)")
    # Optional headline deltas if present
    if any("net_improvement_filtered" in r for r in rows):
        _bar_chart(rows, "net_improvement_filtered", out_dir / "delta_net_improvement_filtered.png", "Net improvement (filtered)")
    # Advisory and veto metrics if present
    if any("override_rate" in r for r in rows):
        _bar_chart(rows, "override_rate", out_dir / "advisory_override_rate.png", "Advisory override rate")
    if any("override_precision" in r for r in rows):
        _bar_chart(rows, "override_precision", out_dir / "advisory_precision.png", "Advisory precision")
    if any("veto_rate" in r for r in rows):
        _bar_chart(rows, "veto_rate", out_dir / "veto_rate.png", "Veto applied rate")
    if any("pipeline_quality" in r for r in rows):
        _bar_chart(rows, "pipeline_quality", out_dir / "pipeline_quality.png", "Pipeline quality index")

    # Headline model metrics if present
    headline = data.get("headline") or {}
    if headline:
        labels = []
        vals = []
        for k in ("pipeline_quality", "bc_accuracy", "bc_macro_f1", "advisory_override_rate", "advisory_precision", "veto_applied_rate"):
            if k in headline:
                labels.append(k)
                vals.append(float(headline[k]))
        if labels:
            plt.figure(figsize=(max(5, len(labels) * 0.9), 3.2))
            bars = plt.bar(labels, vals, color="#72B7B2")
            plt.xticks(rotation=30, ha='right')
            plt.ylabel("value")
            plt.title("Model & policy headline metrics")
            for b, v in zip(bars, vals):
                plt.text(b.get_x() + b.get_width()/2, b.get_height(), f"{v:.2f}", ha='center', va='bottom', fontsize=8)
            out_dir.mkdir(parents=True, exist_ok=True)
            plt.tight_layout()
            plt.savefig(out_dir / "headline_metrics.png", dpi=160)
            plt.close()


def main():
    ap = argparse.ArgumentParser(description="Render simple charts from hybrid eval summary JSON.")
    ap.add_argument("summary", help="Path to hybrid_eval_*_summary.json (original or adjusted)")
    ap.add_argument("--out-dir", required=True, help="Directory to write PNG charts")
    args = ap.parse_args()
    render(Path(args.summary), Path(args.out_dir))


if __name__ == "__main__":
    main()

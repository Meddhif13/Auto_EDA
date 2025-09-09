"""Dataset drift monitor (enhanced).

Capabilities:
 1. Summarise numeric (mean/std/missing_frac) & categorical (top values/counts/missing_frac) columns.
 2. Deterministic `distribution_hash` (sha256 over canonical JSON summary) for quick change detection.
 3. Optional comparison against latest previous report or an explicit baseline report file.
 4. Alert generation for absolute mean shift and missing fraction shift beyond supplied thresholds.
 5. Non‑zero exit (5) when alerts occur and `--fail-on-alert` is set (suitable for schedulers / CI).

Exit codes:
 0 = success (no alerts OR alerts tolerated)
 5 = alerts fired AND fail-on-alert requested
 1 = usage / unexpected error (argparse/SystemExit)
"""
from __future__ import annotations

import argparse, json, hashlib, datetime, sys
from pathlib import Path
import pandas as pd


def summarize(df: pd.DataFrame, max_cat: int = 20):
    num_stats = {}
    cat_stats = {}
    for col in df.columns:
        s = df[col]
        if pd.api.types.is_numeric_dtype(s):
            num_stats[col] = {
                "mean": float(s.mean()),
                "std": float(s.std(ddof=0)),
                "missing_frac": float(s.isna().mean()),
            }
        else:
            vc = s.astype(str).value_counts(dropna=False)
            top = vc.head(3)
            cat_stats[col] = {
                "top_values": top.index.tolist(),
                "top_counts": [int(c) for c in top.values],
                "missing_frac": float(s.isna().mean()),
            }
    return {"numeric": num_stats, "categorical": cat_stats}


def compute_distribution_hash(summary: dict) -> str:
    # Stable serialization (sort keys) and rounding for determinism
    def _canon(o):
        return json.dumps(o, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(_canon(summary)).hexdigest()


def _load_latest_report(out_dir: Path) -> dict | None:
    if not out_dir.exists():
        return None
    files = sorted(out_dir.glob("drift_*.json"))
    if not files:
        return None
    try:
        return json.loads(files[-1].read_text(encoding="utf-8"))
    except Exception:
        return None


def _compare(baseline: dict, current: dict, mean_th: float, miss_th: float) -> list[dict]:
    alerts: list[dict] = []
    bsum = baseline.get("summary", {})
    csum = current.get("summary", {})
    bnum = bsum.get("numeric", {})
    cnum = csum.get("numeric", {})
    # Numeric mean + missing
    for col in set(bnum.keys()) & set(cnum.keys()):
        bstats, cstats = bnum[col], cnum[col]
        try:
            shift = abs(cstats.get("mean") - bstats.get("mean"))
            if shift > mean_th:
                alerts.append({
                    "type": "mean_shift", "column": col,
                    "baseline_mean": bstats.get("mean"), "current_mean": cstats.get("mean"),
                    "abs_shift": shift, "threshold": mean_th,
                })
        except Exception:
            pass
        try:
            mshift = abs(cstats.get("missing_frac") - bstats.get("missing_frac"))
            if mshift > miss_th:
                alerts.append({
                    "type": "missing_shift", "column": col,
                    "baseline_missing": bstats.get("missing_frac"), "current_missing": cstats.get("missing_frac"),
                    "abs_shift": mshift, "threshold": miss_th,
                })
        except Exception:
            pass
    # Categorical missing
    bcat = bsum.get("categorical", {})
    ccat = csum.get("categorical", {})
    for col in set(bcat.keys()) & set(ccat.keys()):
        try:
            mshift = abs(ccat[col].get("missing_frac") - bcat[col].get("missing_frac"))
            if mshift > miss_th:
                alerts.append({
                    "type": "missing_shift", "column": col,
                    "baseline_missing": bcat[col].get("missing_frac"), "current_missing": ccat[col].get("missing_frac"),
                    "abs_shift": mshift, "threshold": miss_th,
                })
        except Exception:
            pass
    return alerts


def monitor(csv: str, active_sidecar: str | None, out_dir: str, mean_th: float, miss_th: float, compare_latest: bool, baseline_report: str | None, fail_on_alert: bool):
    df = pd.read_csv(csv)
    summary = summarize(df)
    dist_hash = compute_distribution_hash(summary)
    sc = None
    if active_sidecar and Path(active_sidecar).exists():
        try:
            sc = json.loads(Path(active_sidecar).read_text(encoding="utf-8"))
        except Exception:
            sc = None
    report: dict = {
        "created_utc": datetime.datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source_csv": csv,
        "distribution_hash": dist_hash,
        "summary": summary,
        "active_model_id": sc.get("model_id") if sc else None,
        "active_feature_schema_hash": sc.get("feature_schema_hash") if sc else None,
    }
    baseline = None
    if baseline_report:
        try:
            baseline = json.loads(Path(baseline_report).read_text(encoding="utf-8"))
        except Exception:
            baseline = None
    elif compare_latest:
        baseline = _load_latest_report(Path(out_dir))
    if baseline:
        alerts = _compare(baseline, report, mean_th, miss_th)
        if alerts:
            report["alerts"] = alerts
            report["baseline_report_hash"] = baseline.get("distribution_hash")
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    name = f"drift_{datetime.datetime.utcnow().strftime('%Y%m%d_%H%M%S')}.json"
    full_path = out_path / name
    full_path.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    alerts_count = len(report.get("alerts", []))
    print(json.dumps({"status": "ok", "report": str(full_path), "distribution_hash": dist_hash, "alerts": alerts_count}))
    if fail_on_alert and alerts_count > 0:
        raise SystemExit(5)


def main():
    ap = argparse.ArgumentParser(description="Run drift monitor (comparison & alerts)")
    ap.add_argument("--csv", required=True, help="Dataset sample CSV")
    ap.add_argument("--active-sidecar", default=None, help="Active model sidecar (optional)")
    ap.add_argument("--out-dir", default="reports/drift", help="Output directory for drift reports")
    ap.add_argument("--mean-shift-threshold", type=float, default=0.1, help="Absolute mean shift alert threshold (numeric)")
    ap.add_argument("--missing-shift-threshold", type=float, default=0.1, help="Absolute missing fraction shift alert threshold")
    ap.add_argument("--compare-latest", action="store_true", help="Compare against most recent prior report in out-dir")
    ap.add_argument("--baseline-report", default=None, help="Explicit baseline drift report JSON to compare against")
    ap.add_argument("--fail-on-alert", action="store_true", help="Return exit code 5 if any alerts fired")
    args = ap.parse_args()
    monitor(
        args.csv,
        args.active_sidecar,
        args.out_dir,
        args.mean_shift_threshold,
        args.missing_shift_threshold,
        args.compare_latest,
        args.baseline_report,
        args.fail_on_alert,
    )


if __name__ == "__main__":  # pragma: no cover
    main()
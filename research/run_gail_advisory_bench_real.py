from __future__ import annotations

import json
from pathlib import Path
from typing import Dict
import sys as _sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in _sys.path:
    _sys.path.insert(0, str(ROOT))

from research.evaluate_gail_advisory import evaluate_gail_advisory  # type: ignore

REAL_DATA = ROOT / "stress_data" / "real"
REAL_TRUTH = ROOT / "ground_truth_templates" / "real"

NAME_MAP: Dict[str, str] = {
    "creditcard": "creditcardfraud",
    "house_Prices": "house_prices",
    "household_power_consumption": "electric_power_consumption",
}


def main(gail_dir: str, out_dir: str = "reports", threshold: float | None = None) -> None:
    outp = ROOT / out_dir
    outp.mkdir(parents=True, exist_ok=True)
    results: Dict[str, dict] = {}
    for csv in sorted(REAL_DATA.glob("*.csv")):
        stem = csv.stem
        truth_stem = NAME_MAP.get(stem, stem)
        yaml_path = REAL_TRUTH / f"{truth_stem}.yaml"
        key = stem
        if not yaml_path.exists():
            results[key] = {"error": f"Missing truth template: {yaml_path.name}"}
            continue
        try:
            m = evaluate_gail_advisory(str(csv), str(yaml_path), gail_dir, threshold=threshold)
        except Exception as e:
            m = {"error": str(e)}
        results[key] = m  # type: ignore[assignment]
        (outp / f"gail_advisory_real_{key}.json").write_text(json.dumps(m, indent=2), encoding="utf-8")

    # Aggregate simple macro metrics
    precisions = []
    override_rates = []
    for v in results.values():
        if not isinstance(v, dict):
            continue
        pr = v.get("override_precision")
        rr = v.get("override_rate")
        if isinstance(pr, (int, float)):
            precisions.append(float(pr))
        if isinstance(rr, (int, float)):
            override_rates.append(float(rr))
    summary = {
        "gail_dir": gail_dir,
        "macro_avg_override_precision": (sum(precisions) / len(precisions)) if precisions else None,
        "macro_avg_override_rate": (sum(override_rates) / len(override_rates)) if override_rates else None,
        "threshold": threshold,
    }
    (outp / "gail_advisory_real_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({"status": "ok", **summary}))


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--gail-dir", required=True)
    ap.add_argument("--threshold", type=float, default=None)
    ap.add_argument("--out", default="reports")
    args = ap.parse_args()
    main(args.gail_dir, out_dir=args.out, threshold=args.threshold)

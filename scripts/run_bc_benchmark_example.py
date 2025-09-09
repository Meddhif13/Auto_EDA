"""Generate baseline and with-corpus logs then run BC corpus benchmark.

This is a convenience script for Milestone 4.5 closure. It:
1. Runs the rule engine on Titanic & Telco creating baseline logs.
2. (Placeholder) Re-uses the same logs as a stand-in for with-corpus (since BC model training not yet integrated here).
3. Computes metrics against each dataset's ground truth separately.
4. Writes combined report JSON under reports/ with sections per dataset.

Replace step 2 later with actual BC-driven log generation.
"""
from __future__ import annotations

from pathlib import Path
import json
import subprocess
import sys
import datetime as _dt

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _run_pipeline(csv: Path) -> Path:
    proc = subprocess.run([sys.executable, str(ROOT / "research/run_pipeline.py"), str(csv)], capture_output=True, text=True, check=True)
    # Last line contains path
    lines = proc.stdout.strip().splitlines()
    return Path(lines[-1])


def main():  # pragma: no cover
    datasets = {
        "titanic": (ROOT / "stress_data/real/titanic.csv", ROOT / "ground_truth_templates/real/titanic.yaml"),
        "telco": (ROOT / "stress_data/real/telco.csv", ROOT / "ground_truth_templates/real/telco.yaml"),
    }
    report = {"generated": _dt.datetime.utcnow().isoformat() + "Z", "datasets": {}}
    for name, (csv, yaml_path) in datasets.items():
        base_log = _run_pipeline(csv)
        # Placeholder: using same log for with-corpus; in future replace with BC-guided variant
        from learning.eval.bc_corpus_benchmark import run_benchmark
        out_path = ROOT / f"reports/bc_eval_{name}.json"
        payload = run_benchmark([str(base_log)], [str(base_log)], str(yaml_path), str(out_path))
        report["datasets"][name] = payload
    agg_path = ROOT / "reports/bc_corpus_eval_summary.json"
    agg_path.parent.mkdir(parents=True, exist_ok=True)
    agg_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Wrote summary to {agg_path}")


if __name__ == "__main__":
    main()

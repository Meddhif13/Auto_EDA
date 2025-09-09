"""Smoke tests for bulk corpus generation pipeline.

Covers:
- Recipe -> dataset CSV generated.
- Ground truth YAML derived.
- Corpus session built and manifest updated.

This keeps assertions light to avoid brittleness; focuses on existence & basic fields.
"""
from __future__ import annotations
import json
from pathlib import Path
import subprocess, sys

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable


def run(cmd: list[str]) -> None:
    r = subprocess.run([PY] + cmd, cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, f"Cmd failed {cmd}\nSTDOUT:\n{r.stdout}\nSTDERR:\n{r.stderr}"


def test_bulk_pipeline_smoke():
    # 1. Generate datasets
    run(["scripts/generate_bulk_synthetic.py"])  # uses default recipes dir
    gen_csv = ROOT / "stress_data" / "generated" / "syn_missing_skew_v1.csv"
    assert gen_csv.exists()

    # 2. Derive ground truth
    run(["scripts/derive_ground_truth.py"])
    gt_yaml = ROOT / "ground_truth_templates" / "generated" / "syn_missing_skew_v1.yaml"
    assert gt_yaml.exists()
    yaml_text = gt_yaml.read_text(encoding="utf-8")
    assert "expected_actions" in yaml_text

    # 3. Build corpus sessions
    run(["scripts/build_corpus_from_logs.py"])
    sess_file = ROOT / "corpora" / "expert" / "sessions" / "syn_missing_skew_v1_auto_v1.actions.json"
    assert sess_file.exists()
    data = json.loads(sess_file.read_text(encoding="utf-8"))
    assert data["session_id"] == "syn_missing_skew_v1_auto_v1"
    assert isinstance(data["actions"], list) and data["actions"]
    manifest = json.loads((ROOT / "corpora" / "expert" / "manifest.json").read_text(encoding="utf-8"))
    # Ensure manifest contains new session
    assert any(s["session_id"] == "syn_missing_skew_v1_auto_v1" for s in manifest.get("sessions", []))

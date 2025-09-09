import json, subprocess, sys, os, hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"


def run(cmd):
    result = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    return result.stdout.strip()


def test_generate_synthetic_and_manifest(tmp_path, monkeypatch):
    # generate synthetic datasets
    gen_script = SCRIPTS / "generate_synthetic_datasets.py"
    run([sys.executable, str(gen_script), "--outdir", str(tmp_path / "synth")])
    # manifest script over those files
    man_script = SCRIPTS / "generate_dataset_manifest.py"
    pattern = str(tmp_path / "synth" / "*.csv")
    out_manifest = tmp_path / "manifest.json"
    run([sys.executable, str(man_script), pattern, "--out", str(out_manifest)])
    data = json.loads(out_manifest.read_text())
    assert data["version"] == 1
    ds_ids = [d["dataset_id"] for d in data["datasets"]]
    # expect three dataset ids
    assert {"high_missing", "correlated_wide", "skew_heavy_tail"}.issubset(set(ds_ids))
    # determinism check: re-run and hash matches
    h1 = hashlib.sha256(out_manifest.read_bytes()).hexdigest()
    run([sys.executable, str(man_script), pattern, "--out", str(out_manifest)])
    h2 = hashlib.sha256(out_manifest.read_bytes()).hexdigest()
    assert h1 == h2


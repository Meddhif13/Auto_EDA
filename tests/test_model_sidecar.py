import json, tempfile, os, subprocess, sys
from pathlib import Path


def _write_csv(path: Path):
    path.write_text("f1,f2,label\n1,2,a\n3,4,b\n5,6,a\n", encoding="utf-8")


def test_training_emits_sidecar(tmp_path):
    train_csv = tmp_path / "train.csv"
    val_csv = tmp_path / "val.csv"
    _write_csv(train_csv)
    _write_csv(val_csv)
    model_out = tmp_path / "model.pkl"
    metrics_out = tmp_path / "metrics.json"
    # Minimal config yaml with version
    cfg_path = tmp_path / "eda_rules.yaml"
    cfg_path.write_text("version: '1.6.0'\n", encoding="utf-8")
    cmd = [sys.executable, "learning/model.py", "--train", str(train_csv), "--val", str(val_csv),
           "--model-out", str(model_out), "--metrics-out", str(metrics_out), "--config", str(cfg_path), "--git-sha", "deadbeef"]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    assert proc.returncode == 0
    sidecar_path = model_out.with_suffix('.sidecar.json')
    assert sidecar_path.exists()
    sidecar = json.loads(sidecar_path.read_text(encoding='utf-8'))
    # Required fields
    for field in ["schema_version", "created_utc", "model_path", "metrics_path", "feature_schema_hash", "metrics", "model_hash", "metrics_hash", "sidecar_hash"]:
        assert field in sidecar
    assert sidecar["git_sha"] == "deadbeef"
    # determinism: recompute hashes
    import hashlib
    canonical_metrics = json.dumps(sidecar["metrics"], sort_keys=True, separators=(",", ":")).encode("utf-8")
    assert hashlib.sha256(canonical_metrics).hexdigest() == sidecar["metrics_hash"]
    tmp = dict(sidecar)
    recorded = tmp.pop("sidecar_hash")
    # Sidecar hash excludes the signature field (validator mirrors this)
    tmp.pop("signature", None)
    canon_sidecar = json.dumps(tmp, sort_keys=True, separators=(",", ":")).encode("utf-8")
    assert hashlib.sha256(canon_sidecar).hexdigest() == recorded


def test_sidecar_validator_and_tamper(tmp_path):
    train_csv = tmp_path / "train.csv"
    val_csv = tmp_path / "val.csv"
    _write_csv(train_csv)
    _write_csv(val_csv)
    model_out = tmp_path / "model.pkl"
    metrics_out = tmp_path / "metrics.json"
    cfg_path = tmp_path / "eda_rules.yaml"
    cfg_path.write_text("version: '1.6.0'\n", encoding="utf-8")
    subprocess.run([sys.executable, "learning/model.py", "--train", str(train_csv), "--val", str(val_csv), "--model-out", str(model_out), "--metrics-out", str(metrics_out), "--config", str(cfg_path)], check=True)
    sidecar_path = model_out.with_suffix('.sidecar.json')
    # Validate OK
    r_good = subprocess.run([sys.executable, "scripts/validate_sidecar.py", "--sidecar", str(sidecar_path)], capture_output=True, text=True)
    assert r_good.returncode == 0
    # Tamper model file
    model_out.write_bytes(model_out.read_bytes() + b"tamper")
    r_bad = subprocess.run([sys.executable, "scripts/validate_sidecar.py", "--sidecar", str(sidecar_path)], capture_output=True, text=True)
    assert r_bad.returncode != 0
    # Deterministic ordering check: re-serialize and hash stable
    # canonical serialization idempotence (already implicit in hash checks)
"""Model Registry Appender (Milestone 5 - Commit 1)

Registers a trained behaviour cloning (or future RL) model into an append-only
JSON registry for governance.

Usage (example):
  python scripts/register_model.py \
      --model-path learning/models/bc_v0.pkl \
      --metrics-path learning/models/metrics.json \
      --config config/eda_rules.yaml \
      --notes "Baseline BC model" \
      --threshold-snapshot threshold_snapshots/eda_v_0_20250825_105511.thresholds.json

The script:
 1. Loads metrics JSON (must include val_accuracy & feature_schema_hash; corpus_hash optional).
 2. Normalizes & hashes the config (same normalization as report generator) to embed config_hash.
 3. Optionally loads a threshold snapshot file to capture threshold_map_hash.
 4. Parses rule_version from the config YAML (field: version or rule_version if present).
 5. Builds an entry, computes entry_hash (sha256 over canonical JSON without the entry_hash field), then injects entry_hash.
 6. Derives model_id = "mdl_<UTCYYYYMMDD_HHMMSS>_<entry_hash_prefix8>".
 7. Links to previous entry via prev_entry_hash (None if first).
 8. Appends to metadata/model_registry.json atomically (write temp then replace) to reduce corruption risk.
 9. Performs chain integrity check (every entry's prev_entry_hash must equal the prior entry_hash) before final write.

Exit codes:
  0 success
  1 validation / IO errors (message printed)

This script is intentionally lightweight and has no external dependencies beyond PyYAML.
"""
from __future__ import annotations

import argparse, json, hashlib, datetime, sys, tempfile, os
from pathlib import Path
from typing import Any, Dict, List, Optional
import yaml
from metadata.hash_utils import hash_normalized_config_bytes, normalize_config_bytes

REGISTRY_PATH = Path("metadata/model_registry.json")
ACTIVE_POINTER_PATH = Path("metadata/active_model.json")


def _hash_config_bytes(raw: bytes) -> str:
    # Temporary shim to keep function name stable during transition
    norm = normalize_config_bytes(raw)
    return hash_normalized_config_bytes(norm)


def _load_registry() -> List[Dict[str, Any]]:
    if not REGISTRY_PATH.exists():
        return []
    try:
        data = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
        if isinstance(data, list):
            return data
    except Exception:
        pass
    raise SystemExit("Registry file is not a valid JSON list")


def _validate_chain(entries: List[Dict[str, Any]]) -> None:
    prev = None
    for i, e in enumerate(entries):
        if i == 0:
            if e.get("prev_entry_hash") not in (None, ""):
                raise SystemExit("First registry entry must have null prev_entry_hash")
        else:
            if e.get("prev_entry_hash") != prev:
                raise SystemExit(f"Broken chain at index {i}: prev_entry_hash mismatch")
        prev = e.get("entry_hash")


def _canonical_json(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _compute_entry_hash(entry: Dict[str, Any]) -> str:
    tmp = dict(entry)
    tmp.pop("entry_hash", None)
    return hashlib.sha256(_canonical_json(tmp)).hexdigest()


def register(model_path: str, metrics_path: str, config_path: str, threshold_snapshot: Optional[str] = None, notes: Optional[str] = None, git_sha: Optional[str] = None, sidecar_path: Optional[str] = None, activate: bool = False) -> Dict[str, Any]:
    mp = Path(model_path)
    if not mp.exists():
        raise SystemExit(f"Model path not found: {model_path}")
    mt = Path(metrics_path)
    if not mt.exists():
        raise SystemExit(f"Metrics path not found: {metrics_path}")
    cfg = Path(config_path)
    if not cfg.exists():
        raise SystemExit(f"Config path not found: {config_path}")

    try:
        metrics = json.loads(mt.read_text(encoding="utf-8"))
    except Exception as e:
        raise SystemExit(f"Failed to read metrics JSON: {e}")

    required_metrics = ["val_accuracy", "feature_schema_hash"]
    for k in required_metrics:
        if k not in metrics:
            raise SystemExit(f"Missing required metric field: {k}")

    corpus_hash = metrics.get("corpus_hash")

    raw_cfg = cfg.read_bytes()
    config_hash = _hash_config_bytes(raw_cfg)
    try:
        config_obj = yaml.safe_load(raw_cfg.decode("utf-8")) or {}
    except Exception as e:
        raise SystemExit(f"Failed to parse config YAML: {e}")
    rule_version = config_obj.get("version") or config_obj.get("rule_version")

    threshold_map_hash = None
    if threshold_snapshot:
        ts = Path(threshold_snapshot)
        if not ts.exists():
            raise SystemExit(f"Threshold snapshot not found: {threshold_snapshot}")
        try:
            ts_obj = json.loads(ts.read_text(encoding="utf-8"))
            threshold_map_hash = ts_obj.get("hash")
        except Exception as e:
            raise SystemExit(f"Failed reading threshold snapshot: {e}")

    sidecar_hash = None
    sidecar_abs_path = None
    if sidecar_path:
        sp = Path(sidecar_path)
        if not sp.exists():
            raise SystemExit(f"Sidecar path not found: {sidecar_path}")
        try:
            sc_obj = json.loads(sp.read_text(encoding="utf-8"))
            # Basic consistency checks
            if sc_obj.get("model_path") != str(mp):
                raise SystemExit("Sidecar mismatch: model_path differs")
            if sc_obj.get("metrics_path") != str(mt):
                raise SystemExit("Sidecar mismatch: metrics_path differs")
            sidecar_hash = sc_obj.get("sidecar_hash")
            sidecar_abs_path = str(sp)
        except Exception as e:
            raise SystemExit(f"Failed to read sidecar: {e}")

    registry = _load_registry()
    prev_entry_hash = registry[-1]["entry_hash"] if registry else None

    created = datetime.datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ")
    base_entry = {
        "model_path": str(mp),
        "metrics_path": str(mt),
        "val_accuracy": metrics["val_accuracy"],
        "feature_schema_hash": metrics["feature_schema_hash"],
        "corpus_hash": corpus_hash,
        "config_hash": config_hash,
        "threshold_map_hash": threshold_map_hash,
        "rule_version": rule_version,
        "created_utc": created,
        "prev_entry_hash": prev_entry_hash,
        "notes": notes,
        "git_sha": git_sha,
    "sidecar_hash": sidecar_hash,
    "sidecar_path": sidecar_abs_path,
    }
    entry_hash = _compute_entry_hash(base_entry)
    model_id = f"mdl_{created.replace('-', '').replace(':', '')[:-1]}_{entry_hash[:8]}"
    base_entry["entry_hash"] = entry_hash
    base_entry["model_id"] = model_id

    # Re-hash including model_id + entry_hash for stable final signature of content excluding entry_hash itself
    entry_hash_final = _compute_entry_hash(base_entry)
    if entry_hash_final != entry_hash:  # this should not happen
        entry_hash = entry_hash_final
        base_entry["entry_hash"] = entry_hash_final

    registry.append(base_entry)
    _validate_chain(registry)

    # Atomic write
    REGISTRY_PATH.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", delete=False, encoding="utf-8", dir=str(REGISTRY_PATH.parent)) as tf:
        json.dump(registry, tf, indent=2, sort_keys=True)
        temp_name = tf.name
    os.replace(temp_name, REGISTRY_PATH)

    # Write updated registry
    print(json.dumps({"model_id": model_id, "entry_hash": entry_hash}))
    # Optionally set active pointer (or if no active model exists yet)
    if activate or not ACTIVE_POINTER_PATH.exists():
        ACTIVE_POINTER_PATH.parent.mkdir(parents=True, exist_ok=True)
        pointer = {
            "active_model_id": model_id,
            "entry_hash": entry_hash,
            "model_path": str(mp),
            "metrics_path": str(mt),
            "sidecar_path": sidecar_abs_path,
            "sidecar_hash": sidecar_hash,
            "updated_utc": datetime.datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ"),
        }
        ACTIVE_POINTER_PATH.write_text(json.dumps(pointer, indent=2, sort_keys=True), encoding="utf-8")
    return base_entry


def main():
    ap = argparse.ArgumentParser(description="Register a trained model in the governance registry")
    ap.add_argument("--model-path", required=True, help="Path to trained model artifact (e.g. joblib file)")
    ap.add_argument("--metrics-path", required=True, help="Path to metrics JSON produced during training")
    ap.add_argument("--config", required=True, help="Config YAML used during training (hash will be embedded)")
    ap.add_argument("--threshold-snapshot", default=None, help="Optional threshold snapshot JSON to link")
    ap.add_argument("--notes", default=None, help="Optional free-form notes")
    ap.add_argument("--git-sha", default=None, help="Optional git commit SHA associated with the model")
    ap.add_argument("--sidecar", default=None, help="Optional path to sidecar JSON to embed hash")
    ap.add_argument("--activate", action="store_true", help="Mark this model as active after registration (or if first it becomes active by default)")
    args = ap.parse_args()

    try:
        register(
            args.model_path,
            args.metrics_path,
            args.config,
            threshold_snapshot=args.threshold_snapshot,
            notes=args.notes,
            git_sha=args.git_sha,
            sidecar_path=args.sidecar,
            activate=args.activate,
        )
    except SystemExit as e:
        # Propagate exit after printing message
        if e.code not in (0, None):
            print(str(e), file=sys.stderr)
        raise


if __name__ == "__main__":
    main()

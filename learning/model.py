"""Baseline behaviour cloning model for AutoEDA.

Milestone 5 addition (Commit 3): optional in-process model registry integration.
Pass --register along with --config (and optionally --threshold-snapshot / --notes)
to automatically append the trained model to the governance registry after
successful training & metrics write.
"""

from __future__ import annotations

import argparse
import json
import sys
import platform
import hashlib as _hl
from pathlib import Path
from typing import List

import joblib
import pandas as pd
import hashlib
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# Delayed import of registry logic (only if --register used) to avoid
# introducing a hard dependency path in minimal usage scenarios.
def _maybe_register(model_path: str, metrics_path: str, config_path: str | None, threshold_snapshot: str | None, notes: str | None) -> None:
    if not config_path:
        raise SystemExit("--register specified but --config is missing")
    try:
        from scripts import register_model  # type: ignore
    except Exception as e:  # pragma: no cover - import failure surface
        raise SystemExit(f"Failed importing registry module: {e}")
    register_model.register(
        model_path,
        metrics_path,
        config_path,
        threshold_snapshot=threshold_snapshot,
        notes=notes,
    )


def train(
    train_csv: str,
    val_csv: str,
    model_out: str,
    metrics_out: str,
    n_estimators: int = 100,
    max_depth: int | None = None,
) -> float:
    """Train a classifier on the processed dataset and save the model.

    Parameters
    ----------
    train_csv:
        Path to the training split produced by :mod:`learning.dataset`.
    val_csv:
        Path to the validation split.
    model_out:
        Where to persist the trained model (``joblib`` format).
    metrics_out:
        Destination path for a JSON file containing validation accuracy.
    n_estimators, max_depth:
        Hyperparameters forwarded to :class:`RandomForestClassifier`.
    """

    train_df = pd.read_csv(train_csv)
    val_df = pd.read_csv(val_csv)

    X_train, y_train = train_df.drop(columns=["label"]), train_df["label"]
    X_val, y_val = val_df.drop(columns=["label"]), val_df["label"]

    clf = RandomForestClassifier(
        n_estimators=n_estimators, max_depth=max_depth, random_state=0
    )
    clf.fit(X_train, y_train)

    val_pred = clf.predict(X_val)
    acc = accuracy_score(y_val, val_pred)

    Path(model_out).parent.mkdir(parents=True, exist_ok=True)
    # Derive feature schema hash (sorted column list) for governance compatibility
    cols_sorted = sorted(X_train.columns)
    feature_schema_hash = hashlib.sha256(
        ("|".join(cols_sorted)).encode("utf-8")
    ).hexdigest()
    joblib.dump({"model": clf, "columns": list(X_train.columns), "feature_schema_hash": feature_schema_hash}, model_out)

    Path(metrics_out).parent.mkdir(parents=True, exist_ok=True)
    # Attempt to discover corpus hash (Milestone 4.5) if previously computed
    corpus_hash_path = Path("corpora/expert/corpus_hash.json")
    corpus_hash = None
    if corpus_hash_path.exists():  # pragma: no cover (depends on external script invocation)
        try:
            with open(corpus_hash_path, "r", encoding="utf-8") as cf:
                cj = json.load(cf)
                corpus_hash = cj.get("aggregate")
        except Exception:
            corpus_hash = None

    metrics_payload = {"val_accuracy": acc, "feature_schema_hash": feature_schema_hash}
    if corpus_hash:
        metrics_payload["corpus_hash"] = corpus_hash
    with open(metrics_out, "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, sort_keys=True)

    return float(acc)


def predict(model_path: str, features: pd.DataFrame) -> List[str]:
    """Load a saved model and return predictions for ``features``."""

    payload = joblib.load(model_path)
    clf: RandomForestClassifier = payload["model"]
    cols: List[str] = payload["columns"]
    X = features.reindex(columns=cols, fill_value=0)
    preds = clf.predict(X)
    return [str(p) for p in preds]


def main() -> None:
    parser = argparse.ArgumentParser(description="Train behaviour cloning model")
    parser.add_argument("--train", required=True, help="Path to training CSV")
    parser.add_argument("--val", required=True, help="Path to validation CSV")
    parser.add_argument("--model-out", required=True, help="Where to store the model")
    parser.add_argument("--metrics-out", required=True, help="Where to write metrics JSON")
    parser.add_argument("--config", default=None, help="Config YAML path (required if --register)")
    parser.add_argument("--register", action="store_true", help="Register the trained model in governance registry")
    parser.add_argument("--threshold-snapshot", default=None, help="Optional threshold snapshot JSON to link during registration")
    parser.add_argument("--notes", default=None, help="Optional notes for registry entry")
    parser.add_argument("--git-sha", default=None, help="Optional git commit SHA to attach during registration")
    parser.add_argument("--sidecar-out", default=None, help="Optional path for sidecar JSON (default: model-out with .sidecar.json suffix)")
    parser.add_argument("--n-estimators", type=int, default=100, help="RandomForest n_estimators")
    parser.add_argument("--max-depth", type=int, default=None, help="RandomForest max_depth")
    args = parser.parse_args()

    acc = train(
        args.train,
        args.val,
        args.model_out,
        args.metrics_out,
        n_estimators=args.n_estimators,
        max_depth=args.max_depth,
    )
    print(json.dumps({"val_accuracy": acc}))
    # Sidecar emission (Milestone 5 - enhanced schema)
    try:
        # Load metrics JSON just written
        with open(args.metrics_out, "r", encoding="utf-8") as mf:
            metrics_json = json.load(mf)
        feature_schema_hash = metrics_json.get("feature_schema_hash")
        corpus_hash = metrics_json.get("corpus_hash")
    except Exception:
        feature_schema_hash = None
        corpus_hash = None
        metrics_json = {}
    # Parse optional config for rule_version
    rule_version = None
    config_hash = None
    if args.config:
        try:
            import yaml, hashlib
            from metadata.hash_utils import normalize_config_bytes, hash_normalized_config_bytes
            raw_cfg = Path(args.config).read_bytes()
            norm = normalize_config_bytes(raw_cfg)
            config_hash = hash_normalized_config_bytes(norm)
            cfg_obj = yaml.safe_load(norm.decode("utf-8")) or {}
            rule_version = cfg_obj.get("version") or cfg_obj.get("rule_version")
        except Exception:
            try:  # fallback direct parse
                import yaml as _y
                cfg_obj = _y.safe_load(Path(args.config).read_text(encoding="utf-8")) or {}
                rule_version = cfg_obj.get("version") or cfg_obj.get("rule_version")
            except Exception:
                pass
    threshold_map_hash = None
    if args.threshold_snapshot and Path(args.threshold_snapshot).exists():
        try:
            ts_obj = json.loads(Path(args.threshold_snapshot).read_text(encoding="utf-8"))
            threshold_map_hash = ts_obj.get("hash")
        except Exception:
            pass
    # Hashes & provenance
    model_hash = None
    try:
        model_bytes = Path(args.model_out).read_bytes()
        model_hash = _hl.sha256(model_bytes).hexdigest()
    except Exception:
        pass
    metrics_hash = None
    try:
        metrics_hash = _hl.sha256(json.dumps(metrics_json, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
    except Exception:
        pass
    dataset_manifest_hash = None
    for cand in [Path("datasets/manifest.json"), Path("data/manifest.json")]:
        if cand.exists():
            try:
                dataset_manifest_hash = _hl.sha256(cand.read_bytes()).hexdigest()
                break
            except Exception:
                pass
    # composite provenance hash (order deterministic list of components actually present)
    prov_components = [c for c in [feature_schema_hash, config_hash, corpus_hash, dataset_manifest_hash] if c]
    composite_provenance_hash = _hl.sha256("|".join(prov_components).encode("utf-8")).hexdigest() if prov_components else None
    environment_fingerprint = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": {
            "pandas": getattr(__import__("pandas"), "__version__", None),
            "scikit_learn": getattr(__import__("sklearn"), "__version__", None),
            "joblib": getattr(__import__("joblib"), "__version__", None),
        },
    }
    training_command = "python " + " ".join([sys.argv[0]] + [arg for arg in sys.argv[1:]])
    sidecar = {
        "schema_version": "1",
        "created_utc": __import__("datetime").datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ"),
        "model_path": str(Path(args.model_out)),
        "metrics_path": str(Path(args.metrics_out)),
        "model_hash": model_hash,
        "metrics_hash": metrics_hash,
        "rule_version": rule_version,
        "feature_schema_hash": feature_schema_hash,
        "corpus_hash": corpus_hash,
        "git_sha": args.git_sha,
        "threshold_map_hash": threshold_map_hash,
        "config_hash": config_hash,
        "dataset_manifest_hash": dataset_manifest_hash,
        "composite_provenance_hash": composite_provenance_hash,
        "metrics": metrics_json,
        "environment_fingerprint": environment_fingerprint,
        "training_command": training_command,
    }
    sidecar_out = args.sidecar_out
    if not sidecar_out:
        base = Path(args.model_out)
        sidecar_out = str(base.with_suffix(".sidecar.json"))
    try:
        Path(sidecar_out).parent.mkdir(parents=True, exist_ok=True)
        def _canonical(obj):
            return json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
        import hashlib as _h2
        sidecar_tmp = dict(sidecar)
        sidecar_tmp.pop("sidecar_hash", None)
        sidecar_tmp.pop("signature", None)
        sidecar_hash = _h2.sha256(_canonical(sidecar_tmp)).hexdigest()
        sidecar["sidecar_hash"] = sidecar_hash
        # Optional signature (Ed25519)
        try:
            from cryptography.hazmat.primitives.asymmetric import ed25519  # type: ignore
            from cryptography.hazmat.primitives import serialization  # type: ignore
            priv_path = Path("metadata/sidecar_signing_private_key.pem")
            if priv_path.exists():
                priv = serialization.load_pem_private_key(priv_path.read_bytes(), password=None)
                sig_target = dict(sidecar)
                sig_target.pop("signature", None)
                sig_bytes = _canonical(sig_target)
                # Only Ed25519PrivateKey has sign without extra params; guard type
                try:
                    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey  # type: ignore
                    if isinstance(priv, Ed25519PrivateKey):
                        signature = priv.sign(sig_bytes)
                        import base64
                        sidecar["signature"] = base64.b64encode(signature).decode("utf-8")
                except Exception:
                    pass
        except Exception:
            pass
        with open(sidecar_out, "w", encoding="utf-8") as sf:
            json.dump(sidecar, sf, sort_keys=True, indent=2)
    except Exception:
        pass
    if args.register:
        _maybe_register(
            args.model_out,
            args.metrics_out,
            args.config,
            args.threshold_snapshot,
            args.notes,
        )
        # If git SHA passed, re-open registry module to patch entry with git sha (simpler to just pass via env in future)
        if args.git_sha:
            try:
                from scripts import register_model as _reg
                # naive update: load registry, patch last entry git_sha if missing (reuse top-level json import)
                if _reg.REGISTRY_PATH.exists():
                    data = json.loads(_reg.REGISTRY_PATH.read_text(encoding="utf-8"))
                    if data and data[-1].get("git_sha") is None:
                        data[-1]["git_sha"] = args.git_sha
                        _reg.REGISTRY_PATH.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")
            except Exception:
                pass


if __name__ == "__main__":
    main()

"""Behavior Cloning Training

Creates an initial supervised model mapping per-column features to decisive action labels.

Inputs:
  - Parquet dataset from `learning/dataset_builder.py` (default: learning/data/columns.parquet)

Outputs (under learning/models/<model_name>/):
  - model.joblib  (RandomForest + feature column order)
  - metrics.json  (accuracy / macro F1 / class distribution)
  - train_eval_split.json (row counts + split metadata)

Design:
  - Minimal preprocessing: one-hot encode categorical features; numeric features pass through.
  - Stratified train/validation split (80/20) on label.
  - Deterministic random_state for reproducibility.
  - No class weighting yet (will revisit if imbalance requires it).

Usage:
    python learning/train_bc.py --dataset learning/data/columns.parquet --out-dir learning/models --model-name bc_rf_v1 \
        [--config config/eda_rules.yaml] [--register] [--threshold-snapshot threshold_snapshots/<id>.json] [--git-sha <sha>]
"""
from __future__ import annotations

import argparse, json
from pathlib import Path
from typing import List
import sys, platform, hashlib as _hl

import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score

NUMERIC_FEATURES = [
    "missing_frac",
    "n_unique",
    "is_constant",
    "skew",
    "kurtosis",
    "max_corr",
    "mean",
    "median",
    "std",
    "iqr",
    "min",
    "max",
    "pct_zeros",
    "entropy",
    "pct_numeric_values",
    "length_mean",
    "global_n_rows",
    "global_n_cols",
    "missing_rank",
    "uniqueness_ratio",
    "log_n_unique",
]
CAT_FEATURES = [
    "semantic_type", "dtype", "source",
    # name heuristics as categorical/binary flags
    "is_id", "is_date", "is_timestamp", "is_code", "is_flag", "is_age", "is_numeric_string", "is_boolean_flag",
]


def load_dataset(path: Path) -> pd.DataFrame:
    return pd.read_parquet(path)


def build_feature_frame(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, List[str]]:
    for col in NUMERIC_FEATURES:
        if col not in df.columns:
            df[col] = 0
    for col in CAT_FEATURES:
        if col not in df.columns:
            df[col] = "unknown"
    X_num = df[NUMERIC_FEATURES].astype(float)
    X_cat = pd.get_dummies(df[CAT_FEATURES].astype(str), prefix=CAT_FEATURES, dummy_na=False)
    X = pd.concat([X_num, X_cat], axis=1)
    y = df["action_label"].astype(str)
    feature_columns = list(X.columns)
    return X, y, feature_columns


def train_model(X_train, y_train) -> RandomForestClassifier:
    clf = RandomForestClassifier(n_estimators=200, random_state=0, n_jobs=-1)
    clf.fit(X_train, y_train)
    return clf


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


def main():  # pragma: no cover
    ap = argparse.ArgumentParser(description="Train BC baseline model (stub)")
    ap.add_argument("--dataset", default="learning/data/columns.parquet")
    ap.add_argument("--out-dir", default="learning/models")
    ap.add_argument("--model-name", default="bc_rf_v1")
    ap.add_argument("--val-size", type=float, default=0.2)
    ap.add_argument("--random-state", type=int, default=0)
    # Governance / provenance
    ap.add_argument("--config", default=None, help="Config YAML path (required if --register)")
    ap.add_argument("--register", action="store_true", help="Register the trained model in governance registry")
    ap.add_argument("--threshold-snapshot", default=None, help="Optional threshold snapshot JSON to link during registration")
    ap.add_argument("--notes", default=None, help="Optional notes for registry entry")
    ap.add_argument("--git-sha", default=None, help="Optional git commit SHA to attach during registration")
    ap.add_argument("--sidecar-out", default=None, help="Optional explicit path for sidecar JSON")
    args = ap.parse_args()

    dataset_path = Path(args.dataset)
    if not dataset_path.exists():
        raise SystemExit(f"Dataset not found: {dataset_path} (run dataset_builder first)")
    df = load_dataset(dataset_path)
    X, y, feature_columns = build_feature_frame(df)
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=args.val_size, random_state=args.random_state, stratify=y
    )
    clf = train_model(X_train, y_train)
    pred_val = clf.predict(X_val)
    acc = accuracy_score(y_val, pred_val)
    macro_f1 = f1_score(y_val, pred_val, average="macro")

    model_dir = Path(args.out_dir) / args.model_name
    model_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / "model.joblib"
    # Derive feature schema hash (sorted feature list)
    feature_schema_hash = _hl.sha256("|".join(sorted(feature_columns)).encode("utf-8")).hexdigest()
    joblib.dump({"model": clf, "features": feature_columns, "feature_schema_hash": feature_schema_hash}, model_path)

    metrics = {
        "model_name": args.model_name,
        "train_rows": int(len(X_train)),
        "val_rows": int(len(X_val)),
        "classes": sorted(list(y.unique())),
        "accuracy_val": float(acc),
        "macro_f1_val": float(macro_f1),
        "class_distribution": y.value_counts().to_dict(),
        "feature_count": len(feature_columns),
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CAT_FEATURES,
        "notes": "Stub metrics – no calibration/weighting yet",
    }
    metrics_path = model_dir / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2, sort_keys=True), encoding="utf-8")
    split_meta = {"val_size": args.val_size, "random_state": args.random_state, "stratified": True}
    (model_dir / "train_eval_split.json").write_text(json.dumps(split_meta, indent=2, sort_keys=True), encoding="utf-8")
    # --- Sidecar emission (Milestone 6/5 alignment) ---
    # Optional config parsing to extract rule_version and compute config hash
    rule_version = None
    config_hash = None
    if args.config:
        try:
            import yaml
            from metadata.hash_utils import normalize_config_bytes, hash_normalized_config_bytes  # type: ignore
            raw_cfg = Path(args.config).read_bytes()
            norm = normalize_config_bytes(raw_cfg)
            config_hash = hash_normalized_config_bytes(norm)
            cfg_obj = yaml.safe_load(norm.decode("utf-8")) or {}
            rule_version = cfg_obj.get("version") or cfg_obj.get("rule_version")
        except Exception:
            try:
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
    try:
        model_bytes = model_path.read_bytes()
        model_hash = _hl.sha256(model_bytes).hexdigest()
    except Exception:
        model_hash = None
    try:
        metrics_json = json.loads(metrics_path.read_text(encoding="utf-8"))
        metrics_hash = _hl.sha256(json.dumps(metrics_json, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
    except Exception:
        metrics_json = {}
        metrics_hash = None
    # Dataset manifest hash if present
    dataset_manifest_hash = None
    for cand in [Path("datasets/manifest.json"), Path("data/manifest.json")]:
        if cand.exists():
            try:
                dataset_manifest_hash = _hl.sha256(cand.read_bytes()).hexdigest()
                break
            except Exception:
                pass
    # Attempt corpus hash pickup if present
    corpus_hash = None
    chp = Path("corpora/expert/corpus_hash.json")
    if chp.exists():
        try:
            corpus_hash = json.loads(chp.read_text(encoding="utf-8")).get("aggregate")
        except Exception:
            pass
    # Composite provenance hash
    comps = [c for c in [feature_schema_hash, config_hash, corpus_hash, dataset_manifest_hash] if c]
    composite_provenance_hash = _hl.sha256("|".join(comps).encode("utf-8")).hexdigest() if comps else None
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
        "model_path": str(model_path),
        "metrics_path": str(metrics_path),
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
    sidecar_out = args.sidecar_out or str(model_path.with_suffix(".sidecar.json"))
    try:
        Path(sidecar_out).parent.mkdir(parents=True, exist_ok=True)
        def _canonical(obj):
            return json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
        tmp = dict(sidecar)
        tmp.pop("sidecar_hash", None)
        tmp.pop("signature", None)
        sidecar_hash = _hl.sha256(_canonical(tmp)).hexdigest()
        sidecar["sidecar_hash"] = sidecar_hash
        # Optional signature (if private key present)
        try:
            from cryptography.hazmat.primitives.asymmetric import ed25519  # type: ignore
            from cryptography.hazmat.primitives import serialization  # type: ignore
            priv_path = Path("metadata/sidecar_signing_private_key.pem")
            if priv_path.exists():
                priv = serialization.load_pem_private_key(priv_path.read_bytes(), password=None)
                sig_target = dict(sidecar)
                sig_target.pop("signature", None)
                sig_bytes = _canonical(sig_target)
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
        Path(sidecar_out).write_text(json.dumps(sidecar, sort_keys=True, indent=2), encoding="utf-8")
    except Exception:
        pass
    # Optional registration
    if args.register:
        _maybe_register(str(model_path), str(metrics_path), args.config, args.threshold_snapshot, args.notes)

    print(json.dumps({"status": "ok", "val_accuracy": acc, "macro_f1": macro_f1, "model_path": str(model_path), "sidecar": sidecar_out}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

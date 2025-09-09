"""Behavior Cloning Training (SOTA-oriented)

Trains a stronger supervised model for per-column action prediction with:
- Candidate algorithms: RandomForest, HistGradientBoosting (default auto-select)
- Simple hyperparameter search (randomized) using macro-F1 on a stratified split
- Optional probability calibration (sigmoid or isotonic) for better hybrid thresholds
- Metrics + sidecar emission mirroring train_bc.py

Usage:
  python learning/train_bc_sota.py \
    --dataset learning/data/columns.parquet \
    --out-dir learning/models \
    --model-name bc_hgb_v1 \
    --algo auto \
    --calibrate sigmoid
"""
from __future__ import annotations

import argparse, json, math, platform, sys, hashlib as _hl
from pathlib import Path
from typing import Dict, Any, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import f1_score, accuracy_score, classification_report, confusion_matrix
from sklearn.base import clone as sk_clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.experimental import enable_hist_gradient_boosting  # noqa: F401
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.calibration import CalibratedClassifierCV
from typing import Literal

# Reuse feature builder from baseline trainer for consistency
try:
    from learning.train_bc import build_feature_frame  # type: ignore
except Exception:
    import sys as _sys
    from pathlib import Path as _P
    _ROOT = _P(__file__).resolve().parents[1]
    if str(_ROOT) not in _sys.path:
        _sys.path.insert(0, str(_ROOT))
    try:
        from learning.train_bc import build_feature_frame  # type: ignore
    except Exception:
        # Last resort when invoked from within learning/ as CWD
        from train_bc import build_feature_frame  # type: ignore


def _mk_rf(space: Dict[str, Any]) -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=space.get("n_estimators", 400),
        max_depth=space.get("max_depth", None),
        min_samples_leaf=space.get("min_samples_leaf", 1),
        class_weight=space.get("class_weight", "balanced_subsample"),
        random_state=space.get("random_state", 0),
        n_jobs=-1,
    )


def _mk_hgb(space: Dict[str, Any]) -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        max_depth=space.get("max_depth", None),
        learning_rate=space.get("learning_rate", 0.1),
        max_iter=space.get("max_iter", 400),
        l2_regularization=space.get("l2_regularization", 0.0),
        random_state=space.get("random_state", 0),
    )


def _sample_space(algo: str, rng: np.random.Generator) -> Dict[str, Any]:
    if algo == "rf":
        return {
            "n_estimators": int(rng.integers(200, 600)),
            "max_depth": None if rng.random() < 0.5 else int(rng.integers(8, 24)),
            "min_samples_leaf": int(rng.choice([1, 2, 4])),
            "class_weight": "balanced_subsample",
            "random_state": 0,
        }
    # hgb
    return {
        "max_depth": None if rng.random() < 0.5 else int(rng.integers(3, 16)),
        "learning_rate": float(10 ** rng.uniform(-2.0, -0.3)),  # ~[0.01, 0.5]
        "max_iter": int(rng.integers(200, 800)),
        "l2_regularization": float(10 ** rng.uniform(-5.0, 0.0)),
        "random_state": 0,
    }


def _compute_balanced_sample_weights(y) -> np.ndarray:
    # Inverse frequency weights
    vals, counts = np.unique(y, return_counts=True)
    freq = {v: c for v, c in zip(vals, counts)}
    total = float(len(y))
    weights = np.array([total / (len(vals) * freq[v]) for v in y], dtype=float)
    return weights


def _fit_and_eval(
    clf,
    X_train,
    y_train,
    X_val=None,
    y_val=None,
    *,
    cv_folds: int = 0,
    use_balanced_weights: bool = False,
    random_state: int = 0,
):
    if cv_folds and cv_folds > 1:
        skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
        f1s: list[float] = []
        accs: list[float] = []
        for tr_idx, va_idx in skf.split(X_train, y_train):
            X_tr, X_va = X_train.iloc[tr_idx], X_train.iloc[va_idx]
            y_tr, y_va = y_train.iloc[tr_idx], y_train.iloc[va_idx]
            w = _compute_balanced_sample_weights(y_tr) if use_balanced_weights else None
            try:
                clf_fold = sk_clone(clf)
            except Exception:
                # Fallback to re-instantiating for safety
                clf_fold = clf.__class__(**getattr(clf, 'get_params', lambda: {})())
            clf_fold.fit(X_tr, y_tr, sample_weight=w) if w is not None else clf_fold.fit(X_tr, y_tr)
            pred = clf_fold.predict(X_va)
            accs.append(float(accuracy_score(y_va, pred)))
            f1s.append(float(f1_score(y_va, pred, average="macro")))
        return {
            "acc": float(np.mean(accs)) if accs else None,
            "macro_f1": float(np.mean(f1s)) if f1s else None,
            "model": None,  # trained later on full train split
        }
    else:
        w = _compute_balanced_sample_weights(y_train) if use_balanced_weights else None
        clf.fit(X_train, y_train, sample_weight=w) if w is not None else clf.fit(X_train, y_train)
        if X_val is None or y_val is None:
            return {"acc": None, "macro_f1": None, "model": clf}
        pred = clf.predict(X_val)
        acc = accuracy_score(y_val, pred)
        f1m = f1_score(y_val, pred, average="macro")
        return {"acc": float(acc), "macro_f1": float(f1m), "model": clf}


def _maybe_calibrate(model, X_train, y_train, method: Literal["sigmoid", "isotonic"] | None):
    if not method:
        return model, None
    try:
        calib = CalibratedClassifierCV(model, method=method, cv=3)
        calib.fit(X_train, y_train)
        return calib, {"method": method, "cv": 3}
    except Exception:
        # Fallback silently if calibration unsupported
        return model, None


def main():  # pragma: no cover
    ap = argparse.ArgumentParser(description="Train stronger BC model (auto model selection + calibration)")
    ap.add_argument("--dataset", default="learning/data/columns.parquet")
    ap.add_argument("--out-dir", default="learning/models")
    ap.add_argument("--model-name", default="bc_hgb_v1")
    ap.add_argument("--algo", choices=["auto", "hgb", "rf"], default="auto")
    ap.add_argument("--val-size", type=float, default=0.2)
    ap.add_argument("--random-state", type=int, default=0)
    ap.add_argument("--search-trials", type=int, default=20)
    ap.add_argument("--cv-folds", type=int, default=0, help="Use stratified K-fold CV during search (0 to disable)")
    ap.add_argument("--balanced-weights", action="store_true", help="Use inverse-frequency sample weights during training/eval")
    ap.add_argument("--calibrate", choices=["none", "sigmoid", "isotonic"], default="sigmoid")
    args = ap.parse_args()

    dpath = Path(args.dataset)
    if not dpath.exists():
        raise SystemExit(f"Dataset parquet not found: {dpath}")
    import pandas as pd  # local alias used by build_feature_frame
    df = pd.read_parquet(dpath)
    X, y, feature_columns = build_feature_frame(df)
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=args.val_size, random_state=args.random_state, stratify=y
    )

    rng = np.random.default_rng(args.random_state)
    candidates: List[Tuple[str, Dict[str, Any]]] = []
    algos = ["hgb", "rf"] if args.algo == "auto" else [args.algo]
    for algo in algos:
        for _ in range(args.search_trials):
            space = _sample_space(algo, rng)
            candidates.append((algo, space))

    best: Dict[str, Any] | None = None
    for algo, space in candidates:
        clf = _mk_hgb(space) if algo == "hgb" else _mk_rf(space)
        res = _fit_and_eval(
            clf,
            X_train,
            y_train,
            X_val,
            y_val,
            cv_folds=args.cv_folds,
            use_balanced_weights=args.balanced_weights,
            random_state=args.random_state,
        )
        score = res["macro_f1"]
        if (best is None) or (score > best["macro_f1"]):
            best = {
                "algo": algo,
                "space": space,
                "macro_f1": score,
                "acc": res["acc"],
                "model": res.get("model"),
            }

    assert best is not None
    calib_method = None if args.calibrate == "none" else args.calibrate
    # If we used CV, refit the best model on the full training set
    base_model = _mk_hgb(best["space"]) if best["algo"] == "hgb" else _mk_rf(best["space"])  # type: ignore[index]
    w_full = _compute_balanced_sample_weights(y_train) if args.balanced_weights else None
    base_model.fit(X_train, y_train, sample_weight=w_full) if w_full is not None else base_model.fit(X_train, y_train)
    model, calib_meta = _maybe_calibrate(base_model, X_train, y_train, calib_method)

    # Final eval on validation
    pred_val = model.predict(X_val)
    acc = accuracy_score(y_val, pred_val)
    macro_f1 = f1_score(y_val, pred_val, average="macro")

    # Save payload
    out_dir = Path(args.out_dir) / args.model_name
    out_dir.mkdir(parents=True, exist_ok=True)
    model_path = out_dir / "model.joblib"
    feature_schema_hash = _hl.sha256("|".join(sorted(feature_columns)).encode("utf-8")).hexdigest()
    payload = {
        "model": model,
        "features": feature_columns,
        "feature_schema_hash": feature_schema_hash,
        "calibration": calib_meta,  # optional
        "algo": best["algo"],
        "hparams": best["space"],
    }
    joblib.dump(payload, model_path)

    # Per-class report on validation
    cls_report = classification_report(y_val, pred_val, output_dict=True)
    cm = confusion_matrix(y_val, pred_val).tolist()

    metrics = {
        "model_name": args.model_name,
        "algo": best["algo"],
        "search_trials": args.search_trials,
        "best_space": best["space"],
        "val_accuracy": float(acc),
        "val_macro_f1": float(macro_f1),
        "precalib_val": {"accuracy": best["acc"], "macro_f1": best["macro_f1"]},
        "feature_count": len(feature_columns),
        "calibration": calib_meta,
        "cv_folds": args.cv_folds,
        "balanced_sample_weights": bool(args.balanced_weights),
        "classification_report": cls_report,
        "confusion_matrix": cm,
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, sort_keys=True), encoding="utf-8")

    # Sidecar (lightweight)
    environment_fingerprint = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": {
            "pandas": getattr(__import__("pandas"), "__version__", None),
            "scikit_learn": getattr(__import__("sklearn"), "__version__", None),
            "joblib": getattr(__import__("joblib"), "__version__", None),
        },
    }
    sidecar = {
        "schema_version": "1",
        "created_utc": __import__("datetime").datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ"),
        "model_path": str(model_path),
        "metrics_path": str(out_dir / "metrics.json"),
        "feature_schema_hash": feature_schema_hash,
        "algo": best["algo"],
        "hparams": best["space"],
        "calibration": calib_meta,
        "environment_fingerprint": environment_fingerprint,
        "training_command": "python " + " ".join([sys.argv[0]] + [arg for arg in sys.argv[1:]]),
    }
    sidecar_out = model_path.with_suffix(".sidecar.json")
    try:
        def _canonical(obj):
            return json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
        tmp = dict(sidecar)
        tmp.pop("sidecar_hash", None)
        sidecar_hash = _hl.sha256(_canonical(tmp)).hexdigest()
        sidecar["sidecar_hash"] = sidecar_hash
        sidecar_out.write_text(json.dumps(sidecar, indent=2, sort_keys=True), encoding="utf-8")
    except Exception:
        pass

    print(json.dumps({
        "status": "ok",
        "algo": best["algo"],
        "val_accuracy": acc,
        "val_macro_f1": macro_f1,
        "model_path": str(model_path),
    }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

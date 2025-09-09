from __future__ import annotations

import argparse, json
from pathlib import Path
import sys
from typing import List, Sequence, Dict, Optional, cast

import numpy as np
from sklearn.base import BaseEstimator

# Ensure repository root in sys.path when running directly
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from learning.imitation.gail import load_trajectories, derive_feature_columns, precompute_dataset, action_vocab


def train_hgb(X: np.ndarray, y: np.ndarray):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.model_selection import cross_val_score
    from sklearn.base import BaseEstimator
    clf = HistGradientBoostingClassifier(max_depth=None, learning_rate=0.1)
    acc = float(cross_val_score(clf, X, y, cv=5, scoring="accuracy").mean())
    clf.fit(X, y)
    return clf, acc


def _balanced_class_weights(y: np.ndarray, n_classes: int) -> Dict[int, float]:
    counts = np.bincount(y, minlength=n_classes).astype(float)
    total = counts.sum()
    weights = {i: (total / (n_classes * c)) if c > 0 else 0.0 for i, c in enumerate(counts)}
    return weights


def _balanced_class_weights_list(y: np.ndarray, n_classes: int) -> List[float]:
    cw = _balanced_class_weights(y, n_classes)
    return [cw[i] for i in range(n_classes)]


def train_lgbm(X: np.ndarray, y: np.ndarray, class_weight: Optional[Dict[int, float]] = None):
    try:
        import lightgbm as lgb
    except Exception as e:
        return None, None, f"lightgbm not available: {e}"
    from sklearn.model_selection import cross_val_score
    clf = lgb.LGBMClassifier(
        n_estimators=400, learning_rate=0.05, max_depth=-1, subsample=0.8, colsample_bytree=0.8,
        class_weight=class_weight if class_weight is not None else None,
    )
    try:
        acc = float(cross_val_score(cast(BaseEstimator, clf), X, y, cv=5, scoring="accuracy").mean())
        clf.fit(X, y)
        return clf, acc, None
    except Exception as e:
        return None, None, str(e)


def train_catboost(X: np.ndarray, y: np.ndarray, class_weights: Optional[List[float]] = None):
    try:
        from catboost import CatBoostClassifier
    except Exception as e:
        return None, None, f"catboost not available: {e}"
    from sklearn.model_selection import cross_val_score
    clf = CatBoostClassifier(iterations=800, learning_rate=0.05, depth=8, verbose=False,
                             class_weights=class_weights if class_weights is not None else None)
    try:
        acc = float(cross_val_score(cast(BaseEstimator, clf), X, y, cv=5, scoring="accuracy").mean())
        clf.fit(X, y)
        return clf, acc, None
    except Exception as e:
        return None, None, str(e)


def main():
    ap = argparse.ArgumentParser(description="Train supervised baselines (HGB, LightGBM, CatBoost) on trajectory-derived features")
    ap.add_argument("--trajectories", nargs="+", required=True)
    ap.add_argument("--out-dir", default="learning/models/supervised_baselines")
    ap.add_argument("--drop-feature-prefixes", nargs="*", default=[], help="Drop features starting with these prefixes (e.g., dataset_id, column_name_hash)")
    ap.add_argument("--drop-stop", action="store_true", help="Exclude STOP action from training")
    ap.add_argument("--calibrate", choices=["none","sigmoid","isotonic"], default="none")
    ap.add_argument("--cv-folds", type=int, default=5)
    ap.add_argument("--class-weight", choices=["none","balanced"], default="balanced")
    args = ap.parse_args()

    recs = load_trajectories(args.trajectories)
    if args.drop_stop:
        recs = [r for r in recs if str(r.get("action")) != "STOP"]
    feats = derive_feature_columns(recs)
    if args.drop_feature_prefixes:
        feats = [c for c in feats if not any(c == p or c.startswith(p) for p in args.drop_feature_prefixes)]
    actions_all = action_vocab()
    actions = [a for a in actions_all if (a != "STOP" if args.drop_stop else True)]
    X, y = precompute_dataset(recs, feats, actions)
    n_classes = len(actions)
    cw_dict: Optional[Dict[int, float]] = None
    cw_list: Optional[List[float]] = None
    if args.class_weight == "balanced":
        cw_dict = _balanced_class_weights(y, n_classes)
        cw_list = _balanced_class_weights_list(y, n_classes)

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "features.json").write_text(json.dumps(list(feats), indent=2), encoding="utf-8")
    (out / "actions.json").write_text(json.dumps(list(actions), indent=2), encoding="utf-8")

    report = {
        "n": int(X.shape[0]),
        "feature_dim": int(X.shape[1]),
        "majority_baseline": float(np.bincount(y, minlength=len(actions)).max() / max(1, len(y))),
    }

    # HGB
    from joblib import dump
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.metrics import classification_report, confusion_matrix
    from sklearn.model_selection import cross_val_score, cross_val_predict
    from sklearn.base import BaseEstimator
    hgb, hgb_acc = train_hgb(X, y)
    report["hgb_cv_acc"] = float(hgb_acc)
    dump(hgb, out / "hgb.joblib")
    # per-class metrics via CV predict
    try:
        y_pred_hgb = cross_val_predict(cast(BaseEstimator, hgb), X, y, cv=args.cv_folds)
        report["hgb_classification_report"] = classification_report(y, y_pred_hgb, output_dict=True, zero_division=0)
        report["hgb_confusion_matrix"] = confusion_matrix(y, y_pred_hgb).tolist()
    except Exception as e:
        report["hgb_metrics_error"] = str(e)
    # Calibration (optional)
    if args.calibrate != "none":
        try:
            method = "sigmoid" if args.calibrate == "sigmoid" else "isotonic"
            calib_hgb = CalibratedClassifierCV(cast(BaseEstimator, hgb), method=method, cv=args.cv_folds)
            calib_hgb.fit(X, y)
            dump(calib_hgb, out / f"hgb_calibrated_{method}.joblib")
            report["hgb_calibrated"] = method
        except Exception as e:
            report["hgb_calibration_error"] = str(e)

    # LightGBM
    lgbm, lgbm_acc, lgbm_err = train_lgbm(X, y, class_weight=cw_dict)
    if lgbm is not None and lgbm_acc is not None:
        dump(lgbm, out / "lgbm.joblib")
        report["lgbm_cv_acc"] = float(lgbm_acc)
        try:
            y_pred_lgbm = cross_val_predict(cast(BaseEstimator, lgbm), X, y, cv=args.cv_folds)
            report["lgbm_classification_report"] = classification_report(y, y_pred_lgbm, output_dict=True, zero_division=0)
            report["lgbm_confusion_matrix"] = confusion_matrix(y, y_pred_lgbm).tolist()
        except Exception as e:
            report["lgbm_metrics_error"] = str(e)
        if args.calibrate != "none":
            try:
                method = "sigmoid" if args.calibrate == "sigmoid" else "isotonic"
                calib_lgbm = CalibratedClassifierCV(cast(BaseEstimator, lgbm), method=method, cv=args.cv_folds)
                calib_lgbm.fit(X, y)
                dump(calib_lgbm, out / f"lgbm_calibrated_{method}.joblib")
                report["lgbm_calibrated"] = method
            except Exception as e:
                report["lgbm_calibration_error"] = str(e)
    else:
        report["lgbm_error"] = lgbm_err or "unavailable"

    # CatBoost
    cb, cb_acc, cb_err = train_catboost(X, y, class_weights=cw_list)
    if cb is not None and cb_acc is not None:
        dump(cb, out / "catboost.joblib")
        report["catboost_cv_acc"] = float(cb_acc)
        try:
            y_pred_cb = cross_val_predict(cast(BaseEstimator, cb), X, y, cv=args.cv_folds)
            report["catboost_classification_report"] = classification_report(y, y_pred_cb, output_dict=True, zero_division=0)
            report["catboost_confusion_matrix"] = confusion_matrix(y, y_pred_cb).tolist()
        except Exception as e:
            report["catboost_metrics_error"] = str(e)
        if args.calibrate != "none":
            try:
                method = "sigmoid" if args.calibrate == "sigmoid" else "isotonic"
                calib_cb = CalibratedClassifierCV(cast(BaseEstimator, cb), method=method, cv=args.cv_folds)
                calib_cb.fit(X, y)
                dump(calib_cb, out / f"catboost_calibrated_{method}.joblib")
                report["catboost_calibrated"] = method
            except Exception as e:
                report["catboost_calibration_error"] = str(e)
    else:
        report["catboost_error"] = cb_err or "unavailable"

    (out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

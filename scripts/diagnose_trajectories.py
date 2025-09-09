from __future__ import annotations
import argparse, json
from typing import List, Dict, Any
import numpy as np
from pathlib import Path
import sys

# Ensure repository root is in sys.path when running this script directly
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from learning.imitation.gail import load_trajectories, derive_feature_columns, precompute_dataset, action_vocab


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trajectories", nargs="+", required=True)
    ap.add_argument("--out", default="reports/diag_traj.json")
    ap.add_argument("--drop-stop", action="store_true", help="Exclude STOP action from diagnostics")
    args = ap.parse_args()

    # Expand globs for portability (PowerShell doesn't expand for external procs)
    import glob as _glob
    paths: list[str] = []
    for p in args.trajectories:
        if any(ch in p for ch in "*?[]"):
            paths.extend(sorted(_glob.glob(p)))
        else:
            paths.append(p)
    recs = load_trajectories(paths)
    if args.drop_stop:
        recs = [r for r in recs if str(r.get("action")) != "STOP"]
    feats = derive_feature_columns(recs)
    acts_all = action_vocab()
    acts = [a for a in acts_all if (a != "STOP" if args.drop_stop else True)]
    X, y = precompute_dataset(recs, feats, acts)
    counts = np.bincount(y, minlength=len(acts))
    majority = counts.max() / counts.sum() if counts.sum() else 0.0

    report: Dict[str, Any] = {
        "n": int(len(y)),
        "feature_dim": int(X.shape[1]),
        "class_counts": {int(i): int(c) for i, c in enumerate(counts)},
        "majority_baseline": float(majority),
        "actions": list(acts),
    }

    # quick baselines
    try:
        from sklearn.linear_model import LogisticRegression
        from sklearn.model_selection import cross_val_score, cross_val_predict
        from sklearn.metrics import classification_report, confusion_matrix
        lr = LogisticRegression(max_iter=2000, n_jobs=-1)
        acc_lr = cross_val_score(lr, X, y, cv=5, scoring="accuracy").mean()
        report["logreg_cv_acc"] = float(acc_lr)
        try:
            y_pred_lr = cross_val_predict(lr, X, y, cv=5)
            rep_lr = classification_report(y, y_pred_lr, output_dict=True, zero_division=0)
            cm_lr = confusion_matrix(y, y_pred_lr).tolist()
            report["logreg_classification_report"] = rep_lr
            report["logreg_confusion_matrix"] = cm_lr
        except Exception as e2:
            report["logreg_metrics_error"] = str(e2)
    except Exception as e:
        report["logreg_error"] = str(e)
    try:
        from sklearn.ensemble import HistGradientBoostingClassifier
        from sklearn.model_selection import cross_val_score, cross_val_predict
        from sklearn.metrics import classification_report, confusion_matrix
        hgb = HistGradientBoostingClassifier(max_depth=None, learning_rate=0.1)
        acc_hgb = cross_val_score(hgb, X, y, cv=5, scoring="accuracy").mean()
        report["hgb_cv_acc"] = float(acc_hgb)
        try:
            y_pred_hgb = cross_val_predict(hgb, X, y, cv=5)
            rep_hgb = classification_report(y, y_pred_hgb, output_dict=True, zero_division=0)
            cm_hgb = confusion_matrix(y, y_pred_hgb).tolist()
            report["hgb_classification_report"] = rep_hgb
            report["hgb_confusion_matrix"] = cm_hgb
        except Exception as e2:
            report["hgb_metrics_error"] = str(e2)
    except Exception as e:
        report["hgb_error"] = str(e)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

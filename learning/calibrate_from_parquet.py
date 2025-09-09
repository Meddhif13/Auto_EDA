"""Calibrate a saved BC model using a holdout split from columns.parquet.

This avoids needing separate train/val CSVs by re-vectorising the same
feature schema used by the trainer and fitting per-class temperatures to
minimise log loss on a validation fold. The resulting mapping is injected
into the joblib payload under payload['calibration']['temperature_per_class'].

Usage:
  python learning/calibrate_from_parquet.py \
      --data learning/data/columns.parquet \
      --model learning/models/bc_abstain_v1_cb/model.joblib \
      --out   learning/models/bc_abstain_v1_cb/model_calibrated.joblib
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Any

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import log_loss
from sklearn.model_selection import train_test_split


def _vectorize(df: pd.DataFrame):
    y = df['action_label'].astype(str)
    X = df.drop(columns=[c for c in df.columns if c in ('action_label','action_step_idx','source','dataset_id','column')])
    cat_cols = [c for c in X.columns if X[c].dtype == 'object']
    X = pd.get_dummies(X, columns=cat_cols, drop_first=False)
    X = X.fillna(0)
    return X, y


def _temperature_per_class(proba: np.ndarray, y_idx: np.ndarray) -> Dict[str, float]:
    n_classes = proba.shape[1]
    T = np.ones(n_classes, dtype=float)
    grid = np.linspace(0.5, 3.0, 13)
    def _scaled(arr: np.ndarray, Tvec: np.ndarray) -> np.ndarray:
        out = np.power(arr + 1e-12, 1.0 / np.maximum(Tvec, 1e-6))
        out /= out.sum(axis=1, keepdims=True)
        return out
    best_loss = log_loss(y_idx, _scaled(proba, T))
    for _ in range(2):
        improved = False
        for j in range(n_classes):
            best_Tj = T[j]
            best_j = best_loss
            for t in grid:
                T_try = T.copy(); T_try[j] = float(t)
                loss = log_loss(y_idx, _scaled(proba, T_try))
                if loss < best_j:
                    best_j = loss; best_Tj = float(t)
            if best_Tj != T[j]:
                T[j] = best_Tj; best_loss = best_j; improved = True
        if not improved:
            break
    return {str(i): float(t) for i, t in enumerate(T.tolist())}


def main() -> None:  # pragma: no cover
    ap = argparse.ArgumentParser(description='Per-class calibration from columns.parquet')
    ap.add_argument('--data', required=True)
    ap.add_argument('--model', required=True)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()

    df = pd.read_parquet(args.data) if args.data.endswith('.parquet') else pd.read_csv(args.data)
    X, y = _vectorize(df)
    payload: Dict[str, Any] = joblib.load(args.model)
    model = payload['model']
    feat = payload.get('features') or payload.get('columns') or []
    X = X.reindex(columns=feat, fill_value=0)
    Xtr, Xval, ytr, yval = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y if y.nunique()>1 else None)
    # Fit on Xtr only if model supports partial refit? Keep as-is; just use Xval for calibration.
    classes = getattr(model, 'classes_', None)
    if classes is None:
        raise RuntimeError('Model does not expose classes_')
    class_to_idx = {str(c): i for i, c in enumerate(classes)}
    y_idx = np.array([class_to_idx[str(c)] for c in yval], dtype=int)
    proba = model.predict_proba(Xval)
    # Compute per-class temperature map and align to classes
    t_map_idx = _temperature_per_class(np.asarray(proba, dtype=float), y_idx)
    t_map = {str(c): float(t_map_idx[str(i)]) for i, c in enumerate(classes)}
    calib = dict(payload.get('calibration') or {})
    calib['temperature_per_class'] = t_map
    payload['calibration'] = calib
    outp = Path(args.out)
    outp.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(payload, outp)
    print({'written': str(outp), 'classes': len(classes)})


if __name__ == '__main__':
    main()


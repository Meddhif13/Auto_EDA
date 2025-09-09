"""Train Behaviour Cloning model with rare-class boosting and optional 'abstain'.

This script trains a classifier over decisive EDA actions using the feature
dataset produced by learning/dataset_builder.py. It supports:
- Class-weighted training or simple random oversampling of rare classes
- Optional 'abstain' class ingestion from a provided CSV (same schema as
  columns.parquet with action_label='abstain')
- Choice of model: LightGBM/CatBoost (if installed) or scikit-learn HGB

Usage (example):
  # 1) Build the dataset
  python learning/dataset_builder.py --logs-dir logs --expert-sessions corpora/expert/sessions --out-dir learning/data --metrics-out learning/data/metrics.json

  # 2) Train with class-weighting
  python learning/train_bc_with_abstain.py --data learning/data/columns.parquet \
      --model-out learning/models/bc_bc_abstain/model.joblib --algo hgb \
      --class-weight balanced --oversample-min-count 0

  # 2') Optionally include abstain negatives
  python learning/train_bc_with_abstain.py --data learning/data/columns.parquet \
      --abstain-csv learning/data/abstain.csv --model-out learning/models/bc_bc_abstain/model.joblib

Notes:
- This script does not require GPU; pass --algo lgbm/catboost to use GPU-capable models if available.
- The saved payload matches planner expectations: {'model','features','feature_schema_hash','calibration','algo','hparams'}
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Any, Optional

import joblib
import numpy as np
import pandas as pd


def _load(df_path: str, abstain_csv: Optional[str]) -> pd.DataFrame:
    df = pd.read_parquet(df_path) if df_path.endswith('.parquet') else pd.read_csv(df_path)
    if abstain_csv:
        try:
            ab = pd.read_csv(abstain_csv)
            if 'action_label' not in ab.columns:
                ab['action_label'] = 'abstain'
            df = pd.concat([df, ab], ignore_index=True)
        except Exception:
            pass
    return df


def _vectorize(df: pd.DataFrame):
    y = df['action_label'].astype(str)
    X = df.drop(columns=[c for c in df.columns if c in ('action_label','action_step_idx','source','dataset_id','column')])
    # One-hot for small categorical feature hints
    cat_cols = [c for c in X.columns if X[c].dtype == 'object']
    X = pd.get_dummies(X, columns=cat_cols, drop_first=False)
    X = X.fillna(0)
    return X, y


def _train_hgb(X, y, class_weight: Optional[str]):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.utils.class_weight import compute_class_weight
    classes = np.unique(y)
    cw = None
    if class_weight == 'balanced':
        w = compute_class_weight(class_weight='balanced', classes=classes, y=y)
        cw = {c: float(w[i]) for i, c in enumerate(classes)}
    clf = HistGradientBoostingClassifier(random_state=42)
    sample_weight = None
    if cw is not None:
        m = {c: cw[c] for c in classes}
        sample_weight = y.map(m).astype(float)
    clf.fit(X, y, sample_weight=sample_weight)
    return clf


def _oversample(X: pd.DataFrame, y: pd.Series, min_count: int) -> tuple[pd.DataFrame, pd.Series]:
    if min_count <= 0:
        return X, y
    from sklearn.utils import resample
    Xy = X.copy()
    Xy['__y__'] = y.values
    out = []
    for cls, grp in Xy.groupby('__y__'):
        if len(grp) >= min_count:
            out.append(grp)
        else:
            grp_upsampled = resample(grp, replace=True, n_samples=min_count, random_state=42)
            out.append(grp_upsampled)
    X2y2 = pd.concat(out, ignore_index=True)
    y2 = X2y2['__y__']; X2 = X2y2.drop(columns=['__y__'])
    return X2, y2


def main() -> None:  # pragma: no cover
    ap = argparse.ArgumentParser(description='Train BC with optional abstain and oversampling')
    ap.add_argument('--data', required=True, help='Path to columns.parquet from dataset_builder')
    ap.add_argument('--model-out', required=True, help='Output joblib path')
    ap.add_argument('--algo', choices=['hgb','lgbm','catboost'], default='hgb')
    ap.add_argument('--class-weight', choices=['balanced', 'none'], default='balanced')
    ap.add_argument('--oversample-min-count', type=int, default=0)
    ap.add_argument('--abstain-csv', default=None, help='Optional CSV with abstain rows to append')
    ap.add_argument('--gpu', action='store_true', help='Prefer GPU if supported by the chosen algo')
    args = ap.parse_args()

    df = _load(args.data, args.abstain_csv)
    X, y = _vectorize(df)
    # Oversample rare classes if requested
    if args.oversample_min_count > 0:
        X, y = _oversample(X, y, args.oversample_min_count)

    if args.algo == 'lgbm':
        try:
            import lightgbm as lgb
            if args.gpu:
                clf = lgb.LGBMClassifier(objective='multiclass', num_leaves=31, learning_rate=0.1, n_estimators=300, device_type='gpu')
            else:
                clf = lgb.LGBMClassifier(objective='multiclass', num_leaves=31, learning_rate=0.1, n_estimators=300)
            clf.fit(X, y)
            algo = 'lgbm'
        except Exception:
            clf = _train_hgb(X, y, 'balanced' if args.class_weight=='balanced' else None)
            algo = 'hgb'
    elif args.algo == 'catboost':
        try:
            from catboost import CatBoostClassifier
            if args.gpu:
                clf = CatBoostClassifier(iterations=800, learning_rate=0.1, depth=8, loss_function='MultiClass', verbose=False, task_type='GPU')
            else:
                clf = CatBoostClassifier(iterations=500, learning_rate=0.1, depth=6, loss_function='MultiClass', verbose=False)
            clf.fit(X, y)
            algo = 'catboost'
        except Exception:
            clf = _train_hgb(X, y, 'balanced' if args.class_weight=='balanced' else None)
            algo = 'hgb'
    else:
        clf = _train_hgb(X, y, 'balanced' if args.class_weight=='balanced' else None)
        algo = 'hgb'

    payload: Dict[str, Any] = {
        'model': clf,
        'features': list(X.columns),
        'feature_schema_hash': None,
        'calibration': {},
        'algo': algo,
        'hparams': {
            'class_weight': args.class_weight,
            'oversample_min_count': int(args.oversample_min_count),
        },
    }
    outp = Path(args.model_out)
    outp.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(payload, outp)
    print(json.dumps({'written': str(outp), 'algo': algo, 'n_features': len(X.columns), 'classes': int(pd.Series(y).nunique())}))


if __name__ == '__main__':  # pragma: no cover
    main()

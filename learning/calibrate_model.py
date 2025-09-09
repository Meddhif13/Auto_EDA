"""Offline probability calibration utilities for the Hybrid Planner (Milestone 2 completion).

This script supports two lightweight calibration strategies applied to an existing
behaviour cloning model trained via ``learning/model.py``:

1. Temperature scaling (single scalar T > 0) optimised on validation set to minimise
   negative log-likelihood (approximated using existing predicted class probabilities).
2. Temperature per class/action (vector of T_j), optimised by simple coordinate
   search over a small grid. Output key: "temperature_per_class".
3. Platt scaling per class (independent logistic transforms a*p + b) applied to the
   predicted probabilities then renormalised. This is a heuristic variant because
   classical Platt scaling operates on decision scores; we only have probabilities.

The resulting calibration parameters are injected into the saved joblib payload under
``payload['calibration']`` with keys ``temperature`` or ``platt``. The hybrid planner will
apply these adjustments at inference time without needing to retrain the base model.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Any

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import log_loss


def _load_payload(model_path: str) -> Dict[str, Any]:
    return joblib.load(model_path)


def _prepare_data(train_csv: str, val_csv: str, payload: Dict[str, Any]):
    train_df = pd.read_csv(train_csv)
    val_df = pd.read_csv(val_csv)
    X_val = val_df.drop(columns=["label"])\
        .reindex(columns=payload["columns"], fill_value=0)
    y_val = val_df["label"].values
    model = payload["model"]
    proba = model.predict_proba(X_val)
    classes = getattr(model, "classes_", [])
    class_to_idx = {c: i for i, c in enumerate(classes)}
    y_idx = np.array([class_to_idx[c] for c in y_val])
    return proba, y_idx, classes


def _temperature_scale(proba: np.ndarray, y_idx: np.ndarray) -> float:
    # Optimise temperature T using simple 1D search (avoid scipy dep)
    best_T, best_loss = 1.0, float("inf")
    for T in np.linspace(0.5, 3.0, 26):  # coarse grid
        scaled = np.power(proba + 1e-12, 1.0 / T)
        scaled /= scaled.sum(axis=1, keepdims=True)
        loss = log_loss(y_idx, scaled)
        if loss < best_loss:
            best_loss, best_T = loss, T
    return float(best_T)


def _temperature_per_class(proba: np.ndarray, y_idx: np.ndarray, classes: list) -> Dict[str, float]:
    """Coordinate search for per-class temperatures.

    Minimises log-loss by raising each class probability to 1/T_j and renormalising.
    """
    n_classes = proba.shape[1]
    T = np.ones(n_classes, dtype=float)
    grid = np.linspace(0.5, 3.0, 13)
    def _scaled(arr: np.ndarray, Tvec: np.ndarray) -> np.ndarray:
        out = np.power(arr + 1e-12, 1.0 / np.maximum(Tvec, 1e-6))
        out /= out.sum(axis=1, keepdims=True)
        return out
    base = _scaled(proba, T)
    best_loss = log_loss(y_idx, base)
    for _ in range(2):  # a couple of passes is enough for small grids
        improved = False
        for j in range(n_classes):
            best_Tj = T[j]
            best_j_loss = best_loss
            for t in grid:
                T_try = T.copy(); T_try[j] = float(t)
                loss = log_loss(y_idx, _scaled(proba, T_try))
                if loss < best_j_loss:
                    best_j_loss = loss
                    best_Tj = float(t)
            if best_Tj != T[j]:
                T[j] = best_Tj
                best_loss = best_j_loss
                improved = True
        if not improved:
            break
    return {str(c): float(t) for c, t in zip(classes, T.tolist())}


def _platt_scale(proba: np.ndarray, y_idx: np.ndarray) -> Dict[str, Dict[str, float]]:
    # Fit independent logistic a*p + b per class via small grid search
    n_classes = proba.shape[1]
    params: Dict[str, Dict[str, float]] = {}
    for j in range(n_classes):
        p = proba[:, j]
        y_bin = (y_idx == j).astype(float)
        best = (1.0, 0.0)
        best_loss = float("inf")
        for a in np.linspace(0.5, 3.0, 11):
            for b in np.linspace(-1.0, 1.0, 11):
                z = 1.0 / (1.0 + np.exp(-(a * p + b)))
                # recompose provisional distribution for loss
                tmp = proba.copy()
                tmp[:, j] = z
                tmp /= tmp.sum(axis=1, keepdims=True)
                # compute pseudo log loss vs true class
                loss = log_loss(y_idx, tmp)
                if loss < best_loss:
                    best_loss = loss
                    best = (float(a), float(b))
        params[str(j)] = {"a": best[0], "b": best[1]}
    return params


def main() -> None:
    ap = argparse.ArgumentParser(description="Calibrate behaviour cloning model probabilities")
    ap.add_argument("--model", required=True, help="Path to existing joblib model payload")
    ap.add_argument("--train", required=True, help="Training CSV (for completeness; unused now)")
    ap.add_argument("--val", required=True, help="Validation CSV for calibration optimisation")
    ap.add_argument("--strategy", choices=["temperature", "temperature-per-class", "platt"], default="temperature")
    ap.add_argument("--out", help="Optional alternate output path (defaults to in-place overwrite)")
    args = ap.parse_args()

    payload = _load_payload(args.model)
    proba, y_idx, classes = _prepare_data(args.train, args.val, payload)
    if args.strategy == "temperature":
        T = _temperature_scale(proba, y_idx)
        payload["calibration"] = {"temperature": T}
        meta = {"strategy": "temperature", "temperature": T}
    elif args.strategy == "temperature-per-class":
        tmap = _temperature_per_class(proba, y_idx, list(classes))
        payload["calibration"] = {"temperature_per_class": tmap}
        meta = {"strategy": "temperature-per-class", "temperature_per_class": tmap}
    else:
        platt = _platt_scale(proba, y_idx)
        payload["calibration"] = {"platt": platt}
        meta = {"strategy": "platt", "platt": platt}

    out_path = args.out or args.model
    joblib.dump(payload, out_path)
    print(json.dumps({"written": out_path, **meta}))


if __name__ == "__main__":  # pragma: no cover
    main()

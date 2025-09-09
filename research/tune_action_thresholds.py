"""Tune per-action BC thresholds to meet a target precision.

For a given dataset CSV, ground-truth YAML, and BC model payload, this script
computes advisory predictions and sweeps thresholds per action to find the
lowest threshold achieving a target precision (>=) while maximising override
rate. It outputs a JSON mapping action->threshold and summary metrics.

Usage:
  python research/tune_action_thresholds.py DATA.csv TRUTH.yaml \
      --bc-model path/to/model.joblib --target-precision 0.7 \
      --out reports/tuned_action_thresholds.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Any, List, Tuple, Optional, DefaultDict
from collections import defaultdict

import numpy as np
import pandas as pd

from planner.hybrid_planner import HybridPlanner
from metadata.metadata_extractor import MetadataExtractor
from research import validate_actions


def _expected_action_set(truth: List[Tuple[str, str]]) -> set[Tuple[str, str]]:
    out = set()
    for rid_or_action, col in truth:
        act = validate_actions.RULE_ACTIONS.get(rid_or_action) or rid_or_action
        out.add((validate_actions.canonical_action(act, loose=True), validate_actions.normalize_name(col)))
    return out


def _collect(df_path: str, truth_path: str, bc_model: str) -> List[Tuple[str, str, float, int]]:
    """Return list of (column, action, prob, correct) for BC advisory predictions.

    correct=1 if predicted action matches one of the expected actions for column (canonicalised), else 0.
    """
    df = pd.read_csv(df_path, low_memory=False)
    meta = MetadataExtractor(df).extract()
    planner = HybridPlanner(bc_model_path=bc_model)
    if 'hybrid' not in planner.cfg:
        planner.cfg['hybrid'] = {}
    adv = planner.cfg['hybrid'].get('advisory', {}) or {}
    adv['log_only'] = True
    planner.cfg['hybrid']['advisory'] = adv
    actions = planner.decide(meta)
    expected = validate_actions.load_truth(truth_path)
    expected_set = _expected_action_set(expected)
    rows: List[Tuple[str, str, float, int]] = []
    for step in actions:
        a = step
        if not isinstance(a, dict) or a.get('action') in ('calibration_info', None):
            continue
        col = a.get('column')
        pred = a.get('bc_advisory_pred_action')
        prob = a.get('bc_advisory_prob')
        if not pred or col is None or prob is None:
            continue
        can = validate_actions.canonical_action(str(pred), loose=True)
        ncol = validate_actions.normalize_name(str(col))
        correct = 1 if (can, ncol) in expected_set else 0
        try:
            p = float(prob)
        except Exception:
            continue
        rows.append((ncol, can, p, correct))
    return rows


def _tune(rows: List[Tuple[str, str, float, int]], target_precision: float) -> Dict[str, Any]:
    by_action: DefaultDict[str, List[Tuple[float, int]]] = defaultdict(list)
    for _, act, p, y in rows:
        by_action[act].append((p, y))
    rec: Dict[str, float] = {}
    per_action_metrics: Dict[str, Dict[str, float]] = {}
    for act, arr in by_action.items():
        if not arr:
            continue
        ps = np.array([p for p, _ in arr], dtype=float)
        ys = np.array([y for _, y in arr], dtype=float)
        # Candidate thresholds from unique probs plus small grid
        candidates = sorted(set([float(x) for x in ps.tolist()] + np.linspace(0.5, 0.99, 50).tolist()))
        best_thr: Optional[float] = None
        best_rate: float = -1.0
        best_prec: float = 0.0
        for t in candidates:
            mask = ps >= t
            n = int(mask.sum())
            if n == 0:
                continue
            prec = float(ys[mask].mean())
            rate = n / len(ps)
            # choose lowest t that attains target precision and maximises rate
            if prec >= target_precision:
                # prefer lower thresholds (more permissive) when rates tie within 1e-6
                if (rate > best_rate + 1e-6) or (best_thr is None):
                    best_rate = rate
                    best_prec = prec
                    best_thr = float(t)
        if best_thr is None:
            # fallback: pick t that maximises precision, then rate
            best_thr = float(max(candidates))
            best_prec = 0.0
            best_rate = 0.0
            for t in candidates:
                mask = ps >= t
                n = int(mask.sum())
                if n == 0:
                    continue
                prec = float(ys[mask].mean())
                rate = n / len(ps)
                if (prec > best_prec + 1e-6) or (abs(prec - best_prec) <= 1e-6 and rate > best_rate):
                    best_prec = prec
                    best_rate = rate
                    best_thr = float(t)
        rec[act] = float(best_thr)
        per_action_metrics[act] = {"precision": float(best_prec), "rate": float(best_rate)}
    return {"thresholds": rec, "per_action": per_action_metrics}


def main() -> None:  # pragma: no cover
    ap = argparse.ArgumentParser(description="Tune per-action BC thresholds for target precision")
    ap.add_argument('data', help='CSV path')
    ap.add_argument('truth', help='Ground-truth YAML path')
    ap.add_argument('--bc-model', required=True, help='BC model payload (joblib)')
    ap.add_argument('--target-precision', type=float, default=0.7)
    ap.add_argument('--out', default='reports/tuned_action_thresholds.json')
    args = ap.parse_args()

    rows = _collect(args.data, args.truth, args.bc_model)
    res = _tune(rows, float(args.target_precision))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=2), encoding='utf-8')
    print(json.dumps({"written": args.out, "actions": len(res.get('thresholds', {}))}))


if __name__ == '__main__':
    main()


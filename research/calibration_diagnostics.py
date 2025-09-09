"""Calibration diagnostics for BC (and optional GAIL) advisory.

Generates reliability curves (overall and per-action), a probability histogram,
and summary JSON using a dataset CSV, ground-truth YAML, and a BC model payload.

Usage:
  python research/calibration_diagnostics.py DATA.csv TRUTH.yaml \
      --bc-model path/to/model.joblib --out-dir reports/calibration \
      [--bins 10] [--plot]

Notes:
- Uses HybridPlanner in advisory mode to produce bc_advisory_* annotations.
- Correctness is defined by matching the predicted action against the expected
  action set for that column using validate_actions canonicalisation.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Any, List, Tuple, Optional, DefaultDict
from collections import defaultdict

import numpy as np
import pandas as pd

# Local imports from repo
# Ensure project root on path when running as a script
import sys as _sys
_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_ROOT))

from planner.hybrid_planner import HybridPlanner
from metadata.metadata_extractor import MetadataExtractor
from research import validate_actions


@dataclass
class Record:
    column: str
    pred_action: str
    prob: float
    correct: int  # 1 or 0


def _expected_action_set(truth: List[Tuple[str, str]]) -> set[Tuple[str, str]]:
    """Return canonical (action, column) pairs from truth list.

    Truth can contain rule ids; we map them to actions. Columns are normalised.
    """
    out = set()
    for rid_or_action, col in truth:
        act = validate_actions.RULE_ACTIONS.get(rid_or_action) or rid_or_action
        out.add((validate_actions.canonical_action(act, loose=True), validate_actions.normalize_name(col)))
    return out


def _collect_records(df_path: str, truth_path: str, bc_model: str) -> List[Record]:
    # Load data and compute metadata once
    df = pd.read_csv(df_path, low_memory=False)
    meta = MetadataExtractor(df).extract()
    # Advisory mode HybridPlanner
    planner = HybridPlanner(bc_model_path=bc_model)
    # Enable advisory logging without touching YAML defaults
    if 'hybrid' not in planner.cfg:
        planner.cfg['hybrid'] = {}
    adv = planner.cfg['hybrid'].get('advisory', {}) or {}
    adv['log_only'] = True
    planner.cfg['hybrid']['advisory'] = adv
    actions = planner.decide(meta)

    # Load expected set
    expected = validate_actions.load_truth(truth_path)
    expected_set = _expected_action_set(expected)

    recs: List[Record] = []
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
        recs.append(Record(column=ncol, pred_action=can, prob=p, correct=correct))
    return recs


def _bin_stats(recs: List[Record], bins: int = 10) -> Dict[str, Any]:
    if not recs:
        return {"overall": [], "per_action": {}, "n": 0}
    probs = np.array([r.prob for r in recs], dtype=float)
    corr = np.array([r.correct for r in recs], dtype=float)
    # Bin edges in [0,1]
    edges = np.linspace(0.0, 1.0, bins + 1)
    didx = np.digitize(probs, bins=edges, right=True) - 1
    didx = np.clip(didx, 0, bins - 1)
    overall: List[Dict[str, float]] = []
    for i in range(bins):
        mask = didx == i
        n = int(mask.sum())
        if n == 0:
            overall.append({"bin": i, "count": 0, "avg_prob": float((edges[i] + edges[i+1]) / 2), "empirical": None})
        else:
            avg_p = float(probs[mask].mean())
            emp = float(corr[mask].mean())
            overall.append({"bin": i, "count": n, "avg_prob": avg_p, "empirical": emp})
    # Per-action
    by_action: DefaultDict[str, List[Record]] = defaultdict(list)
    for r in recs:
        by_action[r.pred_action].append(r)
    per_action: Dict[str, List[Dict[str, float]]] = {}
    for act, rows in by_action.items():
        probs2 = np.array([r.prob for r in rows], dtype=float)
        corr2 = np.array([r.correct for r in rows], dtype=float)
        didx2 = np.digitize(probs2, bins=edges, right=True) - 1
        didx2 = np.clip(didx2, 0, bins - 1)
        series: List[Dict[str, float]] = []
        for i in range(bins):
            mask = didx2 == i
            n = int(mask.sum())
            if n == 0:
                series.append({"bin": i, "count": 0, "avg_prob": float((edges[i] + edges[i+1]) / 2), "empirical": None})
            else:
                series.append({
                    "bin": i,
                    "count": n,
                    "avg_prob": float(probs2[mask].mean()),
                    "empirical": float(corr2[mask].mean()),
                })
        per_action[act] = series
    return {"overall": overall, "per_action": per_action, "n": len(recs)}


def _write_plots(stats: Dict[str, Any], out_dir: Path, title_suffix: str = "") -> None:
    try:
        import matplotlib.pyplot as plt
    except Exception:
        return
    # Overall reliability
    overall = stats.get("overall", [])
    if overall:
        xs = [d["avg_prob"] for d in overall if d.get("empirical") is not None]
        ys = [d["empirical"] for d in overall if d.get("empirical") is not None]
        plt.figure(figsize=(5,5))
        plt.plot([0,1],[0,1], 'k--', label='ideal')
        if xs:
            plt.plot(xs, ys, marker='o', label='bc')
        plt.xlabel('Predicted probability')
        plt.ylabel('Empirical correctness')
        plt.title(f'Reliability Curve {title_suffix}'.strip())
        plt.legend()
        out_dir.mkdir(parents=True, exist_ok=True)
        plt.savefig(out_dir / 'reliability_overall.png', bbox_inches='tight')
        plt.close()

    # Per-action small multiples
    per_action = stats.get("per_action", {}) or {}
    if per_action:
        n = len(per_action)
        cols = min(3, n)
        rows = int(np.ceil(n / cols))
        plt.figure(figsize=(5*cols, 4*rows))
        for i, (act, series) in enumerate(sorted(per_action.items()), start=1):
            xs = [d["avg_prob"] for d in series if d.get("empirical") is not None]
            ys = [d["empirical"] for d in series if d.get("empirical") is not None]
            ax = plt.subplot(rows, cols, i)
            ax.plot([0,1],[0,1], 'k--')
            if xs:
                ax.plot(xs, ys, marker='o')
            ax.set_title(act)
            ax.set_xlabel('p')
            ax.set_ylabel('empirical')
        out_dir.mkdir(parents=True, exist_ok=True)
        plt.suptitle(f'Per-action Reliability {title_suffix}'.strip())
        plt.tight_layout()
        plt.savefig(out_dir / 'reliability_per_action.png', bbox_inches='tight')
        plt.close()


def main() -> None:  # pragma: no cover
    ap = argparse.ArgumentParser(description="Calibration diagnostics for BC advisory")
    ap.add_argument('data', help='CSV path')
    ap.add_argument('truth', help='Ground-truth YAML path')
    ap.add_argument('--bc-model', required=True, help='BC model payload (joblib)')
    ap.add_argument('--out-dir', default='reports/calibration', help='Output directory')
    ap.add_argument('--bins', type=int, default=10, help='Number of bins for reliability')
    ap.add_argument('--plot', action='store_true', help='Write reliability plots')
    args = ap.parse_args()

    recs = _collect_records(args.data, args.truth, args.bc_model)
    stats = _bin_stats(recs, bins=max(3, int(args.bins)))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    # Write JSON and CSV of records
    (out_dir / 'records.json').write_text(json.dumps([r.__dict__ for r in recs], indent=2), encoding='utf-8')
    (out_dir / 'stats.json').write_text(json.dumps(stats, indent=2), encoding='utf-8')
    pd.DataFrame([r.__dict__ for r in recs]).to_csv(out_dir / 'records.csv', index=False)
    if args.plot:
        title = Path(args.data).stem
        _write_plots(stats, out_dir, title_suffix=title)
    print(json.dumps({"records": len(recs), "out_dir": str(out_dir)}))


if __name__ == '__main__':
    main()

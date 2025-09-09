"""Evaluate GAIL advisory predictions against ground-truth expected actions.

This does NOT execute true hybrid overrides. It loads the Thinker rule plan and the
GAIL policy, then computes:
- override candidates: columns where GAIL predicts a different action than the rule
  with probability >= threshold.
- override_precision: fraction of those candidate overrides that match an expected
  (action, column) pair from the ground-truth YAML (using canonicalization rules).
- override_rate: candidate_override_count / total_actions_in_rule_plan.

Outputs a compact JSON for each dataset. Intended for apples-to-apples advisory
comparison versus BC thresholds without re-wiring the planner.
"""
from __future__ import annotations

import argparse, json
from pathlib import Path
from typing import Dict, Any, Tuple, List

import sys as _sys
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in _sys.path:
    _sys.path.insert(0, str(REPO_ROOT))

from metadata.metadata_extractor import MetadataExtractor  # type: ignore
from thinker.rule_engine import ThinkerRuleEngine  # type: ignore
from planner.hybrid_planner import HybridPlanner  # type: ignore

try:
    from research import validate_actions  # type: ignore
except Exception:
    _sys.path.append(str(Path(__file__).resolve().parent))
    import validate_actions  # type: ignore

from learning.imitation.gail import load_policy as gail_load_policy  # type: ignore
from learning.imitation.gail import _load_feature_list as gail_feature_list  # type: ignore
from learning.imitation.gail import policy_predict as gail_predict  # type: ignore
from learning.imitation.gail import policy_proba as gail_proba  # type: ignore


def _predict_gail(meta: dict, gail_dir: str, temperature: float | None = None) -> Dict[str, Dict[str, Any]]:
    """Return per-column {pred_action, prob} from a GAIL policy dir.

    Mirrors HybridPlanner._predict_actions_imitation (GAIL branch) with minimal duplication.
    """
    # Load policy and feature list
    policy, actions = gail_load_policy(gail_dir)
    try:
        feats = json.loads(Path(gail_dir, "features.json").read_text(encoding="utf-8"))
    except Exception:
        feats = gail_feature_list()

    # Build states per column using a subset of known features
    results: Dict[str, Dict[str, Any]] = {}
    cols = list(meta.get("columns", {}).keys())
    dataset_id = meta.get("dataset_id") or meta.get("name") or "unknown"
    for col in cols:
        cmeta = meta["columns"].get(col, {})
        dtype = cmeta.get("dtype") or "unknown"
        semantic = cmeta.get("semantic_type") or ("numeric" if any(k in str(dtype).lower() for k in ("int","float","double","decimal")) else "categorical")
        n_unique = cmeta.get("n_unique") or 0
        # missing_frac normalisation
        mp = cmeta.get("missing_pct", 0.0)
        try:
            mp_f = float(mp); missing_frac = mp_f / 100.0 if mp_f > 1.0 else mp_f
        except Exception:
            missing_frac = 0.0
        state = {
            "missing_frac": float(missing_frac),
            "n_unique": int(n_unique) if n_unique is not None else 0,
            "is_constant": int(isinstance(n_unique, (int, float)) and int(n_unique) == 1),
            "skew": float(cmeta.get("skew") or 0.0),
            "kurtosis": float(cmeta.get("kurtosis") or 0.0),
            "max_corr": 0.0,
            "mean": float(cmeta.get("mean") or 0.0),
            "median": float(cmeta.get("median") or 0.0),
            "std": float(cmeta.get("std") or 0.0),
            "iqr": float(cmeta.get("iqr") or 0.0),
            "min": float(cmeta.get("min") or 0.0),
            "max": float(cmeta.get("max") or 0.0),
            "pct_zeros": float(cmeta.get("pct_zeros") or 0.0),
            "entropy": float(cmeta.get("entropy") or 0.0),
            "pct_numeric_values": 1.0 if any(k in str(dtype).lower() for k in ("int","float","double","decimal")) else 0.0,
            "length_mean": float(cmeta.get("length_mean") or 0.0),
            "global_n_rows": int(meta.get("num_rows") or 0),
            "global_n_cols": int(meta.get("num_columns") or 0),
            "dtype": str(dtype),
            "semantic_type": str(semantic),
            "source": "gail_eval",
        }
        try:
            if temperature and float(temperature) != 1.0:
                import numpy as _np
                probs = gail_proba(policy, feats, actions or [], state, dataset_id=str(dataset_id), column_name=str(col))
                t = float(temperature)
                logits = _np.log(_np.clip(probs, 1e-12, 1.0))
                logits /= t
                exp = _np.exp(logits - logits.max())
                probs_t = exp / exp.sum()
                idx = int(probs_t.argmax())
                act = str(actions[idx])
                prob = float(probs_t[idx])
                results[col] = {"pred_action": act, "prob": prob}
            else:
                act, prob = gail_predict(policy, feats, actions or [], state, dataset_id=str(dataset_id), column_name=str(col))  # type: ignore[arg-type]
                results[col] = {"pred_action": act, "prob": float(prob)}
        except Exception:
            continue
    return results


def evaluate_gail_advisory(data_csv: str, truth_yaml: str, gail_dir: str, threshold: float | None = None, temperature: float | None = None) -> Dict[str, Any]:
    import pandas as pd
    df = pd.read_csv(data_csv, low_memory=False)
    meta = MetadataExtractor(df, compute_correlations=True).extract()
    # Rule plan
    rule_engine = ThinkerRuleEngine()
    rule_actions = rule_engine.decide(meta)
    # GAIL predictions per column
    preds = _predict_gail(meta, gail_dir, temperature=temperature)
    tau = float(threshold if threshold is not None else 0.4)
    # Expected action set
    expected = validate_actions.load_truth(truth_yaml)
    expected_actions = {
        (
            validate_actions.canonical_action(validate_actions.RULE_ACTIONS.get(rid) or rid, loose=True),
            validate_actions.normalize_name(col),
        )
        for rid, col in expected
    }
    # First occurrence of a rule action per column (approximate target)
    first_rule_by_col: Dict[str, Dict[str, Any]] = {}
    for a in rule_actions:
        c = a.get("column")
        if not c or c in first_rule_by_col:
            continue
        first_rule_by_col[c] = a
    # Compute override candidates
    overrides: List[Tuple[str, str]] = []
    for col, p in preds.items():
        if p.get("prob", 0.0) < tau:
            continue
        rule_a = first_rule_by_col.get(col)
        if not rule_a:
            continue
        pred_action = str(p.get("pred_action"))
        if pred_action and pred_action != rule_a.get("action"):
            overrides.append((pred_action, col))
    overrides_norm = [
        (
            validate_actions.canonical_action(a, loose=True),
            validate_actions.normalize_name(c),
        )
        for a, c in overrides
    ]
    correct_overrides = [o for o in overrides_norm if o in expected_actions]
    override_precision = (len(correct_overrides) / len(overrides)) if overrides else None
    override_rate = (len(overrides) / max(1, len(rule_actions))) if rule_actions else None
    return {
        "dataset": Path(data_csv).stem,
        "expected_count": len(expected_actions),
        "rule_actions": len(rule_actions),
        "override_candidates": len(overrides),
        "override_precision": override_precision,
        "override_rate": override_rate,
        "threshold": tau,
        "gail_dir": gail_dir,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate GAIL advisory precision/rate vs ground-truth")
    ap.add_argument("data", help="Input CSV")
    ap.add_argument("truth", help="Ground truth YAML")
    ap.add_argument("--gail-dir", required=True, help="Path to trained GAIL model directory")
    ap.add_argument("--threshold", type=float, default=None, help="Probability threshold for advisory overrides")
    ap.add_argument("--temperature", type=float, default=None, help="Optional temperature scaling applied to GAIL probabilities")
    ap.add_argument("--out", default="reports/gail_advisory_eval.json")
    args = ap.parse_args()
    m = evaluate_gail_advisory(args.data, args.truth, args.gail_dir, threshold=args.threshold, temperature=args.temperature)
    print(json.dumps(m, indent=2))
    outp = Path(args.out)
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(m, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

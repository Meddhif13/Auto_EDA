"""Sweep BC confidence threshold τ and select value maximizing net metric (coverage - over_fire).

Usage:
    python research/tune_hybrid_threshold.py DATA.csv GROUND_TRUTH.yaml --bc-model model.pkl \
            --grid 0.4 0.5 0.6 0.7 0.8 --out reports/hybrid_tau.json --update-config

Notes:
- Computes metadata once with sparse correlations for wide datasets and reuses it across τ.
- Does NOT mutate config during sweep; instead, optionally writes the best τ back at the end.
"""
from __future__ import annotations

import argparse, json
from pathlib import Path
import yaml
from typing import List, Dict, Any, Tuple

# Ensure project root in path when running as a script
import sys as _sys
_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_ROOT))

from planner.hybrid_planner import HybridPlanner
from metadata.metadata_extractor import MetadataExtractor
from thinker.rule_engine import ThinkerRuleEngine
from research import validate_actions


def load_cfg(path: str) -> Dict[str, Any]:
    with open(path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def save_cfg(path: str, cfg: Dict[str, Any]) -> None:
    with open(path, 'w', encoding='utf-8') as f:
        yaml.dump(cfg, f, sort_keys=False)


def _compute_meta_once(
    df_path: str,
    *,
    partial_correlations: bool | None = None,
    corr_candidate_limit: int | None = None,
    corr_row_sample: int | None = None,
    corr_topk: int = 5,
    corr_sfs_threshold: float | None = None,
) -> Dict[str, Any]:
    import pandas as pd
    # Robust CSV load with encoding fallbacks
    encodings = [None, 'utf-8', 'utf-8-sig', 'latin1']
    last_err: Exception | None = None
    for enc in encodings:
        try:
            df = pd.read_csv(df_path, low_memory=False, encoding=enc) if enc else pd.read_csv(df_path, low_memory=False)
            break
        except UnicodeDecodeError as e:
            last_err = e
            continue
    else:
        # If all encodings failed, re-raise last error
        raise last_err  # type: ignore[misc]
    is_wide = df.shape[1] > 400
    use_partial = partial_correlations if partial_correlations is not None else is_wide
    meta = MetadataExtractor(
        df,
        compute_correlations=True,
        partial_correlations=use_partial,
        corr_candidate_limit=corr_candidate_limit if corr_candidate_limit is not None else (800 if is_wide else None),
        corr_row_sample=corr_row_sample if corr_row_sample is not None else (5000 if is_wide else None),
        corr_topk=corr_topk,
        corr_sfs_threshold=corr_sfs_threshold if corr_sfs_threshold is not None else (0.92 if is_wide else None),
    ).extract()
    return meta


def _fired_from_actions(actions: List[Dict[str, Any]]) -> List[Tuple[str, str]]:
    out: List[Tuple[str, str]] = []
    for a in actions:
        act = str(a.get('action') or '')
        col = str(a.get('column') or '')
        out.append((act, col))
    return out


def _override_stats(actions: List[Dict[str, Any]], expected: List[Tuple[str, str]]) -> Tuple[float, float | None]:
    overrides = [(a.get('action'), a.get('column')) for a in actions if a.get('source') == 'bc' and a.get('action') != 'calibration_info']
    # translate expected to actions
    expected_actions = set()
    for rid, col in expected:
        act = validate_actions.RULE_ACTIONS.get(rid) or rid
        expected_actions.add((act, col))
    correct_overrides = [o for o in overrides if o in expected_actions]
    override_precision = (len(correct_overrides) / len(overrides)) if overrides else None
    override_rate = len(overrides) / max(1, len(actions))
    return override_rate, override_precision


def main():
    p = argparse.ArgumentParser()
    p.add_argument('data')
    p.add_argument('truth')
    p.add_argument('--bc-model')
    p.add_argument('--config', default='config/eda_rules.yaml')
    p.add_argument('--grid', nargs='*', type=float, default=[0.5,0.6,0.7])
    p.add_argument('--out', default='reports/hybrid_tau.json')
    p.add_argument('--update-config', action='store_true')
    # Perf / wide-dataset options
    p.add_argument('--partial-correlations', action='store_true')
    p.add_argument('--corr-candidate-limit', type=int, default=None)
    p.add_argument('--corr-row-sample', type=int, default=None)
    p.add_argument('--corr-topk', type=int, default=5)
    p.add_argument('--corr-sfs-threshold', type=float, default=None)
    args = p.parse_args()

    cfg = load_cfg(args.config)
    current_tau = cfg.get('hybrid', {}).get('bc_confidence_threshold', 0.6)

    # Compute metadata once
    meta = _compute_meta_once(
        args.data,
        partial_correlations=args.partial_correlations,
        corr_candidate_limit=args.corr_candidate_limit,
        corr_row_sample=args.corr_row_sample,
        corr_topk=args.corr_topk,
        corr_sfs_threshold=args.corr_sfs_threshold,
    )
    expected = validate_actions.load_truth(args.truth)
    # Rule-only once
    rule_engine = ThinkerRuleEngine()
    rule_actions = rule_engine.decide(meta)
    fired_rule = _fired_from_actions(rule_actions)
    m_rule = validate_actions.compute_metrics(fired_rule, expected)

    results = []
    for tau in args.grid:
        planner = HybridPlanner(bc_model_path=args.bc_model, threshold=tau)
        hybrid_actions = planner.decide(meta)
        fired_hybrid = _fired_from_actions(hybrid_actions)
        m_hybrid = validate_actions.compute_metrics(fired_hybrid, expected)
        override_rate, override_precision = _override_stats(hybrid_actions, expected)
        net_rule = m_rule['coverage'] - m_rule['over_fire']
        net_hybrid = m_hybrid['coverage'] - m_hybrid['over_fire']
        metrics = {
            'rule': m_rule,
            'hybrid': m_hybrid,
            'override_rate': override_rate,
            'override_precision': override_precision,
            'net_improvement': net_hybrid - net_rule,
            'bc_model': args.bc_model,
            'tau': tau,
        }
        results.append(metrics)

    # Select best by net_improvement
    best = max(results, key=lambda m: m['net_improvement']) if results else None

    out = {
        'current_tau': current_tau,
        'grid': args.grid,
        'results': results,
        'best_tau': best and best['tau'],
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2), encoding='utf-8')
    print(json.dumps(out, indent=2))

    if args.update_config and best and best['tau'] != current_tau:
        bak = args.config + '.bak'
        Path(bak).write_text(Path(args.config).read_text(encoding='utf-8'), encoding='utf-8')
        cfg.setdefault('hybrid', {})['bc_confidence_threshold'] = best['tau']
        save_cfg(args.config, cfg)
        print(f"Updated config bc_confidence_threshold -> {best['tau']}")

if __name__ == '__main__':
    main()

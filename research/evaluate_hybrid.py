"""Evaluate rule-only vs hybrid planner performance on a dataset.

Outputs JSON metrics including coverage, over_fire, override rate, and override precision.
Assumes a ground-truth YAML with expected actions (same format as validator) and that
hybrid planner uses current config + optional BC model.

Usage:
    python research/evaluate_hybrid.py DATA.csv GROUND_TRUTH.yaml --bc-model path/to/model.joblib \
            --out reports/hybrid_eval.json

Process:
1. Run rule-only pipeline capturing log.
2. Run hybrid pipeline capturing log.
3. Compute validation metrics for both (reuse validate_actions functions).
4. Derive override rate & precision (precision: overrides that are in expected set / total overrides).
5. Emit combined JSON.
"""
from __future__ import annotations

import argparse, json, tempfile, uuid
from pathlib import Path
import pandas as pd
from typing import Dict, Any, Tuple, List, Optional

# Ensure project root is on path when running as a script
import sys as _sys
_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_ROOT))

try:
    from research import validate_actions
except Exception:
    # Allow running as a script directly
    import sys as _sys
    _sys.path.append(str(Path(__file__).resolve().parent))
    import validate_actions  # type: ignore
from planner.hybrid_planner import HybridPlanner
from metadata.metadata_extractor import MetadataExtractor
from thinker.rule_engine import ThinkerRuleEngine
from logs.logger import EDALogger


def _run_rule_pipeline(meta: dict, log_path: Path) -> None:
    engine = ThinkerRuleEngine()
    actions = engine.decide(meta)
    # Use a temp log directory and minimize payload to avoid large files on wide datasets
    tmp_dir = Path(tempfile.gettempdir()) / "autoeda_eval_logs"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    logger = EDALogger(engine.version, log_dir=str(tmp_dir), stream=False, diff_metadata=True, no_after=True)
    step_no = 1
    for act in actions:
        logger.log_step(step_no, meta, act, {}, meta)
        step_no += 1
    logger.save()
    # Move saved file to target path
    latest = sorted(Path(logger.log_dir).glob("*.json"), key=lambda p: p.stat().st_mtime)[-1]
    latest.replace(log_path)

def _run_hybrid_pipeline(
    meta: dict,
    log_path: Path,
    bc_model: Optional[str] = None,
    *,
    threshold: Optional[float] = None,
    advisory_only: bool = False,
    min_margin: Optional[float] = None,
    abstain_window: Optional[tuple[float, float]] = None,
    advisory_agree: Optional[bool] = None,
) -> None:
    """Run the hybrid planner and log its decided actions to log_path.

    We do not execute actions; we log the plan for evaluation.
    """
    planner = HybridPlanner(
        bc_model_path=bc_model,
        threshold=threshold,
        min_margin_override=min_margin,
        abstain_window_override=abstain_window,
        advisory_agreement_override=advisory_agree,
    )
    if advisory_only:
        if 'hybrid' not in planner.cfg:
            planner.cfg['hybrid'] = {}
        adv = planner.cfg['hybrid'].get('advisory', {}) or {}
        adv['log_only'] = True
        planner.cfg['hybrid']['advisory'] = adv
    actions = planner.decide(meta)
    tmp_dir = Path(tempfile.gettempdir()) / "autoeda_eval_logs"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    logger = EDALogger(f"hybrid_{planner.rule_engine.version}", log_dir=str(tmp_dir), stream=False, diff_metadata=True, no_after=True)
    step_no = 1
    for act in actions:
        logger.log_step(step_no, meta, act, {}, meta)
        step_no += 1
    logger.save()
    latest = sorted(Path(logger.log_dir).glob("*.json"), key=lambda p: p.stat().st_mtime)[-1]
    latest.replace(log_path)


def _load_veto_telemetry(log_path: Path) -> Dict[str, Any]:
    data = json.loads(log_path.read_text(encoding="utf-8"))
    applied = 0
    candidate = 0
    reasons: Dict[str, int] = {}
    cand_actions: Dict[str, int] = {}
    for step in data.get("steps", []):
        action = step.get("action", {})
        if action.get("action") == "calibration_info" and isinstance(action.get("veto_telemetry"), dict):
            vt = action["veto_telemetry"]
            try:
                applied += int(vt.get("applied_count", 0))
                candidate += int(vt.get("candidate_count", 0))
                for k, v in (vt.get("reasons", {}) or {}).items():
                    reasons[k] = reasons.get(k, 0) + int(v)
                for k, v in (vt.get("candidate_actions", {}) or {}).items():
                    cand_actions[k] = cand_actions.get(k, 0) + int(v)
            except Exception:
                continue
    return {
        "applied_count": applied,
        "candidate_count": candidate,
        "reasons": reasons,
        "candidate_actions": cand_actions,
    }


def _load_advisory_overrides(log_path: Path) -> Dict[str, List[Tuple[str, str]]]:
    """Extract would-override pairs for BC, GAIL, and hybrid-gated advisory annotations in the log.

    Returns a dict with keys 'bc', 'gail', and 'hybrid' mapping to lists of (action, column).
    """
    data = json.loads(log_path.read_text(encoding="utf-8"))
    out: Dict[str, List[Tuple[str, str]]] = {"bc": [], "gail": [], "hybrid": []}
    for step in data.get("steps", []):
        action = step.get("action", {})
        if action.get("action") == "calibration_info":
            continue
        if action.get("bc_advisory_would_override"):
            a = action.get("bc_advisory_pred_action")
            c = action.get("column")
            if a and c:
                out["bc"].append((a, c))
        if action.get("gail_advisory_would_override"):
            a2 = action.get("gail_advisory_pred_action")
            c2 = action.get("column")
            if a2 and c2:
                out["gail"].append((a2, c2))
        if action.get("hybrid_advisory_would_override"):
            # Use BC pred as the candidate label if present; otherwise fall back to GAIL
            a3 = action.get("bc_advisory_pred_action") or action.get("gail_advisory_pred_action")
            c3 = action.get("column")
            if a3 and c3:
                out["hybrid"].append((a3, c3))
    return out


def _load_overrides(log_path: Path) -> List[Tuple[str, str]]:
    """Extract (action, column) for actual overrides from a hybrid log file."""
    data = json.loads(log_path.read_text(encoding="utf-8"))
    out: List[Tuple[str, str]] = []
    for step in data.get("steps", []):
        action = step.get("action", {})
        if not isinstance(action, dict):
            continue
        if action.get("action") == "calibration_info":
            continue
        src = action.get("source")
        if src in ("bc", "bc+gail"):
            a = action.get("action")
            c = action.get("column")
            if a and c:
                out.append((str(a), str(c)))
    return out


# -------------------- Quick-check utilities ---------------------------------

def _detect_target(df: 'pd.DataFrame', stem: str) -> Tuple[Optional[str], str]:
    """Heuristically pick a target column and task type ('cls' or 'reg')."""
    cols = set(map(str.lower, df.columns))
    candidates = [
        'target', 'label', 'class', 'income', 'survived', 'quality', 'is_spam', 'spam', 'churn', 'y', 'saleprice', 'price'
    ]
    name = None
    for c in candidates:
        if c in cols:
            name = next(col for col in df.columns if col.lower() == c)
            break
    if name is None:
        return None, 'cls'
    y = df[name]
    # classification if few uniques or non-numeric
    task = 'cls'
    try:
        nunq = int(pd.Series(y).nunique())
        if pd.api.types.is_numeric_dtype(y) and nunq > 20:
            task = 'reg'
    except Exception:
        task = 'cls'
    return name, task


def _base_preprocess(df: 'pd.DataFrame', y_col: str) -> Tuple['pd.DataFrame', 'pd.Series']:
    y = df[y_col]
    X = df.drop(columns=[y_col])
    # Basic impute + one-hot
    num_cols = X.select_dtypes(include=['number']).columns
    cat_cols = [c for c in X.columns if c not in num_cols]
    X_num = X[num_cols].fillna(X[num_cols].median()) if len(num_cols) else pd.DataFrame(index=X.index)
    X_cat = X[cat_cols].fillna('NA') if len(cat_cols) else pd.DataFrame(index=X.index)
    X_cat = pd.get_dummies(X_cat, drop_first=False)
    Xp = pd.concat([X_num, X_cat], axis=1)
    return Xp, y


def _apply_single_transform(df: 'pd.DataFrame', action: str, column: str) -> 'pd.DataFrame':
    import numpy as np
    a = action
    c = column
    if c not in df.columns:
        return df
    s = df[c]
    try:
        if a == 'drop_column':
            return df.drop(columns=[c])
        if a in ('impute_missing', 'impute_mode'):
            if pd.api.types.is_numeric_dtype(s):
                return df.assign(**{c: s.fillna(s.median())})
            else:
                mode = s.mode().iloc[0] if not s.mode().empty else 'NA'
                return df.assign(**{c: s.fillna(mode)})
        if a == 'add_indicator':
            return df.assign(**{f"{c}_missing": s.isna().astype(int)})
        if a == 'scale_standard':
            if pd.api.types.is_numeric_dtype(s):
                mu = s.mean(); sd = s.std() or 1.0
                return df.assign(**{c: (s - mu) / sd})
            return df
        if a == 'scale_robust':
            if pd.api.types.is_numeric_dtype(s):
                q1 = s.quantile(0.25); q3 = s.quantile(0.75); iqr = (q3 - q1) or 1.0
                return df.assign(**{c: (s - s.median()) / iqr})
            return df
        if a == 'log_transform':
            if pd.api.types.is_numeric_dtype(s):
                s2 = s.copy()
                s2 = s2 - (s2.min() if s2.min() < 0 else 0)  # shift if negative
                return df.assign(**{c: np.log1p(s2.clip(lower=0))})
            return df
        if a == 'yeo_johnson_transform':
            # heuristic approximation to keep deps light
            if pd.api.types.is_numeric_dtype(s):
                s2 = s.copy()
                return df.assign(**{c: np.sign(s2) * np.log1p(np.abs(s2))})
            return df
        if a == 'remove_outliers':
            if pd.api.types.is_numeric_dtype(s):
                q1 = s.quantile(0.25); q3 = s.quantile(0.75)
                iqr = q3 - q1
                low = q1 - 1.5 * iqr
                high = q3 + 1.5 * iqr
                return df.assign(**{c: s.clip(lower=low, upper=high)})
            return df
        if a == 'encode_one_hot':
            # baseline preprocessing will one-hot everything; this transform is a no-op here
            return df
    except Exception:
        return df
    return df


def _score_pair(X, y, task: str, metric: str) -> float:
    from sklearn.model_selection import train_test_split
    if task == 'cls':
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import accuracy_score, roc_auc_score
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y if len(set(y))>1 else None)
        clf = LogisticRegression(max_iter=500)
        clf.fit(Xtr, ytr)
        if metric == 'auc':
            try:
                proba = clf.predict_proba(Xte)
                if proba.shape[1] == 2:
                    return float(roc_auc_score(yte, proba[:,1]))
                # macro-avg one-vs-rest AUC for multiclass
                from sklearn.metrics import roc_auc_score as auc
                return float(auc(yte, proba, multi_class='ovr', average='macro'))
            except Exception:
                return float(accuracy_score(yte, clf.predict(Xte)))
        return float(accuracy_score(yte, clf.predict(Xte)))
    else:
        from sklearn.ensemble import RandomForestRegressor
        from sklearn.metrics import r2_score
        from sklearn.model_selection import train_test_split
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42)
        rf = RandomForestRegressor(n_estimators=100, random_state=42)
        rf.fit(Xtr, ytr)
        return float(r2_score(yte, rf.predict(Xte)))


def _quick_check_candidates(
    df: 'pd.DataFrame',
    df_path: str,
    adv_pairs: Dict[str, List[Tuple[str, str]]],
    overrides: List[Tuple[str, str]],
    qc_sample: int,
    qc_metric: str,
    qc_delta_min: float,
) -> Dict[str, Any]:
    import random
    from collections import defaultdict
    stem = Path(df_path).stem
    y_col, task = _detect_target(df, stem)
    if not y_col:
        return {"error": "target_not_detected"}
    # Build candidate list preferring hybrid advisory, then BC, then actual overrides
    cand = (adv_pairs.get('hybrid') or adv_pairs.get('bc') or [])
    if not cand:
        cand = overrides
    random.seed(42)
    random.shuffle(cand)
    cand = cand[: max(0, int(qc_sample))]
    if not cand:
        return {"metric": qc_metric, "delta_min": qc_delta_min, "samples": 0}
    # Base preprocess once
    X_base, y = _base_preprocess(df, y_col)
    base_score = _score_pair(X_base, y, task, qc_metric)
    per_action = defaultdict(lambda: {"count": 0, "promotion_safe": 0, "avg_delta": 0.0})
    details = []
    for act, col in cand:
        act_base = validate_actions.canonical_action(act, loose=True)
        df2 = _apply_single_transform(df.copy(), act_base if '::' not in act_base else act_base.split('::',1)[0], col)
        X2, y2 = _base_preprocess(df2, y_col)
        try:
            sc = _score_pair(X2, y2, task, qc_metric)
        except Exception:
            sc = base_score
        delta = float(sc - base_score)
        pa = per_action[act_base]
        pa["count"] += 1
        pa["avg_delta"] = ((pa["avg_delta"] * (pa["count"] - 1)) + delta) / pa["count"]
        if delta >= qc_delta_min:
            pa["promotion_safe"] += 1
        details.append({"action": act_base, "column": col, "delta": delta, "promotion_safe": bool(delta >= qc_delta_min)})
    # Finalize rates
    for a, d in per_action.items():
        c = float(d["count"]) or 1.0
        d["promotion_safe_rate"] = float(d["promotion_safe"]) / c
    return {
        "metric": qc_metric,
        "delta_min": qc_delta_min,
        "samples": len(cand),
        "base_score": base_score,
        "per_action": dict(per_action),
        "details": details,
    }


def evaluate(
    df_path: str,
    truth_path: str,
    bc_model: Optional[str],
    *,
    threshold_override: Optional[float] = None,
    advisory_only: bool = False,
    min_margin: Optional[float] = None,
    abstain_window: Optional[tuple[float, float]] = None,
    advisory_agree: Optional[bool] = None,
    # sparse correlation knobs (applied when computing metadata)
    partial_correlations: Optional[bool] = None,
    corr_candidate_limit: Optional[int] = None,
    corr_row_sample: Optional[int] = None,
    corr_topk: int = 5,
    corr_sfs_threshold: Optional[float] = None,
    # downstream quick-check options
    quick_check: bool = False,
    qc_sample: int = 20,
    qc_metric: str = "accuracy",
    qc_delta_min: float = 0.01,
) -> Dict[str, Any]:
    import pandas as pd
    # Load once; compute metadata once with fast/sparse correlations if wide
    encodings = [None, 'utf-8', 'utf-8-sig', 'latin1']
    last_err: Optional[Exception] = None
    for enc in encodings:
        try:
            df = pd.read_csv(df_path, low_memory=False, encoding=enc) if enc else pd.read_csv(df_path, low_memory=False)
            break
        except UnicodeDecodeError as e:
            last_err = e
            continue
    else:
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
    tmp = Path(tempfile.gettempdir())
    run_id = uuid.uuid4().hex[:8]
    rule_log = tmp / f"rule_{run_id}.json"
    hybrid_log = tmp / f"hybrid_{run_id}.json"
    _run_rule_pipeline(meta, rule_log)
    _run_hybrid_pipeline(
        meta,
        hybrid_log,
        bc_model,
        threshold=threshold_override,
        advisory_only=advisory_only,
        min_margin=min_margin,
        abstain_window=abstain_window,
        advisory_agree=advisory_agree,
    )

    # Metrics
    fired_rule = validate_actions.load_log(str(rule_log))
    fired_hybrid = validate_actions.load_log(str(hybrid_log))
    expected = validate_actions.load_truth(truth_path)

    m_rule = validate_actions.compute_metrics(fired_rule, expected)
    m_hybrid = validate_actions.compute_metrics(fired_hybrid, expected)
    # Also compute benign-extras filtered metrics for interpretability on wide datasets
    m_rule_filtered = validate_actions.compute_metrics_filtered(fired_rule, expected)
    m_hybrid_filtered = validate_actions.compute_metrics_filtered(fired_hybrid, expected)

    # Override stats
    overrides = _load_overrides(hybrid_log)
    veto = _load_veto_telemetry(hybrid_log)
    # Harmonize both overrides and expected to canonical forms for fair precision calc
    expected_actions = {
        (
            validate_actions.canonical_action(validate_actions.RULE_ACTIONS.get(rid) or rid, loose=True),
            validate_actions.normalize_name(col),
        )
        for rid, col in expected
    }
    overrides_norm = [
        (
            validate_actions.canonical_action(a, loose=True),
            validate_actions.normalize_name(c),
        )
        for a, c in overrides
    ]
    correct_overrides = [o for o in overrides_norm if o in expected_actions]
    override_precision = (len(correct_overrides) / len(overrides)) if overrides else None
    override_rate = len(overrides) / max(1, len(fired_hybrid))

    # Advisory metrics (if planner ran in log-only mode and annotated advisory fields)
    advisory_overrides = _load_advisory_overrides(hybrid_log)
    def _score_adv(pairs: List[Tuple[str, str]]):
        if not pairs:
            return None, 0.0
        correct = [o for o in pairs if (
            validate_actions.canonical_action(o[0], loose=True), validate_actions.normalize_name(o[1])
        ) in expected_actions]
        prec = (len(correct) / len(pairs)) if pairs else None
        rate = (len(pairs) / max(1, len(fired_hybrid))) if pairs else 0.0
        return prec, rate
    adv_bc_prec, adv_bc_rate = _score_adv(advisory_overrides.get("bc", []))
    adv_gail_prec, adv_gail_rate = _score_adv(advisory_overrides.get("gail", []))
    adv_hybrid_prec, adv_hybrid_rate = _score_adv(advisory_overrides.get("hybrid", []))

    # Per-action advisory precision breakdown (counts and precision) for diagnostics
    def _per_action(pairs: List[Tuple[str, str]]):
        stats: Dict[str, Dict[str, float]] = {}
        for a, c in pairs:
            ca = validate_actions.canonical_action(a, loose=True)
            key = ca
            d = stats.setdefault(key, {"count": 0.0, "correct": 0.0})
            d["count"] += 1.0
            if (ca, validate_actions.normalize_name(c)) in expected_actions:
                d["correct"] += 1.0
        # compute precision
        for k, v in stats.items():
            v["precision"] = (v["correct"] / v["count"]) if v["count"] else -1.0  # -1.0 indicates undefined
        return stats

    adv_breakdown_actions = {
        "bc": _per_action(advisory_overrides.get("bc", [])),
        "gail": _per_action(advisory_overrides.get("gail", [])),
        "hybrid": _per_action(advisory_overrides.get("hybrid", [])),
    }

    net_rule = m_rule["coverage"] - m_rule["over_fire"]
    net_hybrid = m_hybrid["coverage"] - m_hybrid["over_fire"]
    net_rule_filtered = m_rule_filtered["coverage"] - m_rule_filtered["over_fire"]
    net_hybrid_filtered = m_hybrid_filtered["coverage"] - m_hybrid_filtered["over_fire"]

    result = {
        "rule": m_rule,
        "hybrid": m_hybrid,
        "override_rate": override_rate,
        "override_precision": override_precision,
        "net_improvement": net_hybrid - net_rule,
        "rule_filtered": m_rule_filtered,
        "hybrid_filtered": m_hybrid_filtered,
        "net_improvement_filtered": net_hybrid_filtered - net_rule_filtered,
        "run_id": run_id,
        "bc_model": bc_model,
        "advisory_only": bool(advisory_only),
        "veto_telemetry": veto,
        # Prefer hybrid-gated metrics when available, otherwise fall back to BC then GAIL
        "advisory_override_rate": (adv_hybrid_rate if adv_hybrid_prec is not None else (adv_bc_rate if adv_bc_prec is not None else adv_gail_rate)),
        "advisory_override_precision": (adv_hybrid_prec if adv_hybrid_prec is not None else (adv_bc_prec if adv_bc_prec is not None else adv_gail_prec)),
        "advisory_breakdown": {
            "bc": {"rate": adv_bc_rate, "precision": adv_bc_prec},
            "gail": {"rate": adv_gail_rate, "precision": adv_gail_prec},
            "hybrid": {"rate": adv_hybrid_rate, "precision": adv_hybrid_prec},
        },
        "advisory_per_action": adv_breakdown_actions,
    }

    # Optional downstream quick-check on advisory/override candidates
    if quick_check:
        try:
            qc = _quick_check_candidates(df, df_path, advisory_overrides, overrides, qc_sample, qc_metric, qc_delta_min)
            result["quick_check"] = qc
        except Exception as e:  # remain robust in evaluation
            result["quick_check_error"] = str(e)

    return result


def main() -> None:  # pragma: no cover
    import argparse
    ap = argparse.ArgumentParser(description="Evaluate rule-only vs hybrid planner on a dataset")
    ap.add_argument("data", help="Input CSV path")
    ap.add_argument("truth", help="Ground-truth YAML path")
    ap.add_argument("--bc-model", dest="bc_model", default=None, help="Path to BC model (joblib)")
    ap.add_argument("--threshold", dest="threshold", type=float, default=None, help="Global threshold override for BC")
    ap.add_argument("--advisory-only", action="store_true", help="Do not override; log advisory fields only")
    ap.add_argument("--min-margin", type=float, default=None, help="Minimum top-2 margin for overrides/advisory")
    ap.add_argument("--abstain-window", nargs=2, type=float, default=None, help="(lo hi) abstain probability window")
    ap.add_argument("--advisory-agree", dest="adv_agree", action="store_true", help="Require BC+GAIL agreement for advisory")
    ap.add_argument("--no-advisory-agree", dest="adv_agree", action="store_false")
    ap.set_defaults(adv_agree=None)
    ap.add_argument("--out", default="reports/hybrid_eval.json", help="Output JSON path")
    # sparse correlation knobs
    ap.add_argument("--partial-correlations", action="store_true", help="Enable sparse/partial correlations on wide datasets")
    ap.add_argument("--corr-candidate-limit", type=int, default=None)
    ap.add_argument("--corr-row-sample", type=int, default=None)
    ap.add_argument("--corr-topk", type=int, default=5)
    ap.add_argument("--corr-sfs-threshold", type=float, default=None)
    # quick-check flags
    ap.add_argument("--quick-check", action="store_true", help="Run downstream quick-check scoring")
    ap.add_argument("--qc-sample", type=int, default=20, help="Max candidates to score per dataset")
    ap.add_argument("--qc-metric", choices=["accuracy", "auc"], default="accuracy")
    ap.add_argument("--qc-delta-min", type=float, default=0.01)
    args = ap.parse_args()

    abst: Optional[tuple[float, float]] = None
    if isinstance(args.abstain_window, list) and len(args.abstain_window) == 2:
        lo, hi = float(args.abstain_window[0]), float(args.abstain_window[1])
        if lo < hi:
            abst = (lo, hi)

    metrics = evaluate(
        args.data,
        args.truth,
        args.bc_model,
        threshold_override=args.threshold,
        advisory_only=args.advisory_only,
        min_margin=args.min_margin,
        abstain_window=abst,
        advisory_agree=args.adv_agree,
        partial_correlations=args.partial_correlations,
        corr_candidate_limit=args.corr_candidate_limit,
        corr_row_sample=args.corr_row_sample,
        corr_topk=args.corr_topk,
        corr_sfs_threshold=args.corr_sfs_threshold,
        quick_check=args.quick_check,
        qc_sample=args.qc_sample,
        qc_metric=args.qc_metric,
        qc_delta_min=args.qc_delta_min,
    )
    outp = Path(args.out)
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":  # pragma: no cover
    main()

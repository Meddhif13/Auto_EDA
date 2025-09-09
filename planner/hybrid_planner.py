"""Hybrid planner combining rule engine with behaviour cloning (Milestone 2).

Decision cascade:
1. Generate baseline rule actions (ThinkerRuleEngine.decide).
2. For each candidate column metadata, compute BC model action probabilities.
3. Override a rule-proposed action for a column if the BC model predicts an *alternative* action
   with probability >= threshold and the prediction targets the same column.
4. Attach metadata: source (rule|bc), confidence (probability), and original_action (if overridden).

Design notes:
- Non column-specific pseudo actions (e.g., calibration_info) are passed through untouched.
- We favour precision: overrides only occur when model is confident; else keep rule action.
- Current implementation evaluates BC per column independently (same as BC pipeline) without
  sequence effects; later RL layer can slot in similarly.

Label remap note:
Some light-weight behaviour cloning payloads may ignore the specific column component of a
class label when producing argmax indices (e.g. predicting ``drop_column::id`` while we are
evaluating column ``y``). To avoid losing a confident per-column signal we attempt a *remap*:
if the predicted label's action part (``drop_column``) also exists for the current column
(``drop_column::y`` present in the model's class list) we treat it as a valid prediction for
that column. This keeps the planner robust to class representation drift without silently
overriding with actions that have no per-column analogue.
"""
from __future__ import annotations

from pathlib import Path
import os
from typing import Any, Dict, List, Optional, Callable
import hashlib
import json as _json

import joblib
try:  # optional sklearn import for type hints / calibrated classifier detection
    from sklearn.calibration import CalibratedClassifierCV  # type: ignore
except Exception:  # pragma: no cover - sklearn already a dep but stay defensive
    CalibratedClassifierCV = object  # type: ignore
import pandas as pd
import yaml

from thinker.rule_engine import ThinkerRuleEngine
from metadata.metadata_extractor import MetadataExtractor
from learning.dataset import max_correlation  # reuse helper
try:  # Optional imitation policy (simple) for advisory
    from learning.imitation.policy import SimplePolicy  # type: ignore
except Exception:  # pragma: no cover
    SimplePolicy = None  # type: ignore
try:  # Optional GAIL policy
    from learning.imitation.gail import load_policy as load_gail_policy  # type: ignore
    from learning.imitation.gail import _load_feature_list as gail_feature_list  # type: ignore
    from learning.imitation.gail import policy_predict as gail_predict  # type: ignore
except Exception:  # pragma: no cover
    load_gail_policy = None  # type: ignore
    gail_feature_list = None  # type: ignore
    gail_predict = None  # type: ignore


def _feature_row(meta: dict, column: str, cfg: dict) -> dict:
    """Build a feature row that matches the BC training schema (learning/train_bc.py).

        Training NUMERIC_FEATURES (v2 excerpt used at inference):
            - missing_frac, n_unique, is_constant, skew, kurtosis, max_corr,
                pct_numeric_values, length_mean, global_n_rows, global_n_cols
    Training CAT_FEATURES:
      - semantic_type, dtype, source
    """
    col_meta = meta["columns"][column]
    # Map missing_pct (0..100 or 0..1) to missing_frac in [0,1]
    mp = col_meta.get("missing_pct", 0.0)
    try:
        mp_f = float(mp)
        missing_frac = mp_f / 100.0 if mp_f > 1.0 else mp_f
    except Exception:
        missing_frac = 0.0
    n_unique = col_meta.get("n_unique") or 0
    skew = col_meta.get("skew") or 0.0
    kurtosis = col_meta.get("kurtosis") or 0.0
    length_mean = col_meta.get("length_mean") or 0.0
    dtype = col_meta.get("dtype") or "unknown"
    semantic_type = col_meta.get("semantic_type") or _infer_semantic(dtype)
    # Simple numeric type heuristic
    dlow = str(dtype).lower()
    pct_numeric_values = 1.0 if any(k in dlow for k in ("int", "float", "double", "decimal")) else 0.0
    is_constant = 1 if (isinstance(n_unique, (int, float)) and int(n_unique) == 1) else 0
    global_n_rows = meta.get("num_rows") or 0
    global_n_cols = meta.get("num_columns") or 0
    # Note: We keep this compact feature set at inference; any additional v2 fields
    # absent here are filled to 0 by reindexing against the stored feature list.
    return {
        "missing_frac": float(missing_frac),
        "n_unique": int(n_unique) if n_unique is not None else 0,
        "is_constant": int(is_constant),
        "skew": float(skew),
        "kurtosis": float(kurtosis),
    "pct_numeric_values": float(pct_numeric_values),
        "length_mean": float(length_mean),
        "global_n_rows": int(global_n_rows),
        "global_n_cols": int(global_n_cols),
        "semantic_type": str(semantic_type),
        "dtype": str(dtype),
        "source": "inference",
    }


def _infer_semantic(dtype: str | None) -> str:
    if not dtype:
        return "unknown"
    d = str(dtype).lower()
    if any(k in d for k in ("float", "int", "double", "decimal")):
        return "numeric"
    if "bool" in d:
        return "bool"
    if any(k in d for k in ("date", "time")):
        return "date"
    return "categorical"


class HybridPlanner:
    def __init__(
        self,
        config_path: str = "config/eda_rules.yaml",
        bc_model_path: Optional[str] = None,
        threshold: Optional[float] = None,
        min_margin_override: Optional[float] = None,
        abstain_window_override: Optional[tuple[float, float]] = None,
        advisory_agreement_override: Optional[bool] = None,
    ) -> None:
        with open(config_path, "r", encoding="utf-8") as f:
            self.cfg = yaml.safe_load(f)
        hybrid_cfg = self.cfg.get("hybrid", {})
        self.enabled = bool(hybrid_cfg.get("enabled", True))
        self.threshold = threshold if threshold is not None else float(hybrid_cfg.get("bc_confidence_threshold", 0.6))
        # Optional per-action thresholds (action name -> threshold). Falls back to self.threshold.
        self.action_thresholds = dict((hybrid_cfg.get("action_thresholds") or {}))
        self.model_path = bc_model_path or hybrid_cfg.get("bc_model_path")
        # New: enable projecting base-action labels (e.g., 'drop_column') to current column
        # when model does not emit column-specific class names. Default off for safety.
        self.base_action_fallback = bool((hybrid_cfg.get("label_fallback") or {}).get("project_base_action_to_current_column", False))
        # Gating & safety knobs
        gating_cfg = (hybrid_cfg.get("gating") or {})
        self.require_agreement = bool(gating_cfg.get("require_agreement", False))
        # New: advisory-specific agreement flag. When False, hybrid advisory uses BC-only
        # gating (threshold/margin/abstain/whitelist) and does not require GAIL agreement.
        # This does NOT affect real overrides which still use require_agreement.
        self.advisory_require_agreement = bool(gating_cfg.get("advisory_require_agreement", False))
        if advisory_agreement_override is not None:
            self.advisory_require_agreement = bool(advisory_agreement_override)
        self.min_margin = float(gating_cfg.get("min_margin", 0.0))
        if min_margin_override is not None:
            try:
                self.min_margin = float(min_margin_override)
            except Exception:
                pass
        abst = gating_cfg.get("abstain_window", None)
        self.abstain_window = None
        if abstain_window_override is not None and isinstance(abstain_window_override, tuple) and len(abstain_window_override) == 2:
            try:
                lo, hi = float(abstain_window_override[0]), float(abstain_window_override[1])
                if lo < hi:
                    self.abstain_window = (lo, hi)
            except Exception:
                self.abstain_window = None
        elif isinstance(abst, (list, tuple)) and len(abst) == 2:
            try:
                lo, hi = float(abst[0]), float(abst[1])
                if lo < hi:
                    self.abstain_window = (lo, hi)
            except Exception:
                self.abstain_window = None
        self.safe_action_whitelist = set(map(str, (gating_cfg.get("safe_action_whitelist") or [])))
        # Whitelist enforcement is opt-in to avoid breaking legacy expectations
        self.enforce_whitelist = bool(gating_cfg.get("enforce_safe_whitelist", False))
        self.risky_action_blacklist = set(map(str, (gating_cfg.get("risky_action_blacklist") or [])))
        # Optional transform promotion validation: for risky transforms, require downstream validation
        self.transform_require_validation = bool(gating_cfg.get("transform_require_validation", False))
        try:
            self.transform_delta_min = float(gating_cfg.get("transform_delta_min", 0.01))
        except Exception:
            self.transform_delta_min = 0.01
        # Define the set of transforms that need validation when the flag is enabled
        self._transform_actions = {"log_transform", "yeo_johnson_transform", "remove_outliers"}
        # Veto/no-op support: allow skipping specific rule actions when models jointly disagree with high confidence
        veto_cfg = (gating_cfg.get("veto") or {})
        # Veto requires explicit opt-in via env to avoid surprising skips in default runs/tests
        self.veto_enabled = bool(veto_cfg.get("enabled", False)) and (str(os.environ.get("AUTOEDA_ENABLE_VETO", "0")) == "1")
        self.veto_actions = set(map(str, (veto_cfg.get("actions") or [])))
        self.veto_require_agreement = bool(veto_cfg.get("require_agreement", True))
        self.veto_min_margin = float(veto_cfg.get("min_margin", gating_cfg.get("min_margin", 0.0)))
        # Use same thresholds by default; optional explicit overrides could be added later
        self.veto_use_same_thresholds = bool(veto_cfg.get("use_same_thresholds", True))
        # Optional per-action veto thresholds (BC side). If present and veto_use_same_thresholds is False,
        # these take precedence for veto decisions.
        self.veto_action_thresholds = dict((veto_cfg.get("action_thresholds") or {}))
        # Separate thresholds for GAIL if provided; otherwise leave empty so we fall back to gail_global_threshold.
        # Previous behavior reused BC action thresholds, which are often too strict for GAIL confidences.
        self.gail_action_thresholds = dict((hybrid_cfg.get("gail_action_thresholds") or {}))
        self.gail_global_threshold = float(((hybrid_cfg.get("imitation") or {}).get("gail_confidence_threshold", self.threshold)))
        # When an explicit threshold is provided via constructor (e.g., sweeps), force using
        # the global threshold for all actions, ignoring per-action overrides. This makes
        # evaluation sweeps effective even when config defines action_thresholds.
        self._force_global_threshold = threshold is not None
        self.rule_engine = ThinkerRuleEngine(config_path)
        self.model_payload = None
        self._probability_mapper = None
        # Optional imitation policy
        self.imitation_policy = None
        self.gail_policy = None
        self.gail_feat_cols = None
        self.gail_actions = None
        self.gail_dir = None
        # Telemetry: track veto candidates and applied decisions
        self._veto_events = []
        self._veto_applied_count = 0
        if self.enabled and self.model_path and Path(self.model_path).exists():
            try:
                self.model_payload = joblib.load(self.model_path)
                # Detect embedded calibration metadata and prepare mapper if present.
                if self.model_payload and self.model_payload.get("calibration"):
                    self._init_calibration_mapper()
            except Exception:
                self.model_payload = None
        # Load imitation policy if configured
        try:
            imitation_cfg = (self.cfg.get("hybrid") or {}).get("imitation", {})
            imitation_path = imitation_cfg.get("policy_path") or (self.cfg.get("hybrid") or {}).get("imitation_policy_path")
            if imitation_path and SimplePolicy:
                ip = Path(str(imitation_path))
                if ip.exists():
                    self.imitation_policy = SimplePolicy.load(str(ip))  # type: ignore[attr-defined]
            # Load GAIL model dir if provided
            gail_dir = imitation_cfg.get("gail_model_dir") or imitation_cfg.get("gail_dir") or (self.cfg.get("hybrid") or {}).get("gail_model_dir")
            if gail_dir and load_gail_policy and gail_feature_list:
                p = Path(str(gail_dir))
                if p.exists():
                    try:
                        policy, actions = load_gail_policy(str(p))  # type: ignore[misc]
                        self.gail_policy = policy
                        self.gail_actions = actions
                        self.gail_feat_cols = gail_feature_list()  # type: ignore[misc]
                        self.gail_dir = str(p)
                    except Exception:
                        self.gail_policy = None
        except Exception:
            self.imitation_policy = None

    def _predict_actions(self, meta: dict) -> Dict[str, Dict[str, Any]]:
        if not self.model_payload:
            return {}
        model = self.model_payload["model"]
        feat_cols = self.model_payload.get("columns") or self.model_payload.get("features") or []
        feature_rows = []
        columns = list(meta["columns"].keys())
        for col in columns:
            feature_rows.append(_feature_row(meta, col, self.cfg))
        feats_df = pd.DataFrame(feature_rows)
        # One-hot categorical features to match training: semantic_type, dtype, source
        feats_df = pd.get_dummies(feats_df, columns=["semantic_type", "dtype", "source"], drop_first=False)
        X = feats_df.reindex(columns=feat_cols, fill_value=0)
        # Predict probabilities (can be list-of-lists or numpy array)
        try:
            raw_proba = model.predict_proba(X)
        except Exception:
            return {}
        # Apply probability calibration if a mapper is present (Milestone 2 completion).
        if self._probability_mapper:
            try:
                proba = self._probability_mapper(raw_proba)
            except Exception:
                proba = raw_proba
        else:
            proba = raw_proba
        # Resolve classes attribute (support sklearn style classes_ or custom payload)
        classes = getattr(model, "classes_", getattr(model, "classes", None))
        if classes is None:
            return {}
        results: Dict[str, Dict[str, Any]] = {}
        for i, col in enumerate(columns):
            if i >= len(proba):
                break
            probs = proba[i]
            try:
                import numpy as np
                probs_arr = np.asarray(probs, dtype=float)
                # compute top-2 for margin
                if probs_arr.ndim == 1 and probs_arr.size >= 2:
                    top2 = probs_arr.argsort()[-2:]
                    best_idx = int(top2[-1])
                    second_idx = int(top2[-2])
                    best_prob = float(probs_arr[best_idx])
                    second_prob = float(probs_arr[second_idx])
                else:
                    best_idx = int(probs_arr.argmax())
                    best_prob = float(probs_arr[best_idx])
                    second_prob = 0.0
            except Exception:
                best_idx = max(range(len(probs)), key=lambda j: probs[j])
                best_prob = float(probs[best_idx])
                second_prob = 0.0
            try:
                label = classes[best_idx]
            except Exception:
                continue
            # Base-action compatibility mapping:
            # Some models emit base action labels without a column suffix (e.g., 'drop_column').
            # When no '::' is present, project the prediction to the current column by
            # constructing 'action::current_col' on the fly. This enables overrides with
            # base-action models while we migrate to column-specific label encodings.
            if "::" not in label:
                action_name = str(label)
                # Only treat as valid if this action exists in the model's label space
                # (guards against unknown tokens). We don't require the column-specific
                # variant to exist in classes for base-action models.
                if self.base_action_fallback and action_name in set(map(str, classes)):
                    results[col] = {"pred_action": action_name, "prob": best_prob, "second_prob": second_prob, "margin": float(max(0.0, best_prob - second_prob))}
                continue
            action_name, target_col = label.split("::", 1)
            if target_col != col:
                alt_label = f"{action_name}::{col}"
                # If the analogue class doesn't exist, optionally project to current column when fallback enabled
                if alt_label not in classes:
                    if self.base_action_fallback:
                        results[col] = {"pred_action": action_name, "prob": best_prob, "second_prob": second_prob, "margin": float(max(0.0, best_prob - second_prob))}
                    # else skip this prediction for this column
                    continue
            results[col] = {"pred_action": action_name, "prob": best_prob, "second_prob": second_prob, "margin": float(max(0.0, best_prob - second_prob))}
        return results

    def _predict_actions_imitation(self, meta: dict) -> Dict[str, Dict[str, Any]]:
        """Predict per-column actions using an imitation policy, if loaded.

        Supports:
        - SimplePolicy: minimal state of {semantic_type, is_constant}.
        - GAIL policy: dense feature vector aligned with feature_schema v2 via gail utilities.
        """
        if not self.imitation_policy and not self.gail_policy:
            return {}
        results: Dict[str, Dict[str, Any]] = {}
        cols = list(meta.get("columns", {}).keys())
        dataset_id = meta.get("dataset_id") or meta.get("name") or "unknown"
        for col in cols:
            cmeta = meta["columns"].get(col, {})
            dtype = cmeta.get("dtype") or "unknown"
            semantic = cmeta.get("semantic_type") or _infer_semantic(dtype)
            n_unique = cmeta.get("n_unique") or 0
            is_const = int(isinstance(n_unique, (int, float)) and int(n_unique) == 1)
            if self.gail_policy and self.gail_feat_cols and gail_predict:
                # Build richer state dict where possible; fall back to zeros for unknowns
                mp = cmeta.get("missing_pct", 0.0)
                try:
                    mp_f = float(mp); missing_frac = mp_f / 100.0 if mp_f > 1.0 else mp_f
                except Exception:
                    missing_frac = 0.0
                state = {
                    "missing_frac": float(missing_frac),
                    "n_unique": int(n_unique) if n_unique is not None else 0,
                    "is_constant": int(is_const),
                    "skew": float(cmeta.get("skew") or 0.0),
                    "kurtosis": float(cmeta.get("kurtosis") or 0.0),
                    "max_corr": 0.0,  # could compute from correlation_matrix if available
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
                    "source": "planner",
                    # name flags default 0 here
                    "is_id": 0, "is_date": 0, "is_timestamp": 0, "is_code": 0, "is_flag": 0, "is_age": 0, "is_numeric_string": 0, "is_boolean_flag": 0,
                    # ranks/ratios left 0 by default
                }
                try:
                    act, prob = gail_predict(self.gail_policy, self.gail_feat_cols, self.gail_actions or [], state, dataset_id=str(dataset_id), column_name=str(col))  # type: ignore[arg-type]
                    results[col] = {"pred_action": act, "prob": float(prob), "second_prob": None, "margin": None}
                except Exception:
                    pass
            elif self.imitation_policy:
                state2 = {"semantic_type": semantic, "is_constant": is_const}
                try:
                    act, prob = self.imitation_policy.predict(state2)  # type: ignore[operator]
                    results[col] = {"pred_action": act, "prob": float(prob)}
                except Exception:
                    continue
        return results

    def decide(self, metadata: dict) -> List[Dict[str, Any]]:
        # Start with rule engine decisions
        rule_actions = self.rule_engine.decide(metadata)
        # Advisory-only mode: if hybrid disabled but model present and config sets advisory logging, attach hypothetical predictions.
        advisory_cfg = (self.cfg.get("hybrid") or {}).get("advisory", {})
        advisory_enabled = bool(advisory_cfg.get("log_only", False))
        if advisory_enabled and (self.model_payload or self.imitation_policy or self.gail_policy):
            preds_bc = self._predict_actions(metadata) if self.model_payload else {}
            # Compute imitation/GAIL predictions when either SimplePolicy or GAIL policy is available
            preds_il = self._predict_actions_imitation(metadata) if (self.imitation_policy or self.gail_policy) else {}
            def _in_abstain(p: Optional[float]) -> bool:
                if p is None or not self.abstain_window:
                    return False
                lo, hi = self.abstain_window
                return (p > lo) and (p < hi)
            annotated: List[Dict[str, Any]] = []
            for action in rule_actions:
                if action.get("action") == "calibration_info":
                    annotated.append(action)
                    continue
                col = action.get("column")
                a = dict(action)
                a.setdefault("source", "rule")
                a.setdefault("confidence", None)
                if col in preds_bc:
                    pinfo = preds_bc[col]
                    thr_bc = float(self.threshold if getattr(self, "_force_global_threshold", False) else self.action_thresholds.get(str(pinfo["pred_action"]), self.threshold))
                    a["bc_advisory_pred_action"] = pinfo["pred_action"]
                    a["bc_advisory_prob"] = pinfo["prob"]
                    a["bc_advisory_would_override"] = (pinfo["pred_action"] != action.get("action") and pinfo["prob"] >= thr_bc)
                if col in preds_il:
                    pinfo2 = preds_il[col]
                    thr_il = float(self.gail_action_thresholds.get(str(pinfo2["pred_action"]), self.gail_global_threshold))
                    a["gail_advisory_pred_action"] = pinfo2["pred_action"]
                    a["gail_advisory_prob"] = pinfo2["prob"]
                    # Mirror the BC advisory flag for GAIL predictions
                    a["gail_advisory_would_override"] = (pinfo2["pred_action"] != action.get("action") and pinfo2["prob"] >= thr_il)
                # Mark when transform promotion validation would be required
                cand_name = str(a.get("bc_advisory_pred_action") or "")
                if self.transform_require_validation and cand_name in self._transform_actions:
                    a["promotion_required"] = True
                # Hybrid advisory using gating logic (agreement/margin/abstain/whitelist)
                col_key = str(col) if col is not None else ""
                bc_info = preds_bc.get(col_key)
                il_info = preds_il.get(col_key)
                hw = False
                hreason = None
                if self.advisory_require_agreement:
                    # Require both BC and GAIL to agree
                    if not bc_info or not il_info:
                        hreason = "no_agreement_missing_pred"
                    elif str(bc_info.get("pred_action")) != str(il_info.get("pred_action")):
                        hreason = "no_agreement_action_mismatch"
                    else:
                        cand = str(bc_info.get("pred_action"))
                        if cand == str(action.get("action")):
                            hreason = "same_as_rule"
                        else:
                            thr_bc = float(self.threshold if getattr(self, "_force_global_threshold", False) else self.action_thresholds.get(cand, self.threshold))
                            thr_il = float(self.gail_action_thresholds.get(cand, self.gail_global_threshold))
                            bcp = float(bc_info.get("prob", 0.0))
                            ilp = float(il_info.get("prob", 0.0))
                            if bcp < thr_bc or ilp < thr_il:
                                hreason = "below_threshold"
                            elif _in_abstain(bcp) or _in_abstain(ilp):
                                hreason = "abstain_window"
                            elif self.min_margin and float(bc_info.get("margin", 0.0) or 0.0) < self.min_margin:
                                hreason = "low_margin"
                            elif self.enforce_whitelist and self.safe_action_whitelist and cand not in self.safe_action_whitelist:
                                hreason = "not_whitelisted"
                            elif self.risky_action_blacklist and cand in self.risky_action_blacklist:
                                hreason = "blacklisted"
                            else:
                                hw = True
                else:
                    # BC-only gated advisory path: apply thresholds/margin/abstain/whitelist with BC prediction only
                    if not bc_info:
                        hreason = "no_bc_pred"
                    else:
                        cand = str(bc_info.get("pred_action"))
                        if cand == str(action.get("action")):
                            hreason = "same_as_rule"
                        else:
                            thr_bc = float(self.threshold if getattr(self, "_force_global_threshold", False) else self.action_thresholds.get(cand, self.threshold))
                            bcp = float(bc_info.get("prob", 0.0))
                            if bcp < thr_bc:
                                hreason = "below_threshold"
                            elif _in_abstain(bcp):
                                hreason = "abstain_window"
                            elif self.min_margin and float(bc_info.get("margin", 0.0) or 0.0) < self.min_margin:
                                hreason = "low_margin"
                            elif self.enforce_whitelist and self.safe_action_whitelist and cand not in self.safe_action_whitelist:
                                hreason = "not_whitelisted"
                            elif self.risky_action_blacklist and cand in self.risky_action_blacklist:
                                hreason = "blacklisted"
                            else:
                                hw = True
                a["hybrid_advisory_would_override"] = hw
                if hreason:
                    a["hybrid_advisory_block_reason"] = hreason
                annotated.append(a)
            # Append veto telemetry as a pseudo-action for downstream consumers
            if self._veto_events:
                reasons: Dict[str, int] = {}
                cand_actions: Dict[str, int] = {}
                for ev in self._veto_events:
                    r = str(ev.get("reason")) if ev.get("reason") else "applied"
                    reasons[r] = reasons.get(r, 0) + 1
                    ca = str(ev.get("candidate_action") or "")
                    if ca:
                        cand_actions[ca] = cand_actions.get(ca, 0) + 1
                annotated.append({
                    "action": "calibration_info",
                    "veto_telemetry": {
                        "applied_count": int(self._veto_applied_count),
                        "candidate_count": int(len(self._veto_events)),
                        "reasons": reasons,
                        "candidate_actions": cand_actions,
                    },
                })
            return annotated
        # If hybrid is disabled entirely, or neither BC nor imitation/GAIL policy is available,
        # fall back to rule-only annotations. Previously we required a BC model specifically,
        # which prevented veto telemetry and imitation advisory from running when only GAIL
        # was configured. Now we proceed when at least one predictive source exists.
        if (not self.enabled) or (not self.model_payload and not self.imitation_policy and not self.gail_policy):
            # Annotate source=rule for consistency
            annotated = []
            for a in rule_actions:
                if a.get("action") == "calibration_info":
                    annotated.append(a)
                else:
                    a = dict(a)
                    a.setdefault("source", "rule")
                    a.setdefault("confidence", None)
                    annotated.append(a)
            return annotated
        preds = self._predict_actions(metadata)
        preds_il = self._predict_actions_imitation(metadata)
        def _in_abstain(p: Optional[float]) -> bool:
            if p is None or not self.abstain_window:
                return False
            lo, hi = self.abstain_window
            return (p > lo) and (p < hi)
        final: List[Dict[str, Any]] = []
        for action in rule_actions:
            if action.get("action") == "calibration_info":
                final.append(action)
                continue
            col = action.get("column")
            col_key2 = str(col) if col is not None else ""
            bc_info = preds.get(col_key2)
            il_info = preds_il.get(col_key2)
            # Ensure string keys when looking up predictions
            if col is None:
                col_key = ""
            else:
                col_key = str(col)
            bc_info = preds.get(col_key)
            il_info = preds_il.get(col_key)
            # Veto/no-op gate: possibly skip the rule action early
            veto_applied = False
            veto_reason: Optional[str] = None
            rule_act = str(action.get("action"))
            if self.veto_enabled and rule_act in self.veto_actions:
                def _passes_common_guards(prob: float, margin: Optional[float]) -> tuple[bool, Optional[str]]:
                    if _in_abstain(prob):
                        return False, "abstain_window"
                    if self.veto_min_margin and float(margin or 0.0) < self.veto_min_margin:
                        return False, "low_margin"
                    return True, None
                if self.veto_require_agreement:
                    if bc_info and il_info and str(bc_info.get("pred_action")) == str(il_info.get("pred_action")):
                        cand = str(bc_info.get("pred_action"))
                        if cand != rule_act:
                            if self.veto_use_same_thresholds:
                                thr_bc = float(self.threshold if getattr(self, "_force_global_threshold", False) else self.action_thresholds.get(cand, self.threshold))
                                thr_il = float(self.gail_action_thresholds.get(cand, self.gail_global_threshold))
                            else:
                                # Prefer per-action veto thresholds when provided; else fall back to global
                                thr_bc = float(self.veto_action_thresholds.get(cand, self.threshold))
                                thr_il = float(self.gail_action_thresholds.get(cand, self.gail_global_threshold))
                            bcp = float(bc_info.get("prob", 0.0))
                            ilp = float(il_info.get("prob", 0.0))
                            if bcp >= thr_bc and ilp >= thr_il:
                                ok_bc, r1 = _passes_common_guards(bcp, bc_info.get("margin"))
                                ok_il, r2 = _passes_common_guards(ilp, None)
                                if ok_bc and ok_il:
                                    veto_applied = True
                                else:
                                    veto_reason = r1 or r2 or "guard_block"
                            else:
                                veto_reason = "below_threshold"
                        else:
                            veto_reason = "same_as_rule"
                    else:
                        veto_reason = "no_agreement"
                else:
                    if bc_info:
                        cand = str(bc_info.get("pred_action"))
                        if cand != rule_act:
                            if self.veto_use_same_thresholds:
                                thr_bc = float(self.threshold if getattr(self, "_force_global_threshold", False) else self.action_thresholds.get(cand, self.threshold))
                            else:
                                thr_bc = float(self.veto_action_thresholds.get(cand, self.threshold))
                            bcp = float(bc_info.get("prob", 0.0))
                            if bcp >= thr_bc:
                                ok_bc, r1 = _passes_common_guards(bcp, bc_info.get("margin"))
                                if ok_bc:
                                    veto_applied = True
                                else:
                                    veto_reason = r1 or "guard_block"
                            else:
                                veto_reason = "below_threshold"
                        else:
                            veto_reason = "same_as_rule"
                    else:
                        veto_reason = "no_bc_pred"
                # Record telemetry for this candidate
                self._veto_events.append({
                    "dataset_id": str(metadata.get("dataset_id") or metadata.get("name") or "unknown"),
                    "column": str(col),
                    "rule_action": rule_act,
                    "candidate_action": str((bc_info or {}).get("pred_action") or (il_info or {}).get("pred_action") or ""),
                    "applied": bool(veto_applied),
                    "reason": veto_reason,
                })
            if veto_applied:
                # Skip this action entirely (no-op)
                self._veto_applied_count += 1
                continue
            outcome_reason = None
            did_override = False
            chosen = None
            if self.require_agreement:
                if bc_info and il_info and str(bc_info.get("pred_action")) == str(il_info.get("pred_action")):
                    cand = str(bc_info.get("pred_action"))
                    if cand != str(action.get("action")):
                        thr_bc = float(self.threshold if getattr(self, "_force_global_threshold", False) else self.action_thresholds.get(cand, self.threshold))
                        thr_il = float(self.gail_action_thresholds.get(cand, self.gail_global_threshold))
                        bc_prob = float(bc_info.get("prob", 0.0))
                        il_prob = float(il_info.get("prob", 0.0))
                        if (bc_prob >= thr_bc) and (il_prob >= thr_il) and not _in_abstain(bc_prob) and not _in_abstain(il_prob):
                            bc_margin = float(bc_info.get("margin", 0.0) or 0.0)
                            if (not self.min_margin) or (bc_margin >= self.min_margin):
                                if (not self.enforce_whitelist or not self.safe_action_whitelist or cand in self.safe_action_whitelist) and (not self.risky_action_blacklist or cand not in self.risky_action_blacklist):
                                    if self.transform_require_validation and cand in self._transform_actions:
                                        outcome_reason = "needs_validation"
                                    else:
                                        did_override = True
                                        chosen = bc_info
                                else:
                                    outcome_reason = "not_whitelisted" if (self.safe_action_whitelist and cand not in self.safe_action_whitelist) else "blacklisted"
                            else:
                                outcome_reason = "low_margin"
                        else:
                            outcome_reason = "below_threshold_or_abstain"
                    else:
                        outcome_reason = "same_as_rule"
                else:
                    outcome_reason = "no_agreement"
            else:
                if bc_info:
                    cand = str(bc_info.get("pred_action"))
                    if cand != str(action.get("action")):
                        thr_bc = float(self.threshold if getattr(self, "_force_global_threshold", False) else self.action_thresholds.get(cand, self.threshold))
                        bc_prob = float(bc_info.get("prob", 0.0))
                        if (bc_prob >= thr_bc) and not _in_abstain(bc_prob):
                            bc_margin = float(bc_info.get("margin", 0.0) or 0.0)
                            if (not self.min_margin) or (bc_margin >= self.min_margin):
                                if (not self.enforce_whitelist or not self.safe_action_whitelist or cand in self.safe_action_whitelist) and (not self.risky_action_blacklist or cand not in self.risky_action_blacklist):
                                    if self.transform_require_validation and cand in self._transform_actions:
                                        outcome_reason = "needs_validation"
                                    else:
                                        did_override = True
                                        chosen = bc_info
                                else:
                                    outcome_reason = "not_whitelisted" if (self.safe_action_whitelist and cand not in self.safe_action_whitelist) else "blacklisted"
                            else:
                                outcome_reason = "low_margin"
                        else:
                            outcome_reason = "below_threshold_or_abstain"
                    else:
                        outcome_reason = "same_as_rule"
                else:
                    outcome_reason = "no_bc_pred"

            if did_override and chosen is not None:
                overridden = dict(action)
                new_action = dict(action)
                new_action["original_action"] = overridden.get("action")
                new_action["action"] = str(chosen.get("pred_action"))
                new_action["source"] = "bc+gail" if self.require_agreement else "bc"
                new_action["confidence"] = float(chosen.get("prob", 0.0))
                new_action.setdefault("rationale", overridden.get("rationale", ""))
                final.append(new_action)
            else:
                a2 = dict(action)
                a2.setdefault("source", "rule")
                a2["confidence"] = float(bc_info.get("prob", 0.0)) if bc_info else None
                if outcome_reason:
                    a2["override_block_reason"] = outcome_reason
                if veto_reason and not veto_applied:
                    a2["veto_block_reason"] = veto_reason
                final.append(a2)
        # Append veto telemetry as a pseudo-action for downstream consumers
        if self._veto_events or self.gail_dir:
            reasons2: Dict[str, int] = {}
            cand_actions2: Dict[str, int] = {}
            for ev in self._veto_events:
                r = str(ev.get("reason")) if ev.get("reason") else "applied"
                reasons2[r] = reasons2.get(r, 0) + 1
                ca = str(ev.get("candidate_action") or "")
                if ca:
                    cand_actions2[ca] = cand_actions2.get(ca, 0) + 1
            # Build imitation (GAIL) sidecar-style info if model dir is configured
            imitation_info: Dict[str, Any] = {}
            if self.gail_dir:
                try:
                    gp = Path(self.gail_dir)
                    def _h(p: Path) -> str:
                        try:
                            h = hashlib.sha256()
                            with open(p, 'rb') as f:
                                for chunk in iter(lambda: f.read(8192), b''):
                                    h.update(chunk)
                            return h.hexdigest()[:16]
                        except Exception:
                            return ""
                    pol = gp / ("policy_best.pt" if (gp / "policy_best.pt").exists() else "policy.pt")
                    disc = gp / ("discriminator_best.pt" if (gp / "discriminator_best.pt").exists() else "discriminator.pt")
                    feats = gp / "features.json"
                    acts = gp / "actions.json"
                    traj_hash: Optional[str] = None
                    sc = gp / "sidecar.json"
                    if sc.exists():
                        try:
                            side = _json.loads(sc.read_text(encoding="utf-8"))
                            traj_hash = side.get("trajectories_hash")
                        except Exception:
                            traj_hash = None
                    imitation_info["gail"] = {
                        "algo": "gail",
                        "model_dir": self.gail_dir,
                        "policy_file": pol.name if pol.exists() else None,
                        "discriminator_file": disc.name if disc.exists() else None,
                        "features_file": feats.name if feats.exists() else None,
                        "actions_file": acts.name if acts.exists() else None,
                        "policy_hash": _h(pol) if pol.exists() else None,
                        "discriminator_hash": _h(disc) if disc.exists() else None,
                        "features_hash": _h(feats) if feats.exists() else None,
                        "actions_hash": _h(acts) if acts.exists() else None,
                        "trajectories_hash": traj_hash,
                    }
                except Exception:
                    pass
            final.append({
                "action": "calibration_info",
                "veto_telemetry": {
                    "applied_count": int(self._veto_applied_count),
                    "candidate_count": int(len(self._veto_events)),
                    "reasons": reasons2,
                    "candidate_actions": cand_actions2,
                },
                "imitation_info": imitation_info if imitation_info else None,
            })
        return final

    # --- Calibration helpers -------------------------------------------------
    def _init_calibration_mapper(self) -> None:
        """Initialise a probability mapping function if calibration metadata exists.

        Supported payload patterns:
        1. Model replaced with a scikit-learn ``CalibratedClassifierCV`` -> nothing to do.
        2. Payload contains ``temperature`` (temperature scaling) -> divide logits *if* available.
           Since we only have ``predict_proba`` we approximate by raising probabilities to
           1/temperature then re-normalising (monotonic transform). This is a pragmatic heuristic.
        3. Payload contains per-class Platt parameters ``platt: {class: {a:..., b:...}}`` and we
           apply sigmoid(a * p + b) then renormalise. (Assumes p is original probability.)
        All transforms are kept simple to avoid re-training inside planner; the authoritative
        calibration should be produced offline via ``learning/calibrate_model.py``.
        """
        calib = self.model_payload.get("calibration", {}) if self.model_payload else {}
        if not calib:
            return
        # If the underlying model is already a CalibratedClassifierCV we rely on it directly.
        if self.model_payload and isinstance(self.model_payload.get("model"), CalibratedClassifierCV):
            return

        temperature = calib.get("temperature")
        temp_per_class = calib.get("temperature_per_class") or calib.get("temperature_per_action")
        platt = calib.get("platt")

        if isinstance(temp_per_class, dict):
            # Per-class temperature scaling: map class labels -> temperature
            model = self.model_payload.get("model") if self.model_payload else None
            classes = getattr(model, "classes_", getattr(model, "classes", [])) if model else []
            temps: list[float] = []
            for c in classes:
                try:
                    temps.append(float(temp_per_class.get(str(c), temp_per_class.get(str(c).split("::")[0], 1.0))))
                except Exception:
                    temps.append(1.0)
            def _temp_pc_mapper(raw):
                import numpy as np
                arr = np.asarray(raw, dtype=float)
                t_arr = np.asarray(temps, dtype=float)
                inv_t = 1.0 / np.maximum(t_arr, 1e-6)
                powered = np.power(arr + 1e-12, inv_t)
                powered /= powered.sum(axis=1, keepdims=True)
                return powered
            self._probability_mapper = _temp_pc_mapper
            return

        if temperature is not None:
            def _temp_mapper(raw):
                import numpy as np
                arr = np.asarray(raw, dtype=float)
                inv_t = 1.0 / float(temperature)
                powered = np.power(arr + 1e-12, inv_t)
                powered /= powered.sum(axis=1, keepdims=True)
                return powered
            self._probability_mapper = _temp_mapper
            return

        if platt:
            # Build per-class params aligned with model.classes_
            model = self.model_payload.get("model") if self.model_payload else None
            classes = getattr(model, "classes_", getattr(model, "classes", [])) if model else []
            coeffs = []
            for c in classes:
                params = platt.get(str(c), {})
                a = float(params.get("a", 1.0))
                b = float(params.get("b", 0.0))
                coeffs.append((a, b))

            def _platt_mapper(raw):
                import numpy as np
                arr = np.asarray(raw, dtype=float)
                out = []
                for row in arr:
                    trans = []
                    for (a, b), p in zip(coeffs, row):
                        # apply sigmoid to linear transform of original probability
                        z = a * p + b
                        trans.append(1.0 / (1.0 + np.exp(-z)))
                    trans_arr = np.asarray(trans)
                    trans_arr /= trans_arr.sum() + 1e-12
                    out.append(trans_arr)
                return np.vstack(out)
            self._probability_mapper = _platt_mapper
            return
        # Fallback: no recognised calibration parameters -> identity
        self._probability_mapper = None

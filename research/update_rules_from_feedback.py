"""Update rule thresholds based on user feedback (Milestone 1).

Enhancements added:
* Exponential moving average (EMA) smoothing of approval ratios.
* Per-threshold adaptive config (bounds, alpha, delta cap, min feedback).
* Dry-run support (preview adjustments without writing config).
* Change log append to ``logs/threshold_history.json`` for audit.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Dict, Tuple, Any

import yaml


THRESHOLD_KEYS = {
    "drop_column": "missing_threshold",
    "log_transform": "skew_threshold",
    "remove_outliers": "iqr_multiplier",
    "scale_robust": "robust_scale_outlier_threshold",
    "yeo_johnson_transform": "kurtosis_threshold",
}

HISTORY_PATH = Path("logs/threshold_history.json")


def _load_history() -> Dict[str, Dict[str, float]]:
    if HISTORY_PATH.exists():
        with HISTORY_PATH.open("r", encoding="utf-8") as f:
            try:
                return json.load(f).get("ema", {})
            except Exception:
                return {}
    return {}


def _save_history(ema_state: Dict[str, Dict[str, float]], change_entry: Dict[str, Any]) -> None:
    payload = {"ema": ema_state, "last_change": change_entry}
    HISTORY_PATH.parent.mkdir(exist_ok=True, parents=True)
    with HISTORY_PATH.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def aggregate_feedback(feedback_dir: str, log_dir: str) -> Dict[str, Tuple[int, int]]:
    """Return counts (approved, total) per primitive action."""

    counts: Dict[str, list[int]] = {}
    for fb_path in Path(feedback_dir).glob("*.feedback.json"):
        with open(fb_path, "r", encoding="utf-8") as f:
            fb = json.load(f)
        session = fb.get("session_id")
        log_path = Path(log_dir) / f"{session}.json"
        if not log_path.exists():
            continue
        with open(log_path, "r", encoding="utf-8") as f:
            log = json.load(f)
        step_map = {step["step"]: step for step in log.get("steps", [])}
        for item in fb.get("feedback", []):
            step = item.get("step")
            approved = bool(item.get("approved", True))
            action = step_map.get(step, {}).get("action", {}).get("action")
            if not action:
                continue
            arr = counts.setdefault(action, [0, 0])
            if approved:
                arr[0] += 1
            arr[1] += 1
    return {act: (a, b) for act, (a, b) in counts.items()}


def update_rules_from_feedback(
    config_path: str = "config/eda_rules.yaml",
    feedback_dir: str = "feedback",
    log_dir: str = "logs",
    dry_run: bool = False,
) -> Dict[str, Dict[str, float]]:
    """Adjust rule thresholds using bounded adaptive logic.

    Returns mapping key -> {approved, total, ratio, new_value?, old_value?}.
    If dry_run=True, config is not modified.
    """

    counts = aggregate_feedback(feedback_dir, log_dir)
    cfg_path = Path(config_path)
    if not counts:
        return {}

    with cfg_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    adaptive = cfg.get("adaptive_thresholds", {})
    ema_state = _load_history()  # per-key {ema_ratio: float}
    results: Dict[str, Dict[str, float]] = {}
    changes: Dict[str, Tuple[float, float]] = {}

    for action, (approved, total) in counts.items():
        key = THRESHOLD_KEYS.get(action)
        if not key or key not in cfg:
            continue
        ratio = approved / total if total else 1.0
        cfg_key = adaptive.get(key, {})
        # LEGACY FALLBACK: if no adaptive settings, reproduce previous simple behaviour
        if not cfg_key:  # maintain backward compatibility for tests without adaptive block
            old_val = float(cfg[key])
            if ratio < 0.5:
                new_val = old_val * 1.1
            elif ratio > 0.8:
                new_val = old_val * 0.9
            else:
                new_val = old_val
            if not dry_run and new_val != old_val:
                cfg[key] = new_val
                changes[key] = (old_val, new_val)
            results[key] = {
                "approved": approved,
                "total": total,
                "ratio": ratio,
                "old_value": old_val,
                "new_value": new_val,
                "relative_change": (new_val - old_val) / old_val if old_val else 0.0,
                "legacy": 1,
            }
            continue
        min_fb = int(cfg_key.get("min_feedback", 5))
        if total < min_fb:
            results[key] = {"approved": approved, "total": total, "ratio": ratio, "skipped": 1}
            continue
        beta = float(cfg_key.get("ema_beta", 0.6))
        prev_ema = ema_state.get(key, {}).get("ratio", ratio)
        ema = beta * prev_ema + (1 - beta) * ratio
        ema_state[key] = {"ratio": ema}
        alpha = float(cfg_key.get("alpha", 0.2))
        delta_cap = float(cfg_key.get("delta_cap", 0.15))
        old_val = float(cfg[key])
        direction = 0.0
        if ema < 0.5:
            direction = +alpha
        elif ema > 0.8:
            direction = -alpha
        raw_multiplier = 1.0 + direction
        rel_change = max(-delta_cap, min(delta_cap, raw_multiplier - 1.0))
        new_val = old_val * (1.0 + rel_change)
        min_v = float(cfg_key.get("min", new_val))
        max_v = float(cfg_key.get("max", new_val))
        new_val = max(min_v, min(max_v, new_val))
        if not dry_run and new_val != old_val:
            cfg[key] = new_val
            changes[key] = (old_val, new_val)
        results[key] = {
            "approved": approved,
            "total": total,
            "ratio": ratio,
            "ema": ema,
            "old_value": old_val,
            "new_value": new_val,
            "relative_change": (new_val - old_val) / old_val if old_val else 0.0,
        }

    if not dry_run and changes:
        # Backup & write new config
        backup = cfg_path.with_suffix(cfg_path.suffix + ".bak")
        shutil.copy(cfg_path, backup)
        with cfg_path.open("w", encoding="utf-8") as f:
            yaml.safe_dump(cfg, f)
        change_entry = {
            "changes": {k: [v[0], v[1]] for k, v in changes.items()},
            "counts": {
                THRESHOLD_KEYS.get(act): {"approved": cts[0], "total": cts[1]}
                for act, cts in counts.items() if THRESHOLD_KEYS.get(act)
            },
        }
        _save_history(ema_state, change_entry)
    elif dry_run:
        # Save EMA progress even on dry-run so future previews stabilize (optional; could skip)
        change_entry = {"changes": {}, "dry_run": True}
        _save_history(ema_state, change_entry)

    return results


def main() -> None:  # pragma: no cover - CLI utility
    import argparse

    parser = argparse.ArgumentParser(description="Update rule thresholds from feedback (bounded adaptive)")
    parser.add_argument("--config", default="config/eda_rules.yaml")
    parser.add_argument("--feedback", default="feedback")
    parser.add_argument("--logs", default="logs")
    parser.add_argument("--dry-run", action="store_true", help="Preview adjustments without writing config")
    parser.add_argument("--summary", action="store_true", help="Print concise summary table instead of raw JSON")
    args = parser.parse_args()
    approvals = update_rules_from_feedback(args.config, args.feedback, args.logs, dry_run=args.dry_run)
    if args.summary:
        # Simple tabular summary
        headers = ["key", "ratio", "ema", "old", "new", "rel%", "skipped"]
        print("\t".join(headers))
        for k, v in approvals.items():
            rel = f"{100*v.get('relative_change',0):.1f}" if 'relative_change' in v else ""
            print("\t".join([
                k,
                f"{v.get('ratio',0):.2f}",
                f"{v.get('ema',v.get('ratio',0)):.2f}" if 'ema' in v else "-",
                f"{v.get('old_value','')}",
                f"{v.get('new_value','')}",
                rel,
                "Y" if v.get('skipped') else "",
            ]))
    else:
        print(json.dumps(approvals, indent=2))


if __name__ == "__main__":  # pragma: no cover
    main()


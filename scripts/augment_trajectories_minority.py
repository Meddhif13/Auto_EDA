from __future__ import annotations

"""Augment trajectory JSONLs by oversampling minority actions.

Reads one or more JSONL trajectory files, computes action distribution,
and writes augmented files with additional samples for minority actions.

Augmentation options:
- target: 'majority' (default) raises each class count up to the majority count
          or an absolute integer via --target-count
- jitter: small Gaussian noise applied to numeric state features to avoid exact duplicates
- drop-stop: optionally exclude STOP actions entirely before augmenting

Outputs: for each input path X.jsonl, writes X.aug.jsonl next to it (or under --out-dir).
Also writes a X.aug.summary.json with before/after counts.
"""

import argparse, json, math, os
from pathlib import Path
from typing import Any, Dict, List
import random

import numpy as np


NUMERIC_KEYS = {
    "missing_frac","n_unique","is_constant","skew","kurtosis","max_corr","mean","median","std","iqr","min","max","pct_zeros","entropy","step",
    "pct_numeric_values","length_mean","global_n_rows","global_n_cols","missing_rank","uniqueness_ratio","log_n_unique",
    "is_id","is_date","is_timestamp","is_code","is_flag","is_age","is_numeric_string","is_boolean_flag","column_name_hash",
}


def _is_stop(action: str) -> bool:
    return str(action).upper() == "STOP"


def _jitter_state(state: Dict[str, Any], sigma: float) -> Dict[str, Any]:
    if sigma <= 0:
        return dict(state)
    out = dict(state)
    for k, v in state.items():
        if k in NUMERIC_KEYS:
            try:
                fv = float(v)
                # multiplicative jitter for scale invariance on positive features
                noise = np.random.normal(loc=0.0, scale=sigma)
                out[k] = fv + noise
            except Exception:
                pass
    return out


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    recs: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                recs.append(json.loads(line))
            except Exception:
                continue
    return recs


def _write_jsonl(path: Path, recs: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def augment_file(inp: Path, out_dir: Path | None, target: str, target_count: int | None, jitter_sigma: float, drop_stop: bool) -> Dict[str, Any]:
    recs = _load_jsonl(inp)
    if drop_stop:
        recs = [r for r in recs if not _is_stop(r.get("action", ""))]
    if not recs:
        return {"input": str(inp), "error": "no_records"}
    # Count per action
    acts: List[str] = [str(r.get("action")) for r in recs]
    classes = sorted(set(acts))
    counts = {a: 0 for a in classes}
    for a in acts:
        counts[a] += 1
    majority = max(counts.values()) if counts else 0
    tgt = majority if target == "majority" else (int(target_count or majority))
    rng = random.Random(1337)
    aug: List[Dict[str, Any]] = list(recs)
    # Oversample per class
    by_class: Dict[str, List[Dict[str, Any]]] = {a: [] for a in classes}
    for r in recs:
        by_class[str(r.get("action"))].append(r)
    added = {a: 0 for a in classes}
    for a in classes:
        cur = counts[a]
        need = max(0, tgt - cur)
        pool = by_class[a] or []
        for i in range(need):
            src = pool[rng.randrange(len(pool))]
            dup = dict(src)
            # Optional jitter on state
            st = dict(dup.get("state", {}))
            dup["state"] = _jitter_state(st, jitter_sigma)
            # Maintain step monotonicity by appending next step id if present
            try:
                dup["step"] = int(dup.get("step", 0)) + (i + 1)
            except Exception:
                pass
            aug.append(dup)
            added[a] += 1

    # Prepare outputs
    base = inp.stem
    suffix = ".aug.jsonl"
    out_file = (out_dir or inp.parent) / f"{base}{suffix}"
    _write_jsonl(out_file, aug)
    summary = {
        "input": str(inp),
        "output": str(out_file),
        "before": counts,
        "tgt": int(tgt),
        "added": added,
        "after": {a: counts[a] + added[a] for a in classes},
    }
    (out_file.with_suffix(".summary.json")).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:  # pragma: no cover
    ap = argparse.ArgumentParser(description="Oversample minority actions in trajectory JSONLs")
    ap.add_argument("--inputs", nargs="+", required=True, help="JSONL files or globs (e.g., learning/data/trajectories/real_*.jsonl)")
    ap.add_argument("--out-dir", default="", help="Optional output dir; defaults to input file directory")
    ap.add_argument("--target", choices=["majority"], default="majority", help="Augmentation target policy")
    ap.add_argument("--target-count", type=int, default=None, help="Absolute target count per class (overrides --target if set)")
    ap.add_argument("--jitter-sigma", type=float, default=0.01, help="Gaussian noise sigma for numeric state features")
    ap.add_argument("--drop-stop", action="store_true", help="Drop STOP actions before augmenting")
    args = ap.parse_args()

    # Expand globs on our own for portability
    all_inputs: List[Path] = []
    for p in args.inputs:
        pth = Path(p)
        if any(ch in p for ch in "*?[]"):
            for m in sorted(pth.parent.glob(pth.name)):
                all_inputs.append(m)
        elif pth.exists():
            all_inputs.append(pth)
    if not all_inputs:
        print(json.dumps({"error": "no_inputs"}))
        return
    out_dir = Path(args.out_dir) if args.out_dir else None
    results = {}
    for inp in all_inputs:
        if inp.suffix != ".jsonl":
            continue
        res = augment_file(inp, out_dir, args.target, args.target_count, args.jitter_sigma, args.drop_stop)
        results[str(inp)] = res
    print(json.dumps({"status": "ok", "results": results}, indent=2))


if __name__ == "__main__":
    main()

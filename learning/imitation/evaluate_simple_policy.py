from __future__ import annotations

import argparse, json
from pathlib import Path
from typing import Dict, Any

from .policy import SimplePolicy


def load_yaml_actions(yaml_path: Path):
    import yaml
    y = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
    pairs = []
    for entry in y.get("expected_actions", []) or []:
        if isinstance(entry, str) and "::" in entry:
            a, c = entry.split("::", 1)
            pairs.append((a, c))
    return pairs


def main():
    ap = argparse.ArgumentParser(description="Evaluate simple imitation policy against real ground-truth YAMLs")
    ap.add_argument("--policy", required=True)
    ap.add_argument("--real-data-dir", default="stress_data/real")
    ap.add_argument("--truth-dir", default="ground_truth_templates/real")
    args = ap.parse_args()

    policy = SimplePolicy.load(args.policy)
    real_dir = Path(args.real_data_dir)
    truth_dir = Path(args.truth_dir)

    # Minimal evaluation: compute action match rate per column state constructed from CSV
    import pandas as pd
    name_map = {
        "creditcard": "creditcardfraud",
        "house_Prices": "house_prices",
        "household_power_consumption": "electric_power_consumption",
    }
    results: Dict[str, Any] = {}
    for csv in sorted(real_dir.glob("*.csv")):
        stem = csv.stem
        truth_stem = name_map.get(stem, stem)
        yml = truth_dir / f"{truth_stem}.yaml"
        if not yml.exists():
            results[stem] = {"error": f"missing truth {yml.name}"}
            continue
        try:
            try:
                df = pd.read_csv(csv)
            except UnicodeDecodeError:
                df = pd.read_csv(csv, encoding="latin-1")
            pairs = load_yaml_actions(yml)
            # build quick states and test predictions
            hits = 0
            total = 0
            for action, col in pairs:
                if col not in df.columns:
                    continue
                s = df[col]
                is_num = pd.api.types.is_numeric_dtype(s)
                state = {
                    "semantic_type": "numeric" if is_num else "categorical",
                    "is_constant": int(s.nunique(dropna=True) == 1),
                }
                pred, _ = policy.predict(state)
                total += 1
                hits += int(pred == action)
            acc = (hits / total) if total else None
            results[stem] = {"match_rate": acc, "tested": total}
        except Exception as e:
            results[stem] = {"error": str(e)}

    out = Path(args.policy).with_name("eval_simple.json")
    out.write_text(json.dumps(results, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps({"status": "ok", "out": str(out)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

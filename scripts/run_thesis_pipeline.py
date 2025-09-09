"""Thesis end-to-end pipeline runner.

This script orchestrates the core steps to reproduce a presentable thesis run:
  1) Generate expert trajectories from real datasets + YAML ground truth
  2) Train a GAIL policy (with BC pretrain + KD teacher) on those trajectories
  3) Plot training curves (accuracy / losses)
  4) Evaluate GAIL as an advisor on real datasets (precision / override rate)
  5) Run hybrid (rule vs hybrid) evaluation across real datasets
  6) Produce a lightweight executive summary Markdown under reports/

The script favors safe defaults and will reuse existing artifacts when found.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple, Any


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _ts() -> str:
    return datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S")


def _ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def generate_real_trajectories(out_dir: Path) -> Dict[str, Any]:
    from scripts.generate_expert_trajectories import generate_for_dataset  # type: ignore

    real_dir = REPO_ROOT / "stress_data" / "real"
    truth_dir = REPO_ROOT / "ground_truth_templates" / "real"
    name_map = {
        "creditcard": "creditcardfraud",
        "house_Prices": "house_prices",
        "household_power_consumption": "electric_power_consumption",
    }
    _ensure_dir(out_dir)
    summary: Dict[str, Any] = {}
    for csv in sorted(real_dir.glob("*.csv")):
        stem = csv.stem
        truth_stem = name_map.get(stem, stem)
        yaml_path = truth_dir / f"{truth_stem}.yaml"
        if not yaml_path.exists():
            summary[stem] = {"error": f"Missing YAML: {yaml_path.name}"}
            continue
        steps = generate_for_dataset(csv, yaml_path)
        out_path = out_dir / f"real_{truth_stem}.jsonl"
        with out_path.open("w", encoding="utf-8") as f:
            for rec in steps:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        summary[stem] = {"steps": len(steps), "output": str(out_path)}
    return summary


def train_gail_policy(
    trajectories: List[str],
    out_dir: Path,
    *,
    drop_stop: bool = True,
    seed: int = 42,
) -> Dict[str, Any]:
    from learning.imitation.gail import (
        load_trajectories,
        derive_feature_columns,
        action_vocab,
        train_gail,
    )

    recs = load_trajectories(trajectories)
    if drop_stop:
        recs = [r for r in recs if str(r.get("action")) != "STOP"]
    feats = derive_feature_columns(recs)
    actions_all = action_vocab()
    actions = [a for a in actions_all if (a != "STOP" if drop_stop else True)]
    # Set a strong pilot config (mirrors existing sweeps; safe defaults)
    metrics = train_gail(
        recs,
        feats,
        actions,
        pretrain_epochs=6,
        gail_steps=1200,
        batch_size=256,
        policy_lr=3e-4,
        disc_lr=1e-4,
        hidden=512,
        depth=6,
        dropout=0.2,
        label_smoothing=0.05,
        entropy_beta=0.02,
        lambda_bc=1.0,
        weight_decay=1e-4,
        scheduler="cos",
        rare_action_boost=0.8,
        kd_teacher="hgb",
        kd_alpha=0.8,
        kd_temperature=2.0,
        drop_feature_prefixes=("dataset_id", "column_name_hash"),
        seed=seed,
        out_dir=str(out_dir),
        trajectories_sources=trajectories,
        training_command="python scripts/run_thesis_pipeline.py",
    )
    return metrics


def plot_gail(model_dir: Path) -> List[str]:
    from learning.imitation.plot_gail_training import plot_training  # type: ignore

    # place plots under a nested plots/ directory for tidiness
    plots_dir = model_dir / "plots"
    _ensure_dir(plots_dir)
    return plot_training(str(model_dir), out_dir=str(plots_dir))


def run_gail_advisory(gail_dir: Path, out_dir: Path, threshold: float | None) -> Dict[str, Any]:
    from research.run_gail_advisory_bench_real import main as bench_main  # type: ignore

    bench_main(str(gail_dir), out_dir=str(out_dir), threshold=threshold)
    summary_path = out_dir / "gail_advisory_real_summary.json"
    if summary_path.exists():
        return json.loads(summary_path.read_text(encoding="utf-8"))
    return {"error": "missing summary"}


def run_hybrid_bench(out_dir: Path, threshold: float | None, advisory_only: bool = False) -> Dict[str, Any]:
    from research.run_hybrid_bench_real import main as hybrid_main  # type: ignore

    hybrid_main(model=None, out_dir=str(out_dir), threshold=threshold, advisory=advisory_only)
    path = out_dir / "hybrid_eval_real_summary.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {"error": "missing summary"}


def write_executive_summary(
    out_dir: Path,
    gail_summary: Dict[str, Any],
    hybrid_summary: Dict[str, Any],
    gail_dir: Path,
) -> Path:
    ts = datetime.utcnow().strftime("%Y-%m-%d")
    md_path = out_dir / f"executive_summary_{ts}.md"
    lines: List[str] = []
    lines.append(f"# Executive Summary — AutoEDA Hybrid ({ts})")
    lines.append("")
    lines.append("Scope")
    lines.append("- End-to-end run on real datasets using current rule + hybrid planner and latest trained GAIL policy.")
    lines.append("- No simulated metrics; all numbers come from artifacts under `reports/`.")
    lines.append("")
    # GAIL advisory macro
    g_prec = gail_summary.get("macro_avg_override_precision")
    g_rate = gail_summary.get("macro_avg_override_rate") or gail_summary.get("macro_avg_override_rate")
    g_thr = gail_summary.get("threshold")
    lines.append("GAIL Advisory (macro)")
    lines.append(f"- precision: {g_prec if g_prec is not None else 'n/a'} at τ={g_thr}")
    lines.append(f"- override_rate: {g_rate if g_rate is not None else 'n/a'}")
    lines.append(f"- policy: `{gail_dir.as_posix()}`")
    lines.append("")
    # Hybrid summary
    hi = hybrid_summary
    lines.append("Hybrid (rule vs hybrid)")
    lines.append(f"- avg_net_improvement: {hi.get('avg_net_improvement')}")
    lines.append(f"- avg_net_improvement_filtered: {hi.get('avg_net_improvement_filtered')}")
    lines.append("")
    lines.append("Notes")
    lines.append("- Hybrid gating is conservative by default; overrides may be rare or zero in this configuration.")
    lines.append("- GAIL advisory precision is currently low; overrides remain disabled until precision improves.")
    lines.append("")
    md_path.write_text("\n".join(lines), encoding="utf-8")
    return md_path


def main() -> None:
    ap = argparse.ArgumentParser(description="Run end-to-end thesis pipeline")
    ap.add_argument("--out", default="reports", help="Output directory for reports and summaries")
    ap.add_argument("--trajectories-out", default="learning/data/trajectories", help="Where to write real trajectories JSONL")
    ap.add_argument("--gail-dir", default=None, help="Reuse existing GAIL model directory (skip training)")
    ap.add_argument("--train", action="store_true", help="Force training a new GAIL model even if --gail-dir is provided")
    ap.add_argument("--threshold", type=float, default=0.7, help="Advisory threshold used for GAIL/hybrid benches")
    ap.add_argument("--no-trajectories", action="store_true", help="Skip trajectory generation step")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    out_dir = REPO_ROOT / args.out
    _ensure_dir(out_dir)
    traj_dir = REPO_ROOT / args.trajectories_out
    _ensure_dir(traj_dir)

    print(f"[{_ts()}] Step 1/6: Generate real trajectories -> {traj_dir}")
    if not args.no_trajectories:
        summary = generate_real_trajectories(traj_dir)
        (out_dir / "trajectories_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    else:
        print("  (skipped)")

    print(f"[{_ts()}] Step 2/6: Train GAIL policy")
    gail_dir: Path
    if args.gail_dir and not args.train:
        gail_dir = Path(args.gail_dir)
        if not gail_dir.exists():
            raise SystemExit(f"Provided --gail-dir not found: {gail_dir}")
        print(f"  Reusing existing model: {gail_dir}")
    else:
        # Collect trajectories jsonl paths
        trajs = sorted(glob.glob((traj_dir / "real_*.jsonl").as_posix()))
        if not trajs:
            raise SystemExit("No trajectories found. Generate or point --trajectories-out to a directory with real_*.jsonl")
        run_tag = datetime.utcnow().strftime("gail_thesis_%Y%m%d_%H%M%S")
        gail_dir = REPO_ROOT / "learning" / "models" / run_tag
        _ensure_dir(gail_dir)
        metrics = train_gail_policy(trajs, gail_dir, drop_stop=True, seed=args.seed)
        (gail_dir / "train_summary.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print(f"[{_ts()}] Step 3/6: Plot GAIL training")
    try:
        plots = plot_gail(gail_dir)
        (gail_dir / "plots_index.json").write_text(json.dumps({"plots": plots}, indent=2), encoding="utf-8")
    except Exception as e:
        print(f"  plotting failed: {e}")

    print(f"[{_ts()}] Step 4/6: Evaluate GAIL advisory on real datasets")
    gail_summary = run_gail_advisory(gail_dir, out_dir, threshold=args.threshold)

    print(f"[{_ts()}] Step 5/6: Run hybrid bench on real datasets (advisory_only=false)")
    hybrid_summary = run_hybrid_bench(out_dir, threshold=None, advisory_only=False)

    print(f"[{_ts()}] Step 6/6: Write executive summary")
    md = write_executive_summary(out_dir, gail_summary, hybrid_summary, gail_dir)
    print(f"Summary: {md.as_posix()}")


if __name__ == "__main__":
    main()


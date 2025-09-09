"""Run RL training experiments with different reward strategies."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Iterable

import json

from learning.rl.train import train


def run_experiments(
    dataset: str,
    truth: str,
    reward_types: Iterable[str] = ("coverage", "downstream"),
    episodes: int = 10,
    output_root: str = "learning/models/rl",
    report_path: str = "research/rl_experiments_report.csv",
) -> Path:
    """Train RL agents for each reward type and summarise metrics."""

    rows = []
    for rtype in reward_types:
        out_dir = Path(output_root) / f"experiment_{rtype}"
        model_path = train(
            dataset,
            truth,
            output_dir=str(out_dir),
            episodes=episodes,
            reward_type=rtype,
        )
        metrics_file = out_dir / "metrics.json"
        with metrics_file.open("r", encoding="utf-8") as f:
            metrics = json.load(f)
        rows.append(
            {
                "reward_type": rtype,
                "model_path": str(model_path),
                "avg_reward": metrics.get("avg_reward", 0.0),
                "coverage": metrics.get("coverage", 0.0),
                "over_fire": metrics.get("over_fire", 0.0),
            }
        )

    report_file = Path(report_path)
    report_file.parent.mkdir(parents=True, exist_ok=True)
    with report_file.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["reward_type", "model_path", "avg_reward", "coverage", "over_fire"])
        writer.writeheader()
        writer.writerows(rows)
    return report_file


def main() -> None:  # pragma: no cover - CLI helper
    import argparse

    parser = argparse.ArgumentParser(description="Run RL training experiments")
    parser.add_argument("dataset", help="CSV dataset path")
    parser.add_argument("truth", help="Ground truth YAML path")
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--output-root", default="learning/models/rl")
    parser.add_argument("--report", default="research/rl_experiments_report.csv")
    args = parser.parse_args()

    run_experiments(
        args.dataset,
        args.truth,
        episodes=args.episodes,
        output_root=args.output_root,
        report_path=args.report,
    )


if __name__ == "__main__":  # pragma: no cover
    main()


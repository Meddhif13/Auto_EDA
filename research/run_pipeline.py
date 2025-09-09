"""Run rule-based EDA pipeline on a CSV and produce a log JSON.

The resulting log file is saved under ``logs/`` with the dataset name
prefixed so multiple runs can be distinguished.
"""
from __future__ import annotations

import sys
from pathlib import Path

# Ensure repository root is on ``sys.path`` so imports work when executed as a script
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
from metadata.metadata_extractor import MetadataExtractor
from thinker.rule_engine import ThinkerRuleEngine
from worker.action_executor import ActionExecutor
from logs.logger import EDALogger


def run(csv_path: str) -> str:
    df = pd.read_csv(csv_path)
    meta = MetadataExtractor(df).extract()
    thinker = ThinkerRuleEngine()
    actions = thinker.decide(meta)

    executor = ActionExecutor()
    logger = EDALogger(rule_version=thinker.version)

    df_current = df.copy()
    step = 1
    for action in actions:
        if action.get("action") == "calibration_info":  # audit-only entry
            continue
        before = MetadataExtractor(df_current).extract()
        df_current = executor.apply_actions(df_current, [action])
        after = MetadataExtractor(df_current).extract()
        logger.log_step(step, before, action, "success", after)
        step += 1

    logger.save()
    log_file = Path(logger.log_dir) / f"{logger.session['session_id']}.json"
    dataset_slug = Path(csv_path).stem
    new_name = f"{dataset_slug}_{log_file.name}"
    renamed = log_file.with_name(new_name)
    log_file.rename(renamed)
    return str(renamed)


def main():
    import argparse
    p = argparse.ArgumentParser(description="Run EDA pipeline on CSV")
    p.add_argument("csv", help="Path to CSV file")
    args = p.parse_args()
    log = run(args.csv)
    print(log)


if __name__ == "__main__":
    main()

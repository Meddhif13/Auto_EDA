"""Run hybrid (rule + BC) EDA pipeline on a CSV dataset (Milestone 2)."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Iterable
import warnings

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
from metadata.metadata_extractor import MetadataExtractor
from planner.hybrid_planner import HybridPlanner
from worker.action_executor import ActionExecutor
from logs.logger import EDALogger


def _read_csv_robust(path: str, encodings: Iterable[str] = ("utf-8", "utf-8-sig", "latin-1", "cp1252")) -> pd.DataFrame:
    last_err = None
    for enc in encodings:
        try:
            with warnings.catch_warnings():  # suppress mixed-type dtype warnings
                warnings.simplefilter("ignore")
                return pd.read_csv(path, encoding=enc, low_memory=False)
        except Exception as e:  # pragma: no cover - fallback path
            last_err = e
            continue
    # final attempt with replacement to avoid hard failure
    try:  # pragma: no cover
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            import io
            data = f.read()
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                return pd.read_csv(io.StringIO(data), low_memory=False)
    except Exception:
        raise last_err  # type: ignore


def run(
    csv_path: str,
    model_path: str | None = None,
    threshold: float | None = None,
    advisory: bool = False,
    force_full_correlations: bool = False,
    thin_corr_logging: bool = False,
    stream_log: bool = False,
    diff_metadata: bool = False,
    no_metadata_after: bool = False,
    # new sparse correlation controls
    partial_correlations: bool = False,
    corr_candidate_limit: int | None = None,
    corr_row_sample: int | None = None,
    corr_topk: int = 5,
    corr_sfs_threshold: float | None = None,
) -> str:
    df = _read_csv_robust(csv_path)
    wide = df.shape[1] > 400
    print(f"[HybridPipeline] Loaded dataset shape={df.shape} wide={wide}")
    if force_full_correlations and wide:
        print("[HybridPipeline] Forcing FULL correlation computation (may be slow)...")
        metadata = MetadataExtractor(
            df,
            compute_correlations=True,
            correlation_col_limit=10_000,
            partial_correlations=False,  # override to full
        ).extract()
    else:
        metadata = MetadataExtractor(
            df,
            compute_correlations=True,
            partial_correlations=partial_correlations,
            corr_candidate_limit=corr_candidate_limit,
            corr_row_sample=corr_row_sample,
            corr_topk=corr_topk,
            corr_sfs_threshold=corr_sfs_threshold,
        ).extract()
    planner = HybridPlanner(bc_model_path=model_path, threshold=threshold)
    # Force advisory logging if requested
    if advisory:
        if 'hybrid' not in planner.cfg:
            planner.cfg['hybrid'] = {}
        adv = planner.cfg['hybrid'].get('advisory', {}) or {}
        adv['log_only'] = True
        planner.cfg['hybrid']['advisory'] = adv
    actions = planner.decide(metadata)

    executor = ActionExecutor()
    logger = EDALogger(
        rule_version=f"hybrid_{planner.rule_engine.version}",
        stream=stream_log,
        diff_metadata=diff_metadata,
        no_after=no_metadata_after,
    )

    df_current = df.copy()
    step = 1
    total_actions = sum(1 for a in actions if a.get("action") != "calibration_info")
    print(f"[HybridPipeline] Planned {total_actions} executable actions (excluding calibration)")
    first_corr_logged = False
    try:
        for action in actions:
            if action.get("action") == "calibration_info":
                continue
            if step == 1 or step % 10 == 0:
                print(f"[HybridPipeline] Executing action {step}/{total_actions}: {action.get('action')}::{action.get('column')}")
            before = MetadataExtractor(df_current, compute_correlations=False).extract()
            df_current = executor.apply_actions(df_current, [action])
            after = MetadataExtractor(df_current, compute_correlations=False).extract()
            if thin_corr_logging:
                # Preserve the first full correlation matrix only (if any captured earlier at plan time)
                if first_corr_logged:
                    before.pop("correlation_matrix", None)
                    after.pop("correlation_matrix", None)
                else:
                    if before.get("correlation_matrix"):
                        first_corr_logged = True
            logger.log_step(step, before, action, "success", after)
            if step % 25 == 0:
                # flush partial log to disk for visibility on long runs
                logger.flush()
            step += 1
    except KeyboardInterrupt:
        print("[HybridPipeline] Interrupted by user. Saving partial log...")
        logger.save()
        raise
    logger.save()
    log_file = Path(logger.log_dir) / f"{logger.session['session_id']}.json"
    dataset_slug = Path(csv_path).stem
    new_name = f"{dataset_slug}_{log_file.name}"
    renamed = log_file.with_name(new_name)
    log_file.rename(renamed)
    return str(renamed)


def main():  # pragma: no cover
    import argparse

    p = argparse.ArgumentParser(description="Run hybrid EDA pipeline on CSV")
    p.add_argument("csv", help="Path to CSV file")
    p.add_argument("--model", help="Path to BC model joblib", default=None)
    p.add_argument("--threshold", type=float, default=None, help="BC confidence threshold override")
    p.add_argument("--advisory", action="store_true", help="Enable advisory logging mode (no overrides)")
    p.add_argument("--force-full-correlations", action="store_true", help="Force full correlation computation even for very wide datasets")
    p.add_argument("--thin-corr-logging", action="store_true", help="Keep only first full correlation matrix in log to reduce memory footprint")
    p.add_argument("--stream-log", action="store_true", help="Stream steps to file (low memory)")
    p.add_argument("--diff-metadata", action="store_true", help="Store only minimal per-step metadata (global + acted column)")
    p.add_argument("--no-metadata-after", action="store_true", help="Omit metadata_after snapshots to shrink log")
    p.add_argument("--partial-correlations", action="store_true", help="Enable sparse/partial correlation mode for wide datasets")
    p.add_argument("--corr-candidate-limit", type=int, default=None, help="Max columns considered in partial correlation pre-selection")
    p.add_argument("--corr-row-sample", type=int, default=None, help="Row sample size for partial correlations")
    p.add_argument("--corr-topk", type=int, default=5, help="Top-k strongest correlations to retain per feature in sparse mode")
    p.add_argument("--corr-sfs-threshold", type=float, default=None, help="Sequential forward selection redundancy threshold (abs corr >= threshold prunes)")
    args = p.parse_args()
    log = run(
        args.csv,
        args.model,
        args.threshold,
        advisory=args.advisory,
        force_full_correlations=args.force_full_correlations,
        thin_corr_logging=args.thin_corr_logging,
        stream_log=args.stream_log,
        diff_metadata=args.diff_metadata,
        no_metadata_after=args.no_metadata_after,
    partial_correlations=args.partial_correlations,
    corr_candidate_limit=args.corr_candidate_limit,
    corr_row_sample=args.corr_row_sample,
    corr_topk=args.corr_topk,
    corr_sfs_threshold=args.corr_sfs_threshold,
    )
    print(log)


if __name__ == "__main__":  # pragma: no cover
    main()

"""Run behaviour-cloned EDA pipeline on a CSV dataset."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import joblib
import pandas as pd
import yaml

from logs.logger import EDALogger
from metadata.metadata_extractor import MetadataExtractor
from worker.action_executor import ActionExecutor
from learning.dataset import max_correlation  # type: ignore


def _row_from_metadata(meta: dict, column: str, cfg: dict) -> dict:
    col_meta = meta["columns"][column]
    row = {
        "column": column,
        "dtype": col_meta.get("dtype"),
        "missing_pct": col_meta.get("missing_pct", 0.0),
        "n_unique": col_meta.get("n_unique", 0),
        "skew": col_meta.get("skew", 0.0),
        "max_corr": max_correlation({"correlation_matrix": meta.get("correlation_matrix", {})}, column),
    }
    row["missing_gt_thresh"] = row["missing_pct"] > cfg.get("missing_threshold", 0)
    row["unique_eq1"] = row["n_unique"] == 1
    row["skew_gt_thresh"] = abs(row["skew"]) > cfg.get("skew_threshold", 0)

    kurt = col_meta.get("kurtosis", 0.0)
    kurt_th = cfg.get("kurtosis_threshold", 0)
    row["kurt_gt_thresh"] = kurt > kurt_th

    rob_th = cfg.get("robust_scale_outlier_threshold", 0)
    q1 = col_meta.get("q1")
    q3 = col_meta.get("q3")
    mn = col_meta.get("min")
    mx = col_meta.get("max")
    if q1 is not None and q3 is not None and mn is not None and mx is not None:
        iqr = q3 - q1
        low = q1 - rob_th * iqr
        high = q3 + rob_th * iqr
        row["outliers_gt_robust"] = mn < low or mx > high
    else:
        row["outliers_gt_robust"] = False
    row["min_ge0"] = (mn or 0) >= 0
    return row


def run(csv_path: str, model_path: str, max_steps: int = 10) -> str:
    df = pd.read_csv(csv_path)
    payload = joblib.load(model_path)
    model = payload["model"]
    feat_cols = payload["columns"]

    with open("config/eda_rules.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    executor = ActionExecutor()
    logger = EDALogger(rule_version="bc_v0")

    df_current = df.copy()
    for step in range(1, max_steps + 1):
        metadata = MetadataExtractor(df_current).extract()
        feature_rows = []
        cols = list(metadata["columns"].keys())
        for col in cols:
            feature_rows.append(_row_from_metadata(metadata, col, cfg))
        feats = pd.get_dummies(pd.DataFrame(feature_rows), columns=["column", "dtype"], drop_first=False)
        X = feats.reindex(columns=feat_cols, fill_value=0)
        proba = model.predict_proba(X)
        classes = model.classes_
        best_label = None
        best_score = -1.0
        for i, probs in enumerate(proba):
            idx = probs.argmax()
            label = classes[idx]
            action_col = label.split("::")[1]
            if action_col != cols[i]:
                continue
            if probs[idx] > best_score:
                best_score = probs[idx]
                best_label = label
        if not best_label:
            break
        action_name, target_col = best_label.split("::")
        if not hasattr(executor, action_name) or target_col not in df_current.columns:
            continue
        before = metadata
        method = getattr(executor, action_name)
        df_current = method(df_current, target_col)
        after = MetadataExtractor(df_current).extract()
        logger.log_step(step, before, {"action": action_name, "column": target_col}, "success", after)
        if df_current.empty or df_current.shape[1] == 0:
            break

    logger.save()
    log_file = Path(logger.log_dir) / f"{logger.session['session_id']}.json"
    dataset_slug = Path(csv_path).stem
    new_name = f"{dataset_slug}_{log_file.name}"
    renamed = log_file.with_name(new_name)
    # Avoid collision if a previous test run created the target file
    if renamed.exists():
        renamed.unlink()
    log_file.rename(renamed)
    return str(renamed)


def main() -> None:
    import argparse

    p = argparse.ArgumentParser(description="Run behaviour cloned pipeline on CSV")
    p.add_argument("csv", help="Path to CSV file")
    p.add_argument("model", help="Path to trained model")
    args = p.parse_args()
    log = run(args.csv, args.model)
    print(log)


if __name__ == "__main__":
    main()

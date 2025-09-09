from __future__ import annotations

import math, re
import numpy as np
from typing import Any, Dict, List, Sequence

import pandas as pd


def _name_flags(name: str | None) -> Dict[str, int]:
    s = (name or "").lower()
    return {
        "is_id": 1 if re.search(r"(^|[_\-]|\s)(id|identifier|uuid)($|[_\-]|\s)", s) else 0,
        "is_date": 1 if ("date" in s or "dob" in s) else 0,
        "is_timestamp": 1 if ("timestamp" in s or ("time" in s and "zone" not in s)) else 0,
        "is_code": 1 if any(k in s for k in ["code", "zipcode", "zip", "postal", "hs_code"]) else 0,
        "is_flag": 1 if any(k in s for k in ["flag", "is_", "has_", "bool_", "indicator"]) else 0,
        "is_age": 1 if ("age" in s) else 0,
        "is_numeric_string": 1 if any(k in s for k in ["num", "number", "count"]) else 0,
        "is_boolean_flag": 1 if ("is_" in s or "has_" in s or "flag" in s) else 0,
    }


def _semantic_from_dtype(dtype: str) -> str:
    d = str(dtype).lower()
    if any(k in d for k in ("int", "float", "double", "decimal")):
        return "numeric"
    if "bool" in d:
        return "bool"
    if any(k in d for k in ("date", "time")):
        return "date"
    return "categorical"


def column_features_v2(df: pd.DataFrame, column: str) -> Dict[str, Any]:
    s = df[column]
    n_rows, n_cols = df.shape
    dtype = str(s.dtype)
    semantic_type = _semantic_from_dtype(dtype)
    is_num = pd.api.types.is_numeric_dtype(s)
    missing_frac = float(s.isna().mean())
    try:
        n_unique = int(s.nunique(dropna=True))
    except Exception:
        n_unique = 0
    is_constant = 1 if n_unique == 1 else 0
    if is_num:
        ss = pd.to_numeric(s, errors="coerce")
        skew_val = ss.skew(skipna=True) if len(s) else 0.0
        kurt_val = ss.kurt(skipna=True) if len(s) else 0.0
        try:
            skew = float(skew_val)  # type: ignore[arg-type]
        except Exception:
            skew = float(getattr(skew_val, "item", lambda: 0.0)())
        try:
            kurt = float(kurt_val)  # type: ignore[arg-type]
        except Exception:
            kurt = float(getattr(kurt_val, "item", lambda: 0.0)())
        mean = float(ss.mean(skipna=True))
        median = float(ss.median(skipna=True))
        std = float(ss.std(skipna=True)) if ss.count() > 1 else 0.0
        q1 = float(ss.quantile(0.25))
        q3 = float(ss.quantile(0.75))
        iqr = float(q3 - q1)
        vmin = float(ss.min()) if ss.size else 0.0
        vmax = float(ss.max()) if ss.size else 0.0
        pct_zeros = float((ss == 0).mean())
        entropy = 0.0
    else:
        skew = 0.0
        kurt = 0.0
        mean = 0.0
        median = 0.0
        std = 0.0
        iqr = 0.0
        vmin = 0.0
        vmax = 0.0
        pct_zeros = 0.0
        try:
            vc = s.astype(str).value_counts(dropna=True)
            total = int(vc.sum())
            if total > 0:
                p = (vc / total).astype(float).to_numpy(dtype=float)
                entropy = float(-np.sum(p * np.log(p + 1e-12)))
            else:
                entropy = 0.0
        except Exception:
            entropy = 0.0
    pct_numeric_values = 1.0 if is_num else 0.0
    try:
        length_mean = float(s.astype(str).str.len().mean())
    except Exception:
        length_mean = 0.0
    out = {
        "missing_frac": missing_frac,
        "n_unique": n_unique,
        "is_constant": is_constant,
        "skew": skew,
        "kurtosis": kurt,
        "max_corr": 0.0,
        "mean": mean,
        "median": median,
        "std": std,
        "iqr": iqr,
        "min": vmin,
        "max": vmax,
        "pct_zeros": pct_zeros,
        "entropy": entropy,
        "pct_numeric_values": pct_numeric_values,
        "length_mean": length_mean,
        "global_n_rows": int(n_rows),
        "global_n_cols": int(n_cols),
        "dtype": dtype,
        "semantic_type": semantic_type,
        "source": "env",
    }
    out.update(_name_flags(column))
    return out


def derive_dataset_features(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    if not rows:
        return rows
    # missing_rank per dataset slice (assume same dataset; rank across rows)
    miss = pd.Series([r.get("missing_frac", 0.0) for r in rows])
    ranks = miss.rank(method="dense", ascending=False)
    for i, r in enumerate(rows):
        r["missing_rank"] = float(ranks.iat[i])
        nuniq = float(r.get("n_unique", 0.0))
        nrows = float(r.get("global_n_rows", 0.0))
        r["uniqueness_ratio"] = (nuniq / nrows) if nrows else 0.0
        r["log_n_unique"] = math.log10(nuniq + 1.0) if nuniq > 0 else 0.0
    return rows


def to_feature_matrix(rows: List[Dict[str, Any]], feature_columns: Sequence[str]) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame(columns=list(feature_columns))
    df = pd.DataFrame(rows)
    # ensure numeric fills
    numeric_cols = [
        "missing_frac","n_unique","is_constant","skew","kurtosis","max_corr","mean","median","std",
        "iqr","min","max","pct_zeros","entropy","pct_numeric_values","length_mean","global_n_rows",
        "global_n_cols","missing_rank","uniqueness_ratio","log_n_unique",
        "is_id","is_date","is_timestamp","is_code","is_flag","is_age","is_numeric_string","is_boolean_flag",
    ]
    for c in numeric_cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0)
        else:
            df[c] = 0
    # categorical dummies
    for c in ["semantic_type","dtype","source"]:
        if c not in df.columns:
            df[c] = "unknown"
    X = pd.concat([
        df[numeric_cols].astype(float),
        pd.get_dummies(df[["semantic_type","dtype","source"]].astype(str), prefix=["semantic_type","dtype","source"], dummy_na=False),
    ], axis=1)
    return X.reindex(columns=list(feature_columns), fill_value=0)

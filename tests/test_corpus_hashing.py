import json
from pathlib import Path

from learning.hashing import hash_corpus_sessions
from learning.dataset import build_dataset


def test_corpus_hash_stability(tmp_path):
    # create two dummy session files
    sdir = tmp_path / "corpora" / "expert" / "sessions"
    sdir.mkdir(parents=True)
    f1 = sdir / "demo1.actions.json"
    f2 = sdir / "demo2.actions.json"
    payload = {"steps": []}
    f1.write_text(json.dumps(payload), encoding="utf-8")
    f2.write_text(json.dumps(payload), encoding="utf-8")

    per_a, agg_a = hash_corpus_sessions([f1, f2])
    per_b, agg_b = hash_corpus_sessions([f1, f2])
    assert per_a == per_b
    assert agg_a == agg_b


def test_sample_weight_field(tmp_path):
    # minimal log with one expert step (inject source='expert')
    log = {
        "steps": [
            {
                "action": {"action": "impute_missing", "column": "col_a"},
                "metadata_before": {
                    "num_rows": 50,
                    "num_columns": 3,
                    "columns": {"col_a": {"missing_pct": 0.1, "n_unique": 5, "skew": 0.2, "dtype": "float64"}},
                    "correlation_matrix": {"col_a": {}},
                },
                "source": "expert"
            }
        ]
    }
    lp = tmp_path / "log.json"
    lp.write_text(json.dumps(log), encoding="utf-8")
    df = build_dataset([str(lp)])
    assert "sample_weight" in df.columns
    import pandas as pd
    sw = pd.to_numeric(df.loc[0, "sample_weight"], errors="coerce")
    assert sw >= 1.0

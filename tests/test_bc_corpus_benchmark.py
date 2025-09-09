import json
from pathlib import Path

from learning.eval.bc_corpus_benchmark import run_benchmark


def _write_log(path: Path, actions):
    steps = []
    for a, col, src in actions:
        step = {
            "action": {"action": a, "column": col},
            "metadata_before": {"columns": {col: {"missing_pct": 0.0, "n_unique": 1, "skew": 0.0, "dtype": "float64"}}, "correlation_matrix": {col: {}}},
        }
        if src:
            step["source"] = src
        steps.append(step)
    path.write_text(json.dumps({"steps": steps}), encoding="utf-8")


def test_bc_corpus_benchmark_schema(tmp_path):
    base_log = tmp_path / "baseline.json"
    corpus_log = tmp_path / "with_corpus.json"
    # baseline: 2 rule actions
    _write_log(base_log, [("impute_missing", "col_a", "rule"), ("scale_standard", "col_b", "rule")])
    # with corpus: add one override action (source bc)
    _write_log(corpus_log, [("impute_missing", "col_a", "rule"), ("scale_standard", "col_b", "bc"), ("impute_missing", "col_c", "bc")])

    out = tmp_path / "bench.json"
    payload = run_benchmark([str(base_log)], [str(corpus_log)], None, str(out))

    assert out.exists()
    assert "baseline" in payload and "with_corpus" in payload and "delta" in payload
    for section in ("baseline", "with_corpus"):
        for k in ("override_precision", "coverage", "over_fire", "n_actions", "n_overrides"):
            assert k in payload[section]
    # delta override precision should be >= 0 because baseline had 0 overrides
    if payload["delta"]["override_precision_pp"] is not None:
        assert payload["delta"]["override_precision_pp"] >= 0

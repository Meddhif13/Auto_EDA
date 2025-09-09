import json
from pathlib import Path
import types

import pandas as pd
import joblib

from planner.hybrid_planner import HybridPlanner
from metadata.metadata_extractor import MetadataExtractor


class DummyModel:
    def __init__(self, classes, mapping):
        self.classes_ = classes
        self._mapping = mapping  # column -> (class_index, prob)

    def predict_proba(self, X):  # X row order aligns with provided features
        import numpy as np
        probs = []
        cols = [c for c in X.columns if c.startswith("column_")]
        # We encoded column names with one-hot; extract active column for each row using max position
        # Simpler: rely on same order passed when building rows (HybridPlanner uses meta columns order)
        for i in range(len(X)):
            # We'll just assign mapping sequentially using provided order stored previously
            col_name = HybridPlannerTestContext.row_order[i]
            if col_name in self._mapping:
                idx, p = self._mapping[col_name]
                row = [0.0] * len(self.classes_)
                row[idx] = p
                # distribute remainder uniformly
                rem = (1 - p) / (len(self.classes_) - 1)
                for j in range(len(self.classes_)):
                    if j != idx:
                        row[j] = rem
                probs.append(row)
            else:
                # uniform
                probs.append([1.0 / len(self.classes_)] * len(self.classes_))
        return probs


class HybridPlannerTestContext:
    row_order = []  # populated per test


def build_dummy_payload(columns, mapping):
    # classes format: action::column ; we simulate drop_column::col etc.
    classes = [f"drop_column::{c}" for c in columns] + [f"scale_standard::{columns[0]}"]
    model = DummyModel(classes, mapping)
    # minimal feature columns list (planner will reindex fill zeros)
    payload = {"model": model, "columns": []}
    return payload


def test_hybrid_no_model(tmp_path):
    df = pd.DataFrame({"a": [1, 2, 2, 2], "b": [10, 11, 12, 13]})
    meta = MetadataExtractor(df).extract()
    planner = HybridPlanner(bc_model_path=None, threshold=0.1)
    acts = planner.decide(meta)
    # All actions should have source=rule (except potential calibration_info)
    for a in acts:
        if a.get("action") == "calibration_info":
            continue
        assert a.get("source") == "rule"


def test_hybrid_override(tmp_path, monkeypatch):
    df = pd.DataFrame({"id": [1, 2, 3, 4], "x": [0, 0, 0, 0], "y": [1, 2, 3, 4]})
    meta = MetadataExtractor(df).extract()
    columns = list(meta["columns"].keys())
    HybridPlannerTestContext.row_order = columns
    # mapping: choose to override one column (e.g., y) with a high-prob action different from rule
    mapping = {columns[-1]: (0, 0.95)}  # high prob for first class (drop_column::y)
    payload = build_dummy_payload(columns, mapping)
    model_path = tmp_path / "dummy.pkl"
    joblib.dump(payload, model_path)
    planner = HybridPlanner(bc_model_path=str(model_path), threshold=0.6)
    acts = planner.decide(meta)
    overridden = [a for a in acts if a.get("source") == "bc"]
    assert overridden, "Expected at least one BC override at high confidence"
    for a in overridden:
        assert a.get("confidence") and a["confidence"] >= 0.6


def test_hybrid_tau_one_no_override(tmp_path):
    """When τ=1.0 the BC model cannot override (probabilities < 1) so all sources remain rule."""
    import pandas as pd, joblib
    df = pd.DataFrame({"id": [1,2,3,4], "v": [10,11,12,13]})
    meta = MetadataExtractor(df).extract()
    columns = list(meta["columns"].keys())
    HybridPlannerTestContext.row_order = columns
    # High prob but below 1.0 so should NOT override with tau=1.0
    mapping = {columns[-1]: (0, 0.99)}
    payload = build_dummy_payload(columns, mapping)
    model_path = tmp_path / "dummy_tau_one.pkl"
    joblib.dump(payload, model_path)
    planner = HybridPlanner(bc_model_path=str(model_path), threshold=1.0)
    acts = planner.decide(meta)
    assert all(a.get("source") == "rule" or a.get("action") == "calibration_info" for a in acts)


def test_hybrid_same_action_confidence(tmp_path):
    """BC predicts the *same* action as rules: expect no override (source=rule) but confidence filled."""
    import pandas as pd
    df = pd.DataFrame({"const": [1, 1, 1, 1], "val": [1, 2, 3, 4]})
    meta = MetadataExtractor(df).extract()
    columns = list(meta["columns"].keys())
    HybridPlannerTestContext.row_order = columns

    # Rule engine will drop 'const' (single unique). BC also predicts drop_column::const with high prob.
    mapping = {"const": (0, 0.9)}
    classes = [f"drop_column::{c}" for c in columns]

    class DummyModel:
        def __init__(self, classes, mapping):
            self.classes_ = classes
            self._mapping = mapping
        def predict_proba(self, X):
            probs = []
            for i in range(len(X)):
                col_name = HybridPlannerTestContext.row_order[i]
                if col_name in self._mapping:
                    idx, p = self._mapping[col_name]
                    row = [0.0] * len(self.classes_)
                    row[idx] = p
                    rem = (1 - p) / (len(self.classes_) - 1)
                    for j in range(len(self.classes_)):
                        if j != idx:
                            row[j] = rem
                    probs.append(row)
                else:
                    probs.append([1.0 / len(self.classes_)] * len(self.classes_))
            return probs
    payload = {"model": DummyModel(classes, mapping), "columns": []}
    planner = HybridPlanner(bc_model_path=None, threshold=0.6)
    planner.model_payload = payload  # inject directly
    acts = planner.decide(meta)
    const_action = next(a for a in acts if a.get("column") == "const" and a.get("action") == "drop_column")
    # Should NOT be source bc because action unchanged
    assert const_action.get("source") == "rule"
    assert const_action.get("confidence") and const_action["confidence"] >= 0.6


def test_hybrid_short_proba_rows(tmp_path):
    """Model returns fewer probability rows than columns (edge case) -> planner should not crash."""
    import pandas as pd
    df = pd.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6], "c": [7, 8, 9]})
    meta = MetadataExtractor(df).extract()
    columns = list(meta["columns"].keys())
    HybridPlannerTestContext.row_order = columns
    classes = [f"drop_column::{c}" for c in columns]

    class DummyModelShort:
        def __init__(self, classes):
            self.classes_ = classes
        def predict_proba(self, X):
            n = len(self.classes_)
            return [[1.0 / n] * n]  # only one row
    payload = {"model": DummyModelShort(classes), "columns": []}
    planner = HybridPlanner(bc_model_path=None, threshold=0.5)
    planner.model_payload = payload
    acts = planner.decide(meta)
    # All actions should have source=rule (no overrides) and confidence either None or filled only when prediction matched its row.
    for a in acts:
        if a.get("action") == "calibration_info":
            continue
        assert a.get("source") == "rule"


def test_hybrid_base_action_fallback(tmp_path, monkeypatch):
    """When model emits base action (no '::'), planner can project to current column if flag enabled."""
    import pandas as pd
    df = pd.DataFrame({"a": [0,1,2], "b": [1,2,3]})
    meta = MetadataExtractor(df).extract()
    columns = list(meta["columns"].keys())
    HybridPlannerTestContext.row_order = columns

    class DummyBaseLabelModel:
        def __init__(self):
            self.classes_ = ["drop_column", "encode_one_hot"]
        def predict_proba(self, X):
            # Always prefer drop_column with 0.9 prob
            n = len(self.classes_)
            return [[0.9] + [0.1/(n-1)]*(n-1) for _ in range(len(X))]

    payload = {"model": DummyBaseLabelModel(), "columns": []}
    planner = HybridPlanner(bc_model_path=None, threshold=0.8)
    planner.model_payload = payload
    # Enable fallback flag at runtime
    planner.base_action_fallback = True
    acts = planner.decide(meta)
    # Expect at least one override to drop_column with source=bc given prob 0.9 >= 0.8
    assert any(a.get("source") == "bc" and a.get("action") == "drop_column" for a in acts if a.get("action") != "calibration_info")
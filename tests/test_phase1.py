import pandas as pd
import numpy as np
import pytest
from sklearn.preprocessing import RobustScaler
from metadata.metadata_extractor import MetadataExtractor
from thinker.rule_engine import ThinkerRuleEngine
from worker.action_executor import ActionExecutor


def test_metadata_extractor_basic():
    df = pd.DataFrame(
        {"a": [1, 2, 3, 4], "b": [None, None, None, None], "c": ["x", "y", "x", "y"]}
    )
    meta = MetadataExtractor(df).extract()
    assert meta["num_rows"] == 4
    assert meta["num_columns"] == 3
    assert meta["columns"]["a"]["dtype"].startswith("int")
    assert pytest.approx(meta["columns"]["a"]["mean"]) == 2.5
    assert meta["columns"]["b"]["missing_pct"] == 1.0
    assert meta["columns"]["c"]["n_unique"] == 2


from scipy.stats import yeojohnson


def test_thinker_rules_and_executor_flow():
    values = np.logspace(0, 4, 50)
    df = pd.DataFrame({"num": values, "const": [42] * 50})
    meta = MetadataExtractor(df).extract()
    thinker = ThinkerRuleEngine()
    actions = thinker.decide(meta)
    acts = {f"{a['action']}_{a['column']}" for a in actions if a.get('action') != 'calibration_info'}
    assert "yeo_johnson_transform_num" in acts
    assert "scale_robust_num" in acts
    assert "drop_column_const" in acts

    executor = ActionExecutor()
    df2 = executor.apply_actions(df, actions)
    # 'const' dropped, 'num' transformed via log1p then scaled
    assert "const" not in df2.columns
    expected, _ = yeojohnson(pd.Series(values))
    scaler = RobustScaler()
    expected_scaled = scaler.fit_transform(expected.reshape(-1, 1)).ravel()
    assert np.allclose(np.asarray(df2["num"].values, dtype=float), expected_scaled)


def test_correlation_rule():
    base = [1, 2, 3, 4]
    df = pd.DataFrame(
        {
            "x": base,
            "y": [v * 10 for v in base],  # perfect correlation with x
            "z": [1, 0, 1, 0],  # uncorrelated with x or y
        }
    )
    meta = MetadataExtractor(df).extract()
    thinker = ThinkerRuleEngine()
    actions = thinker.decide(meta)
    dropped = {a["column"] for a in actions if a["action"] == "drop_column"}

    # Must drop either x or y (they're correlated), but not z
    assert {"x", "y"} & dropped, "One of x or y should be dropped"
    assert "z" not in dropped, f"z should not be dropped but was: {dropped}"

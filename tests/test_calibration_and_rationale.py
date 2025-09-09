import pandas as pd

from metadata.metadata_extractor import MetadataExtractor
from thinker.rule_engine import ThinkerRuleEngine


def test_calibration_info_present_and_logged():
    # Small dataset triggers 'small' regime adjustments
    df = pd.DataFrame({"a": [1, None, 3, 4], "b": [1, 2, 3, 4]})
    meta = MetadataExtractor(df).extract()
    actions = ThinkerRuleEngine().decide(meta)
    # First action should be calibration_info with regime small or baseline depending on thresholds
    calib = next((a for a in actions if a.get("action") == "calibration_info"), None)
    assert calib is not None, "Calibration info action missing"
    params = calib.get("params", {})
    assert "regime" in params
    assert "dataset_size" in params


def test_rationale_fields_present():
    df = pd.DataFrame({
        "col1": [1, 2, None, 4, 5, 6],
        "col2": [1, 1, 1, 1, 1, 1],  # constant -> drop
    })
    meta = MetadataExtractor(df).extract()
    actions = ThinkerRuleEngine().decide(meta)
    # Exclude calibration pseudo action
    real_actions = [a for a in actions if a["action"] != "calibration_info"]
    assert any(a.get("rationale") for a in real_actions), "No rationale fields found"
    # The drop for col2 should contain 'single unique value'
    drop_col2 = next((a for a in real_actions if a["action"] == "drop_column" and a.get("column") == "col2"), None)
    if drop_col2:
        assert "single unique value" in drop_col2.get("rationale", "")


def test_missing_indicators_emitted():
    df = pd.DataFrame({
        "num": [1.0, None, 3.0, 4.0],
        "cat": ["a", None, "b", "c"],
    })
    meta = MetadataExtractor(df).extract()
    actions = ThinkerRuleEngine().decide(meta)
    # Ensure indicator actions appear AFTER imputations
    impute_indices = [i for i,a in enumerate(actions) if a["action"] in ("impute_missing", "impute_mode")]
    indicator_indices = [i for i,a in enumerate(actions) if a["action"] == "add_indicator"]
    assert indicator_indices, "No add_indicator actions emitted"
    assert all(any(ii > im for im in impute_indices) for ii in indicator_indices), "Indicator before imputation"

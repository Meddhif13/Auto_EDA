import pandas as pd
import numpy as np
from research.synth_encode_scale import generate_encode_scale_csv
from thinker.rule_engine import ThinkerRuleEngine
from metadata.metadata_extractor import MetadataExtractor
from worker.action_executor import ActionExecutor


def test_synth_encode(tmp_path):
    out = tmp_path / "enc.csv"
    generate_encode_scale_csv(output=str(out))
    df = pd.read_csv(out)
    meta = MetadataExtractor(df).extract()
    thinker = ThinkerRuleEngine()
    actions = thinker.decide(meta)
    acts = {(a["action"], a["column"]) for a in actions if a.get("action") != "calibration_info"}
    assert ("encode_one_hot", "category_col") in acts

    executor = ActionExecutor()
    df2 = executor.apply_actions(df, actions)
    for color in ["red", "blue", "green"]:
        assert f"category_col_{color}" in df2.columns
    assert "category_col" not in df2.columns


def test_synth_scale(tmp_path):
    out = tmp_path / "scale.csv"
    generate_encode_scale_csv(rows=20, output=str(out))
    df = pd.read_csv(out)
    meta = MetadataExtractor(df).extract()
    thinker = ThinkerRuleEngine()
    actions = thinker.decide(meta)
    acts = {(a["action"], a["column"]) for a in actions if a.get("action") != "calibration_info"}
    assert ("scale_standard", "value") in acts

    executor = ActionExecutor()
    df2 = executor.apply_actions(df, actions)
    col = df2["value"]
    assert abs(col.mean()) < 1e-6
    assert abs(col.std(ddof=0) - 1) < 1e-6

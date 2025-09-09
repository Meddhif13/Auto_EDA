import pandas as pd
from research.synth_missing import generate_missing_csv
from thinker.rule_engine import ThinkerRuleEngine
from metadata.metadata_extractor import MetadataExtractor


def test_synth_missing(tmp_path):
    out = tmp_path / "demo.csv"
    generate_missing_csv(output=str(out))
    df = pd.read_csv(out)
    missing_pct = df["col_with_40pct_missing"].isna().mean()
    assert abs(missing_pct - 0.4) < 0.01

    meta = MetadataExtractor(df).extract()
    thinker = ThinkerRuleEngine()
    actions = thinker.decide(meta)
    actions_set = {(a["action"], a["column"]) for a in actions if a.get("action") != "calibration_info"}
    assert ("drop_column", "col_with_40pct_missing") in actions_set

import pandas as pd
from research.synth_skew import generate_skew_csv
from thinker.rule_engine import ThinkerRuleEngine
from metadata.metadata_extractor import MetadataExtractor


def test_synth_skew(tmp_path):
    out = tmp_path / "skew.csv"
    generate_skew_csv(output=str(out))
    df = pd.read_csv(out)
    assert df['skewed_col'].skew() > 1.0

    meta = MetadataExtractor(df).extract()
    thinker = ThinkerRuleEngine()
    actions = thinker.decide(meta)
    actions_set = {(a['action'], a['column']) for a in actions if a.get('action') != 'calibration_info'}
    assert ('log_transform', 'skewed_col') in actions_set

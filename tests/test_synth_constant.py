import pandas as pd
from research.synth_constant import generate_constant_csv
from thinker.rule_engine import ThinkerRuleEngine
from metadata.metadata_extractor import MetadataExtractor


def test_synth_constant(tmp_path):
    out = tmp_path / "constant.csv"
    generate_constant_csv(output=str(out))
    df = pd.read_csv(out)
    assert df['constant_col'].nunique() == 1

    meta = MetadataExtractor(df).extract()
    thinker = ThinkerRuleEngine()
    actions = thinker.decide(meta)
    actions_set = {(a['action'], a['column']) for a in actions if a.get('action') != 'calibration_info'}
    assert ('drop_column', 'constant_col') in actions_set

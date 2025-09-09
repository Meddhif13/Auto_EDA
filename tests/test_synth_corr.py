import pandas as pd
from research.synth_corr import generate_corr_csv
from thinker.rule_engine import ThinkerRuleEngine
from metadata.metadata_extractor import MetadataExtractor


def test_synth_corr(tmp_path):
    out = tmp_path / "corr.csv"
    generate_corr_csv(output=str(out))
    df = pd.read_csv(out)
    assert df.corr().iloc[0,1] > 0.95

    meta = MetadataExtractor(df).extract()
    thinker = ThinkerRuleEngine()
    actions = thinker.decide(meta)
    drops = [a['column'] for a in actions if a['action'] == 'drop_column']
    assert 'y' in drops

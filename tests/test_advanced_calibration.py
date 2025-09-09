import pandas as pd
from metadata.metadata_extractor import MetadataExtractor
from thinker.rule_engine import ThinkerRuleEngine


def build_df(rows=300, missing_frac=0.05):
    import numpy as np
    n = rows
    data = {
        'a': list(range(n)),
        'b': [None if (i % int(1/ missing_frac) == 0) else i for i in range(n)],
        'c': [i % 3 for i in range(n)],
    }
    return pd.DataFrame(data)


def test_strategies_applied_and_logged():
    df = build_df(rows=120, missing_frac=0.25)  # triggers small-ish + sparsity high
    meta = MetadataExtractor(df).extract()
    actions = ThinkerRuleEngine().decide(meta)
    calib = next(a for a in actions if a.get('action') == 'calibration_info')
    params = calib['params']
    assert 'strategies' in params and params['strategies'], 'Per-strategy contributions missing'
    # Ensure at least one threshold change recorded
    changes = params.get('changes', {})
    assert any(k in changes for k in ('missing_threshold','skew_threshold','correlation_threshold'))


def test_drift_cap_respected():
    # Construct extreme metadata to attempt stacking multipliers
    df = build_df(rows=100000, missing_frac=0.30)  # large + high sparsity
    meta = MetadataExtractor(df).extract()
    engine = ThinkerRuleEngine()
    base_missing = engine.rules['missing_threshold']
    actions = engine.decide(meta)
    calib = next(a for a in actions if a.get('action') == 'calibration_info')
    new_missing = calib['params']['changes']['missing_threshold'][1] if 'missing_threshold' in calib['params']['changes'] else base_missing
    # Max drift is 25%
    assert new_missing <= base_missing * 1.25 + 1e-8


def test_cardinality_adjustment_included():
    # Create many low-card categorical columns to trigger increase
    rows = 300
    import numpy as np
    df = pd.DataFrame({f'cat{i}': np.random.choice(['x','y'], size=rows) for i in range(12)})
    meta = MetadataExtractor(df).extract()
    actions = ThinkerRuleEngine().decide(meta)
    calib = next(a for a in actions if a.get('action') == 'calibration_info')
    strategies = calib['params'].get('strategies', [])
    # Look for cardinality factor present (even if neutral)
    found = any(s['strategy']=='cardinality' for s in strategies)
    assert found, 'Cardinality strategy missing'

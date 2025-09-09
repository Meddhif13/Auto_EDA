import numpy as np
import pandas as pd

from metadata.metadata_extractor import MetadataExtractor
from thinker.rule_engine import ThinkerRuleEngine


def test_robust_scaling_and_yeojohnson(tmp_path):
    rng = np.random.default_rng(0)
    a = np.arange(100, dtype=float)
    a[-1] = 1000  # introduce a strong outlier
    b = rng.lognormal(mean=0, sigma=2, size=100)
    df = pd.DataFrame({"a": a, "b": b})
    meta = MetadataExtractor(df).extract()
    engine = ThinkerRuleEngine()
    actions = engine.decide(meta)
    acts = {(a["action"], a["column"]) for a in actions if a.get("action") != "calibration_info"}
    assert ("scale_robust", "a") in acts
    assert ("yeo_johnson_transform", "b") in acts


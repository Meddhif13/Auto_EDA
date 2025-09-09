import pandas as pd

from metadata.metadata_extractor import MetadataExtractor
from thinker.rule_engine import ThinkerRuleEngine
from research.rules.rule_drop_id import RuleDropID


def test_rule_drop_id_class_logs():
    df = pd.DataFrame({"id": range(25), "a": [1] * 25})
    rule = RuleDropID({"uniqueness_threshold": 0.95})
    stats = {"n_unique": 25, "missing_pct": 0.0, "num_rows": 25, "dtype": "int64", "name": "id"}
    assert rule.condition(stats)
    log: list[dict] = []
    df2 = rule.action(df, "id", log)
    assert "id" not in df2.columns
    assert log == [{"rule_id": "R15", "action": "drop_id", "column": "id"}]


def test_engine_drops_id_and_skips_encoding():
    df = pd.DataFrame({"id": range(100), "cat": ["a", "b"] * 50})
    meta = MetadataExtractor(df).extract()
    actions = ThinkerRuleEngine().decide(meta)
    # Skip non-executable calibration entry
    real = [a for a in actions if a.get("action") != "calibration_info"]
    id_actions = [a for a in real if a.get("column") == "id" and a.get("action") == "drop_column"]
    assert len(id_actions) == 1
    # R15 rationale now uses uniqueness pattern message, accept either legacy or new pattern
    rationale = id_actions[0].get("rationale", "")
    assert (
        "single unique value" in rationale
        or "missing_pct" in rationale
        or rationale.startswith("R15 uniqueness")
    )
    assert all(a.get("column") != "id" or a.get("action") == "drop_column" for a in real)


def test_threshold_respected():
    vals = list(range(94)) + [0] * 6
    df = pd.DataFrame({"almost": vals})
    meta = MetadataExtractor(df).extract()
    actions = ThinkerRuleEngine().decide(meta)
    dropped = {a.get("column") for a in actions if a.get("action") == "drop_column"}
    assert "almost" not in dropped

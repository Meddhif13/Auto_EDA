import pandas as pd
import joblib

from planner.hybrid_planner import HybridPlanner
from metadata.metadata_extractor import MetadataExtractor


def test_temperature_calibration_applied(tmp_path):
    # Build small dummy model payload with simple predict_proba behaviour
    class TempModel:
        def __init__(self):
            self.classes_ = ["drop_column::a", "scale_standard::a"]
        def predict_proba(self, X):
            # two rows, biased distribution
            return [[0.8, 0.2]] * len(X)
    payload = {"model": TempModel(), "columns": [] , "calibration": {"temperature": 2.0}}
    df = pd.DataFrame({"a": [1,2,3,4], "b": [1,1,1,1]})
    meta = MetadataExtractor(df).extract()
    # Instantiate planner without model path then inject payload directly to bypass pickling of local class
    planner = HybridPlanner(bc_model_path=None, threshold=0.5)
    planner.model_payload = payload
    planner._init_calibration_mapper()
    acts = planner.decide(meta)
    # Confidence should be derived from calibrated probabilities; with T>1 distribution flattens
    confidences = []
    for a in acts:
        c = a.get("confidence")
        if c is None:
            continue
        try:
            confidences.append(float(c))
        except Exception:
            continue
    assert confidences, "Expected at least one confidence value"
    # Original prob was 0.8; after temperature scaling >1 should reduce peak prob below 0.8
    assert any(c < 0.8 for c in confidences)

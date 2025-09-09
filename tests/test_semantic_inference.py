import numpy as np
import pandas as pd

from metadata.metadata_extractor import MetadataExtractor


def test_numeric_id_detected_as_categorical_code():
    # non-consecutive integer codes should be labelled as categorical
    df = pd.DataFrame({"id": [10, 20, 30, 40] * 5, "val": np.arange(20)})
    meta = MetadataExtractor(df).extract()
    assert meta["columns"]["id"]["semantic_type"] == "categorical_code"


def test_small_ordinal_treated_as_numeric():
    df = pd.DataFrame({"rating": [1, 2, 3, 4, 5] * 10})
    meta = MetadataExtractor(df).extract()
    assert meta["columns"]["rating"]["semantic_type"] == "int"


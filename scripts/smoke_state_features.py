import sys
import pandas as pd
from learning.state_features import column_features_v2, derive_dataset_features, to_feature_matrix
import json


def main():
    if len(sys.argv) < 2:
        print("Usage: python scripts/smoke_state_features.py <csv>")
        sys.exit(1)
    csv = sys.argv[1]
    df = pd.read_csv(csv)
    rows = [column_features_v2(df, c) for c in df.columns]
    rows = derive_dataset_features(rows)
    # Load schema feature names
    import json
    with open("learning/feature_schema.json", "r", encoding="utf-8") as f:
        schema = json.load(f)
    feats = [f["name"] for f in schema["features"]]
    X = to_feature_matrix(rows, feats)
    print("rows:", len(rows), "cols:", X.shape[1])
    print(X.head().to_string())
    print(json.dumps(rows[0], indent=2) if rows else "{}")


if __name__ == "__main__":
    main()

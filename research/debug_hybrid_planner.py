from planner.hybrid_planner import HybridPlanner
from metadata.metadata_extractor import MetadataExtractor
import pandas as pd, joblib, pathlib, tempfile

if __name__ == '__main__':
    df = pd.DataFrame({"id": [1,2,3,4], "x": [0,0,0,0], "y": [1,2,3,4]})
    meta = MetadataExtractor(df).extract()
    columns = list(meta['columns'].keys())
    class DummyModel:
        def __init__(self, classes, mapping):
            self.classes_ = classes
            self._mapping = mapping
        def predict_proba(self, X):
            probs = []
            for i in range(len(X)):
                col_name = columns[i]
                if col_name in self._mapping:
                    idx, p = self._mapping[col_name]
                    row = [0.0]*len(self.classes_)
                    row[idx]=p
                    rem=(1-p)/(len(self.classes_)-1)
                    for j in range(len(self.classes_)):
                        if j!=idx: row[j]=rem
                    probs.append(row)
                else:
                    probs.append([1.0/len(self.classes_)]*len(self.classes_))
            return probs
    mapping={columns[-1]:(0,0.95)}
    classes=[f"drop_column::{c}" for c in columns]+[f"scale_standard::{columns[0]}"]
    model=DummyModel(classes,mapping)
    payload={'model':model,'columns':[]}  # empty feature list
    path=pathlib.Path(tempfile.gettempdir())/ 'dummy_hybrid.pkl'
    joblib.dump(payload,path)
    planner=HybridPlanner(bc_model_path=str(path), threshold=0.6)
    print('Rule actions:')
    for a in planner.rule_engine.decide(meta):
        print(a)
    print('\nPredictions:')
    print(planner._predict_actions(meta))
    print('\nDecisions:')
    for a in planner.decide(meta):
        print(a)

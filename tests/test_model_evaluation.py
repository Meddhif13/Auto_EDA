import sys, subprocess, json
from pathlib import Path


def _write_dataset(path: Path, rows, with_segment=True):
    # rows: list of (f1,f2,label,segment?)
    if with_segment:
        path.write_text("f1,f2,label,segment\n" + "\n".join([f"{r[0]},{r[1]},{r[2]},{r[3]}" for r in rows]), encoding="utf-8")
    else:
        path.write_text("f1,f2,label\n" + "\n".join([f"{r[0]},{r[1]},{r[2]}" for r in rows]), encoding="utf-8")


def _train_model(tmp_path: Path, data_rows, model_name: str):
    train_csv = tmp_path / f"train_{model_name}.csv"
    val_csv = tmp_path / f"val_{model_name}.csv"
    _write_dataset(train_csv, data_rows, with_segment=False)
    _write_dataset(val_csv, data_rows, with_segment=False)
    model_out = tmp_path / f"{model_name}.pkl"
    metrics_out = tmp_path / f"{model_name}_metrics.json"
    cfg = tmp_path / "cfg.yaml"
    if not cfg.exists():
        cfg.write_text("version: '1.0.0'\n", encoding="utf-8")
    subprocess.run([sys.executable, "learning/model.py", "--train", str(train_csv), "--val", str(val_csv), "--model-out", str(model_out), "--metrics-out", str(metrics_out), "--config", str(cfg)], check=True)
    sidecar = model_out.with_suffix('.sidecar.json')
    return model_out, sidecar


def test_evaluation_regression_blocked(tmp_path):
    rows = [(1,2,'a','expert'), (2,3,'a','user'), (3,4,'a','synthetic'), (4,5,'b','expert'), (5,6,'b','user'), (6,7,'b','synthetic')]
    model_a, sidecar_a = _train_model(tmp_path, rows, "modelA")
    # evaluation dataset identical to training – expect high accuracy
    eval_csv = tmp_path / "eval.csv"
    _write_dataset(eval_csv, rows)
    out_json_a = tmp_path / "evalA.json"
    rc_a = subprocess.run([sys.executable, "scripts/evaluate_model.py", "--model-path", str(model_a), "--sidecar", str(sidecar_a), "--eval-csv", str(eval_csv), "--output-json", str(out_json_a)], text=True)
    assert rc_a.returncode == 0
    # Train second model (same data) but simulate regression via noise flag
    model_b, sidecar_b = _train_model(tmp_path, rows, "modelB")
    out_json_b = tmp_path / "evalB.json"
    rc_b = subprocess.run([sys.executable, "scripts/evaluate_model.py", "--model-path", str(model_b), "--sidecar", str(sidecar_b), "--eval-csv", str(eval_csv), "--output-json", str(out_json_b), "--active-sidecar", str(sidecar_a), "--tolerance-drop", "0.0", "--simulate-noise"], text=True)
    assert rc_b.returncode == 2  # regression blocked
    eval_b = json.loads(out_json_b.read_text(encoding='utf-8'))
    assert eval_b["regression_blocked"] is True


def test_feature_schema_mismatch_abort(tmp_path):
    # First model with columns f1,f2
    rows_base = [(1,2,'a','expert'), (2,3,'b','user')]
    model_a, sidecar_a = _train_model(tmp_path, rows_base, "schemaA")
    eval_csv = tmp_path / "eval_schema.csv"
    _write_dataset(eval_csv, rows_base)
    subprocess.run([sys.executable, "scripts/evaluate_model.py", "--model-path", str(model_a), "--sidecar", str(sidecar_a), "--eval-csv", str(eval_csv), "--output-json", str(tmp_path / 'evalA.json')], check=True)

    # Second model with added noise column f3 so feature set changes
    rows_b = [(1,2,'a','expert'), (2,3,'b','user')]
    # Create modified CSVs including new column for training second model
    train_b = tmp_path / "train_schemaB.csv"
    val_b = tmp_path / "val_schemaB.csv"
    train_b.write_text("f1,f2,f3,label\n1,2,9,a\n2,3,8,b\n", encoding='utf-8')
    val_b.write_text("f1,f2,f3,label\n1,2,7,a\n2,3,6,b\n", encoding='utf-8')
    model_b = tmp_path / "schemaB.pkl"
    metrics_b = tmp_path / "schemaB_metrics.json"
    cfg = tmp_path / "cfg.yaml"
    subprocess.run([sys.executable, "learning/model.py", "--train", str(train_b), "--val", str(val_b), "--model-out", str(model_b), "--metrics-out", str(metrics_b), "--config", str(cfg)], check=True)
    sidecar_b = model_b.with_suffix('.sidecar.json')

    # Evaluate new model against baseline sidecar (should block with code 3 because eval csv lacks f3)
    rc = subprocess.run([sys.executable, "scripts/evaluate_model.py", "--model-path", str(model_b), "--sidecar", str(sidecar_b), "--eval-csv", str(eval_csv), "--output-json", str(tmp_path / 'evalB.json'), "--active-sidecar", str(sidecar_a)], text=True)
    assert rc.returncode == 3
    # Allow schema change -> should succeed once evaluation dataset includes new column f3 (fill value scenario)
    eval_with_f3 = tmp_path / "eval_schema_with_f3.csv"
    eval_with_f3.write_text("f1,f2,f3,label,segment\n1,2,5,a,expert\n2,3,6,b,user\n", encoding='utf-8')
    rc2 = subprocess.run([sys.executable, "scripts/evaluate_model.py", "--model-path", str(model_b), "--sidecar", str(sidecar_b), "--eval-csv", str(eval_with_f3), "--output-json", str(tmp_path / 'evalB_allow.json'), "--active-sidecar", str(sidecar_a), "--allow-schema-change"], text=True)
    assert rc2.returncode in (0,2)  # depending on accuracy it might or might not regress
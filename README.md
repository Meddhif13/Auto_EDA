# Hybrid, Rule-Guided Auto-EDA (Research Prototype)

Safe, explainable Automated EDA that combines a transparent rule engine with a learned policy (behaviour cloning; optional GAIL) under a precisionâ€‘first hybrid gate. Every action is logged with rationale and provenance; calibration adapts thresholds to dataset regimes while preserving guardrails.

## Overview
- Hybrid planner: rules are primary; the learned policy may override only when confidence and guardrails agree.
- Explainability: perâ€‘step rationale, source attribution, and full provenance in JSON logs.
- Calibration: bounded, strategyâ€‘aware threshold adaptation; veto telemetry for audit.
- Reproducibility: config, featureâ€‘schema, and corpus hashing; optional model registry sidecars.
- Benchmarking: evaluation against groundâ€‘truth templates for real and synthetic datasets.

## Key Components
- Rule Engine: `thinker/rule_engine.py` with thresholds in `config/eda_rules.yaml`.
- Hybrid Planner: `planner/hybrid_planner.py` for gating and overrides.
- Metadata Extraction: `metadata/metadata_extractor.py` (profiling, correlations, types).
- Imitation Learning: `learning/` (BC baselines; GAIL utilities for research).
- Reporting: `reports/generate_report.py` (session reports) and `reports/final_report/` (curated results).
- Data & Truths: `stress_data/real/` CSVs and `ground_truth_templates/real/` YAMLs.

## Installation
- Python 3.11 recommended.
- Create a virtual environment and install dependencies:
  ```bash
  pip install -r requirements.txt
  ```
- Optional (for training GAIL/RL experiments): install PyTorch per your platform.

## Quickstart
- Run the hybrid pipeline on a sample dataset (prints the path to the session log):
  ```bash
  python research/run_pipeline_hybrid.py stress_data/real/adult.csv --partial-correlations --stream-log
  ```
- Generate a concise session report from Python (Markdown to file):
  ```bash
  python - << 'PY'
  from pathlib import Path
  from reports.generate_report import generate
  log = max(Path('logs').glob('*.json'), key=lambda p: p.stat().st_mtime)
  payload = generate(str(log), config_path='config/eda_rules.yaml')
  Path('reports/latest.md').write_text(payload['markdown'], encoding='utf-8')
  print('Wrote reports/latest.md')
  PY
  ```
- Evaluate ruleâ€‘only vs hybrid against a ground truth:
  ```bash
  python research/evaluate_hybrid.py stress_data/real/adult.csv ground_truth_templates/real/adult.yaml --out reports/hybrid_eval.json
  ```

## Results
- Curated figures, tables, and summary JSON live in `reports/final_report/`.
- Executive summaries and run configurations are under `reports/`.

## Reproducibility & Governance
- Hashes: configuration, feature schema, and corpus hashes embedded in artifacts.
- Registry: optional model registration and verification (`scripts/register_model.py`, `scripts/verify_model_registry.py`).
- Logs: canonical JSON with source, confidence, overridden action, and calibration info.

## Citing
If this work is useful in academic or industrial settings, please cite the repository. A formal paper/manuscript is in preparation.

## Support
Issues and discussions are welcome. For questions, please open an issue in this repository.


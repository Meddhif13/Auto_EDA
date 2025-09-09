# Mémoire: Hybrid, Rule‑Guided Auto‑EDA with Imitation Learning

A production‑minded research prototype for safe, explainable Automated EDA. The system combines a transparent rule engine with a learned policy (behaviour cloning, optional GAIL) under a precision‑first hybrid gate. Every action is logged with rationale and provenance; calibration adapts thresholds to dataset regimes while preserving guardrails.

— Minimal public artifacts —
- Final report: `reports/final_report/` (figures, tables, unified JSON)
- Architecture overview: `docs/architecture_overview.md`
- Project summary: `docs/final_state.md`

## Highlights
- Rule engine (R1–R15) with human‑readable rationales and adaptive calibration
- Hybrid planner: rules remain primary; learned policy may override with confidence and safeguards
- Expert‑corpus backed behaviour cloning; advisory evaluation for GAIL
- Reproducibility: config hashing, feature schema hash, corpus hash; optional signed sidecars
- Scales to “wide” datasets via sparse correlations and compact streaming logs

## Architecture (at a glance)
- Rules: YAML‑configurable thresholds (missingness, skew, correlation, cardinality), with strategy‑based calibration and bounded drift
- Learned policy: per‑column features → class probabilities; hybrid gate enforces confidence τ and guardrails
- Logging: canonical JSON with per‑step provenance (source, confidence, original_action on overrides)
- Plugins: user‑defined rules via lightweight callable interface (`plugins/*.py`)

See `docs/architecture_overview.md` for diagrams of the pipeline, gating, and governance.

## Quickstart
Python 3.11; create a virtualenv and install the requirements.

Run the thesis pipeline on a demo CSV (rule‑only or hybrid if a BC model is present):

```bash
python research/run_pipeline_hybrid.py stress_data/demo_missing.csv
```

Generate a session report (Markdown + JSON):

```bash
python reports/generate_report.py logs/<session>.json --config config/eda_rules.yaml --out-markdown reports/latest.md --out-json reports/latest.json
```

Evaluate rule vs hybrid against a ground truth:

```bash
python research/evaluate_hybrid.py stress_data/demo_corr.csv ground_truth_templates/demo_corr.yaml --out reports/hybrid_eval.json
```

For a one‑command end‑to‑end run, see `docs/final_state.md` (Quickstart section).

## Results (executive summary)
- Bench harness and curated figures live in `reports/final_report/`.
- Metrics table and plots reflect the hybrid planner operating under precision‑first constraints.
- Advisory GAIL remains disabled until precision improves; BC provides stable signals and safe overrides per τ.

## How it works
1) Lightweight profiling infers semantic types and summary stats per column.
2) Rules propose actions (impute, scale robustly, Yeo–Johnson on skew, drop identifiers, etc.) with rationales.
3) The learned policy scores per‑column actions; the hybrid gate applies overrides only when confidence ≥ τ and guardrails pass. Agreeing predictions record confidence but credit the rule (precision‑first).
4) Calibration composes strategy factors (size, sparsity, skew profile, cardinality) under bounded drift and logs a `calibration_info` pseudo action.

## Extensibility
- Plugins: enable `user_rules` in `config/eda_rules.yaml` and add `plugins/custom.py` with `apply(metadata, config, current_actions) -> list[dict]`.
- Models: behaviour‑cloning baselines (HGB/LGBM/CatBoost) with optional calibration; GAIL training utilities included for research.

## Reproducibility & Governance
- Hashes embedded in reports (config, feature schema, corpus); optional append‑only model registry with sidecars and signature verification.
- CI guards (planned): sidecar validation, regression checks, schema compatibility.

## Repository scope
This repository intentionally exposes a minimal, PhD‑style surface: the final report and two curated docs. Internal datasets, large artifacts, and intermediate reports are ignored to keep the public view focused and reproducible.

—
Questions or contributions: open an issue or start a discussion in this repository.
# Automated EDA Benchmark

This repository contains a rule-based exploratory data analysis (EDA) system and
a small benchmark harness.

The planner performs light-weight profiling of each column, inferring semantic
types such as numeric identifiers or ordinal categories.  Based on these
statistics a set of heuristics (R1–R15) proposes preprocessing steps including
missing-value imputation, robust scaling and optional Yeo–Johnson transforms for
highly skewed variables.  Numerical features are imputed with either the mean or
median depending on their skewness (R12) while categorical features use the most
frequent category (R13).  Columns with missing values also receive a companion
``<col>_missing`` indicator (R14) preserving the original NaN locations.  Rule R15
drops identifier-like columns with very high uniqueness.  A lightweight
calibration layer now adapts core thresholds (missing, skew, correlation) to
dataset size and **each logged action includes a human-readable rationale** for
traceability.  Reinforcement-learning and behaviour-cloning baselines are provided
alongside a feedback loop that allows users to approve or reject proposed
actions and update rule thresholds accordingly.

The skew threshold controlling whether R12 chooses the mean or median is
configurable via the ``R12.skew_threshold`` setting in ``config/eda_rules.yaml``.

Rule **R15** detects and removes columns whose ratio of unique non-null values to
total rows exceeds a configurable threshold (default ``0.95``), preventing
overfitting to arbitrary identifiers.

## Advanced Calibration (Milestone 4)

Threshold adaptation is now *strategy-based*. The `calibration` block in
`config/eda_rules.yaml` lists ordered strategies (currently: size, sparsity,
skew_profile, cardinality). Each proposes multiplicative factors for relevant
thresholds; factors are composed then clamped to a maximum absolute drift of
±25% from the original config value (`max_total_drift`). A calibration summary
(`calibration_info` pseudo action) logs:

- dataset_size & regime (backwards-compatible fields)
- per-strategy factor contributions
- final `changes` mapping (before → after per threshold)

Disabling advanced calibration: set `calibration.enabled: false` (reverts to
legacy size-only behavior). Adding a new calibration dimension only requires
implementing a strategy function and referencing it in the `strategies` list.

## Usage

Quickstart (thesis pipeline): see `docs/ThesisQuickstart.md` for a one-command end-to-end run that generates trajectories, trains GAIL, evaluates advisory precision, runs hybrid evaluation across real datasets, and writes an executive summary under `reports/`.

1. **Generate synthetic datasets**
   ```bash
   python scripts/generate_synthetic_datasets.py --outdir datasets/synth
   ```
2. **Run the pipeline** on a CSV file
   ```bash
   python research/run_pipeline.py stress_data/demo_missing.csv
   ```
   A JSON log will be created under `logs/` with the dataset name. The first
   step may contain a `calibration_info` pseudo action summarising adaptive
   threshold adjustments.
3. **Validate actions** against a ground truth YAML
   ```bash
   python research/validate_actions.py logs/*demo_missing*.json ground_truth_templates/example.yaml --output metrics/missing.json
   ```
   The metrics JSON includes coverage and over-fire statistics.
4. **Baseline report**
   Execute `research/baseline_report.ipynb` to reproduce the metrics table for all
   datasets (synthetic and real).

## CI
The GitHub Actions workflow runs the pipeline and validator on all datasets. It
fails if coverage drops below 70% or over-fire exceeds 20% for any dataset.

## Development
Run the test suite with:
```bash
pytest -q
```

## Rule catalogue
To regenerate the Markdown summary of all EDA rules run:

```bash
python research/generate_catalog.py
```
This writes `research/rules_catalog.md` with a timestamped table describing
each rule's trigger, action and rationale.

## Behaviour cloning baseline
To build a dataset from existing logs and train the baseline model:
```bash
python learning/dataset.py --logs logs/*.json --output learning/data
python learning/model.py --train learning/data/train.csv --val learning/data/val.csv \
  --model-out learning/models/bc_v0.pkl --metrics-out learning/models/metrics.json
```
Run the learnt policy on a CSV:
```bash
python research/run_pipeline_bc.py stress_data/demo_missing.csv learning/models/bc_v0.pkl
```

### Imitation learning & diagnostics (Milestone 6)

Utilities to build and diagnose trajectory-derived datasets and train supervised or GAIL policies.

Diagnostics (per-class metrics & confusion matrices; exclude STOP; save JSON report):
```bash
python scripts/diagnose_trajectories.py \
   --trajectories learning/data/trajectories/real_syn_*.jsonl learning/data/trajectories/real_*.jsonl \
   --drop-stop --out reports/diag_traj.json
```

Train supervised baselines (HGB/LGBM/CatBoost) with feature ablation, class weighting, and optional calibration; artifacts saved under --out-dir:
```bash
python learning/imitation/train_supervised_baselines.py \
   --trajectories learning/data/trajectories/real_syn_*.jsonl learning/data/trajectories/real_*.jsonl \
   --out-dir learning/models/supervised_v3 \
   --drop-feature-prefixes dataset_id semantic_type dtype source column_name_hash \
   --drop-stop --class-weight balanced --cv-folds 5 --calibrate sigmoid
```

Train GAIL with minority-class reward scaling and STOP excluded:
```bash
python learning/imitation/train_gail.py \
   --trajectories learning/data/trajectories/real_syn_*.jsonl learning/data/trajectories/real_*.jsonl \
   --out-dir learning/models/gail_v3 \
   --pretrain-epochs 6 --gail-steps 1200 --batch-size 256 \
   --policy-lr 5e-4 --disc-lr 5e-4 --lambda-bc 0.4 \
   --drop-feature-prefixes dataset_id semantic_type dtype source column_name_hash \
   --rare-action-boost 0.8 --drop-stop
```

Outputs:
- `reports/diag_traj.json`: includes actions list, per-class reports, confusion matrices.
- `learning/models/supervised_*`: baseline models (`hgb.joblib`, `lgbm.joblib`, `catboost.joblib`), optional calibrated variants, and `report.json` with per-class metrics.
- `learning/models/gail_*`: `policy.pt`, `discriminator.pt`, and `metrics.json`.

## Imitation Learning Approach (ILAEDA)

This project adopts an imitation‑learning approach to Auto‑EDA inspired by
ILAEDA. We train on expert trajectories and deploy a safety‑first hybrid
planner:

- Behaviour Cloning (BC) to pretrain a policy on expert actions.
- GAIL to refine the policy via adversarial imitation using the same
  per‑column state features.
- Hybrid gating: rules remain the backbone; the learned policy may override
  only when confidence and guardrails agree (per‑action thresholds, margins,
  advisory vetoes).

Why no RL: in our experiments, reward definition for EDA was brittle and did
not lead to safe, consistent gains. The RL code remains archived for reference
but is not part of the recommended pipeline (see `docs/rl_results.md`).

### Installing PyTorch

The reinforcement-learning components depend on [PyTorch](https://pytorch.org). Install a CPU-only build with:

```bash
pip install torch
```

If PyTorch is missing the training and pipeline scripts fall back to dummy models and the metrics in `docs/rl_results.md` remain placeholders.

## Adaptive Threshold Feedback Loop (Milestone 1)

Thresholds (missing, skew, correlation, etc.) now support *bounded*, *smoothed* adaptation driven by user feedback approvals.

Key mechanics:
- Exponential moving average (EMA) of approval ratio per primitive.
- Learning rate (alpha) and per-update relative change cap (delta_cap).
- Absolute min/max bounds and minimum feedback sample requirement.
- Dry-run preview mode (no config write) and audit history file `logs/threshold_history.json`.

Update workflow:
```bash
# Preview adjustments only (no write) + concise table
python research/update_rules_from_feedback.py --dry-run --summary

# Apply bounded updates and show table
python research/update_rules_from_feedback.py --summary
```

Streamlit: Open the "Summary" mode and expand **Adaptive Thresholds** to run an in-app dry-run or apply update and view the last change set.

Audit log structure (excerpt):
```json
{
   "ema": {"missing_threshold": {"ratio": 0.54}},
   "last_change": {"changes": {"missing_threshold": [0.3, 0.315]}}
}
```

To revert: copy the `.bak` file created alongside `eda_rules.yaml` and optionally prune the last history entry.

## Hybrid Planner (Milestone 2)

The hybrid planner combines deterministic rule decisions with a behaviour cloning (BC) model that can *selectively override* low-level actions when sufficiently confident.

Decision cascade:
1. Run the rule engine (R1–R15) to obtain baseline actions (with rationales and calibration info).
2. For each column build a feature row (light metadata signals) and obtain BC class probabilities.
3. If the BC model predicts an alternative action for the **same column** with probability ≥ τ (config threshold), override the rule action. Otherwise keep the rule outcome.
4. Annotate every emitted action (except `calibration_info`) with:
    - `source`: `rule` or `bc`
    - `confidence`: probability for the chosen (or predicted) action (None if no model or below threshold).
    - `original_action`: only present on overrides.

Configuration (`config/eda_rules.yaml`):
```yaml
hybrid:
   enabled: true
   bc_confidence_threshold: 0.60   # τ
   bc_model_path: path/to/bc_model.pkl
```
If `bc_model_path` is null or the file is absent, the planner gracefully reverts to rule-only mode (all actions `source=rule`).

Label remap safeguard: If a model predicts `action::other_column` while evaluating column `y` and a class `action::y` exists, the planner treats it as a valid per-column prediction (covers simple payloads that under-specify column context). Mismatched labels without a per-column analogue are ignored.

Same-action confidence: When BC agrees with the rule (same action) and is above threshold, we **retain** the rule source (precision-first) but record the model confidence for downstream analytics.

Edge cases handled:
- Model absent / disabled → pure rule flow.
- Probability rows < number of columns → truncated without crash.
- List or numpy probability outputs supported.

Streamlit Summary now shows a Hybrid Override Statistics panel (override rate, counts, avg BC confidence, list of overrides) and per-step action provenance (source, confidence, original action).

Calibration hook: a placeholder identity calibration stage exists inside the hybrid planner ready for future Platt / isotonic scaling integration.

Usage:
```bash
python research/run_pipeline_hybrid.py stress_data/demo_missing.csv --model learning/models/bc_v0.pkl
```

## User-Defined Rules (Plugins)

Add new rules without modifying the core engine by enabling plugins in `config/eda_rules.yaml`:

```yaml
user_rules:
  enabled: true
  plugins:
    - "plugins/user_rule_example.py"        # loads 'apply' by default
    # - "plugins/custom.py:my_apply"        # load a named callable
    # - "my_pkg.rules:apply"                # importable module path
  strict: false
```

Plugin callable signature:
`def apply(metadata: dict, config: dict, current_actions: list[dict]) -> list[dict]`.
Return action dicts with `action`, `column`, optional `params`, and `rationale`.
See `plugins/user_rule_example.py` for a template.

## Documentation Hub
- Quickstart: `docs/ThesisQuickstart.md`
- Evolution & Results Index: `docs/EvolutionHub.md`
Output log actions now include `source` & `confidence`. Override rate can be inspected by filtering for `source=="bc"`.

Evaluation & tuning:
```bash
# Evaluate rule vs hybrid metrics (coverage / over_fire / override precision)
python research/evaluate_hybrid.py stress_data/demo_missing.csv ground_truth_templates/example.yaml --bc-model learning/models/bc_v0.pkl --out reports/hybrid_eval.json

# Sweep τ values and optionally update config if improved
python research/tune_hybrid_threshold.py stress_data/demo_missing.csv ground_truth_templates/example.yaml --bc-model learning/models/bc_v0.pkl --grid 0.5 0.6 0.7 0.8 --out reports/hybrid_tau.json --update-config
```
`reports/hybrid_eval.json` fields:
- `rule`, `hybrid`: validation metrics.
- `override_rate`, `override_precision`.
- `net_improvement`: (coverage - over_fire) hybrid minus rule.

Testing: `tests/test_hybrid_planner.py` covers no-model fallback, high-confidence override, same-action confidence retention, truncated probability rows, and probability type robustness.

### Hybrid evaluation and tuning

Evaluate rule vs hybrid metrics (requires a ground-truth YAML):

```bash
python research/evaluate_hybrid.py stress_data/demo_corr.csv ground_truth_templates/demo_corr.yaml --out reports/hybrid_eval_demo_corr.json
```

Sweep τ values and optionally update config:

```bash
python research/tune_hybrid_threshold.py stress_data/demo_corr.csv ground_truth_templates/demo_corr.yaml --grid 0.4 0.6 0.8 --out reports/hybrid_tau_demo_corr.json --update-config
```

## Wide-dataset scalability (sparse correlations + streaming logs)

Very wide datasets (hundreds to thousands of columns) can make full O(p²) correlation infeasible and produce oversized logs. The hybrid runner includes scalable options that preserve log compatibility and traceability while cutting memory and runtime:

- `--partial-correlations`: enable sparse/partial correlation mode. Computes light pre-signals, samples rows if requested, and retains only top-k strongest pairs per feature.
- `--corr-candidate-limit <int>`: limit the number of candidate columns considered during pre-selection.
- `--corr-row-sample <int>`: sample up to N rows for correlation estimation (deterministic subset by default read order).
- `--corr-topk <int>`: keep only top-k absolute correlations per feature (default 5) in sparse mode.
- `--corr-sfs-threshold <float>`: sequential forward selection pruning; if |corr| ≥ threshold the later feature is considered redundant and pruned from the pair list.
- `--thin-corr-logging`: log the first full correlation matrix only (if present early) and strip later per-step full matrices to shrink the log.
- `--stream-log`: stream steps to a temp file during execution to minimize memory. Final `save()` assembles a canonical JSON log.
- `--diff-metadata`: store only minimal per-step metadata (global + acted column) instead of full snapshots for every step.
- `--no-metadata-after`: omit `metadata_after` in each step for additional log size reduction.
- `--force-full-correlations`: override safeguards and compute the full correlation matrix even on very wide data (may be slow / memory heavy).

Example (run on a very wide CSV using sparse correlations and compact logging):
```bash
python research/run_pipeline_hybrid.py stress_data/real/internet_advertisements.csv \
   --partial-correlations --corr-row-sample 5000 --corr-topk 5 --corr-candidate-limit 800 \
   --corr-sfs-threshold 0.95 --thin-corr-logging --stream-log --diff-metadata --no-metadata-after
```

Notes:
- Logs remain canonical JSON (no NDJSON); streaming writes to a temp file and `save()` assembles the final log without losing steps. `flush()` fsyncs progress without finalizing.
- The rule engine and downstream reports accept both dense and sparse correlation structures; values are coerced to floats and non-dict/synthetic entries are ignored.
- To force a full correlation pass on wide data for audit parity, add `--force-full-correlations` (expect long runtimes and higher memory usage).

## Reporting (Milestone 3)

Generate a Markdown + JSON session report:

```bash
python reports/generate_report.py logs/eda_v_0_20250825_105511.json --config config/eda_rules.yaml --out-markdown reports/latest.md --out-json reports/latest.json
```

Sections currently implemented:
- Overview (session id, ruleset version, optional config hash)
- Calibration (table of threshold adjustments if present)
- Threshold Snapshot (base + calibrated values for core adaptive thresholds)
- Action Timeline (step-by-step with provenance & confidence)
- Source Breakdown (counts & percentages by source, alphabetical ordering)
- Override Statistics (override rate, counts, avg BC confidence, same-action confidences)
- Action Distribution (frequency by action type, sorted by count desc then name)
- Per-Column Metric Deltas (first vs last metadata snapshot diff for tracked metrics)
- Dataset Profiles (optional before/after CSV summaries: shape, top missing %, numeric mean/std)
- Ground Truth Validation (if --truth provided)
- Feedback Summary (if matching feedback JSON exists in --feedback-dir)

Config hash: When `--config` is supplied the file is normalised (trim trailing spaces, normalised newlines) and a SHA256 hash is computed. The first 12 chars are shown inline; the full hash and parsed config contents are embedded in the JSON output under `config` for audit reproducibility.

Additional CLI options:
```bash
--dataset-before path/to/raw.csv --dataset-after path/to/processed.csv --out-html reports/latest.html
```
If `markdown` package is installed, an HTML version of the report is written; otherwise a warning is emitted.

Example JSON keys:
```jsonc
{
   "session": {"session_id": "eda_v_0_20250825_105511", "rule_version": "1.5.0"},
   "config": {"path": "config/eda_rules.yaml", "hash": "<64-char-sha256>", "parsed": {"version": "1.5.0", ...}},
   "summary": {"source": {"rule": {"count": 10, "pct": 1.0}}, ...},
   "feedback": {"feedback": [{"step": 2, "approved": true}]}
}
```

Testing: `tests/test_generate_report.py` validates section presence, feedback summary inclusion, and config hash embedding.

## Expert Corpus & Dataset Feature Layer (Milestone 4.5)

Milestone 4.5 seeds a governed expert corpus to improve behaviour cloning (BC) cold start and establishes hashing primitives for forthcoming model governance (M5).

Artifacts:
- Ground-truth YAMLs: `ground_truth_templates/real/titanic.yaml`, `.../telco.yaml`
- Expert session action logs: `corpora/expert/sessions/titanic_v1.actions.json`, `telco_v1.actions.json`
- Corpus manifest: `corpora/expert/manifest.json`
- Aggregate corpus hash file: `corpora/expert/corpus_hash.json`
- Governance snapshot: `metadata/governance_snapshot_m45.json`

Hashing utilities (`learning/hashing.py`) provide canonical (sorted, UTF-8, newline-normalized) SHA256 of:
- Individual session files
- Aggregate corpus (deterministic concatenation)
- Ground-truth YAML action sets

Integrity validation (session actions must equal YAML action set):
```bash
pytest -k expert_sessions_integrity -q
```
Manual quick check:
```bash
python scripts/extract_actions.py --log logs/d_eda_v1_4_0_20250817_173519.json --unique > tmp.actions
python scripts/compare_yaml.py ground_truth_templates/real/titanic.yaml tmp.actions
```

Benchmark (coverage, over_fire, placeholder override precision if BC model absent):
```bash
python scripts/run_bc_benchmark_example.py
```
Writes `reports/bc_corpus_eval_summary.json` with metrics per dataset. Current expert corpus (Titanic, Telco) baseline: coverage=1.0, over_fire=0.0.

Corpus hashing (regenerate & verify stability):
```bash
python learning/hash_corpus.py corpora/expert/sessions --out corpora/expert/corpus_hash.json
```
Run twice with no file changes; hash must remain identical (stability acceptance criterion).

Behaviour cloning & hybrid planner automatically include `corpus_hash` and existing `feature_schema_hash` in metrics sidecars when present, enabling Milestone 5 model governance to track provenance.

All acceptance criteria for M4.5 met: integrity tests pass, corpus & ground-truth hashes materialized, benchmark report generated, documentation updated.

## Model Governance (Milestone 5)

### Latest BC vs GAIL advisory notes (2025-09-07)
- Behaviour Cloning (SOTA HGB, self-eval): accuracy_self=0.6472, macro_f1_self=0.2039.
- BC advisory (real datasets): macro_avg_override_precision=0.1349, override_rate=0.2172, macro_avg_net_improvement_filtered=-0.1805. No τ found that improves filtered metrics under a strict precision guard.
- GAIL advisory precision remains very low: τ=0.4 → precision=0.0246 (override_rate≈0.4465); τ=0.7 → precision=0.0194 (override_rate≈0.4254). GAIL overrides remain disabled until precision≥0.7.
- References: `reports/gail_advisory_real_summary.json`, BC eval summaries in `learning/models/bc_hgb_v1/` and aggregated under `reports/`.

#### Advisory evaluation tools
Quick utilities for advisory-only evaluation without planner overrides:

```bash
# GAIL advisory on real datasets (summarises precision and override rates by dataset and macro)
python research/run_gail_advisory_bench_real.py --policy learning/models/gail_*/policy.pt --out reports

# Single-policy advisory probe (custom τ)
python research/evaluate_gail_advisory.py --policy learning/models/gail_*/policy.pt --datasets datasets/real/*.csv --tau 0.7 --out reports
```

Introduces an append-only model registry enabling auditable promotion of behaviour cloning (and future RL) models.

Key components:
- `metadata/model_registry.json`: append-only chain (each entry has `prev_entry_hash`, `entry_hash`).
- `scripts/register_model.py`: CLI to register model + metrics + config + optional threshold snapshot + git SHA.
- Auto-registration: `learning/model.py --register` after training (pass `--config` and optional `--git-sha`, `--threshold-snapshot`).
- Report embedding: `reports/generate_report.py --model-registry metadata/model_registry.json --model-id <id>` adds a Model Registry section.
- Guard script: `scripts/verify_model_registry.py` ensures no stray `.pkl` artifacts.

Register a model (example):
```bash
python learning/model.py --train learning/data/train.csv --val learning/data/val.csv \
   --model-out learning/models/bc_v1.pkl --metrics-out learning/models/bc_v1.metrics.json \
   --config config/eda_rules.yaml --register --notes "BC improved features" --git-sha $(git rev-parse HEAD)
```

Manual registration:
```bash
python scripts/register_model.py --model-path learning/models/bc_v1.pkl \
   --metrics-path learning/models/bc_v1.metrics.json --config config/eda_rules.yaml \
   --threshold-snapshot threshold_snapshots/<session>.thresholds.json --notes "Baseline" --git-sha $(git rev-parse HEAD)
```

Embed in report:
```bash
python reports/generate_report.py logs/<session>.json --config config/eda_rules.yaml \
   --model-registry metadata/model_registry.json --model-id mdl_20250902_123000_ab12cd34 --out-markdown reports/with_model.md
```

See `docs/governance_policy.md` for acceptance criteria & workflow.

### Governance Workflow Diagram

```mermaid
flowchart TD
   A[Train BC Model] --> B[Emit Sidecar]
   B --> C[Validate Sidecar]
   C -->|fail| X[Abort (Fix Issue)]
   C -->|pass| D[Evaluate (regression + schema guards)]
   D -->|exit 0 success| E[Register + Activate]
   D -->|exit 2 regression| F[Register (optional) w/o Activate]
   D -->|exit 3 schema mismatch| G[Manual Review (may re-run with --allow-schema-change)]
   E --> H[Active Pointer Updated]
   F --> H
   G --> D
```

### Sidecar Schema (v1)
| Field | Type | Description | Hash / Integrity Notes |
|-------|------|-------------|------------------------|
| schema_version | str | Sidecar schema version | Not hashed separately |
| created_utc | str (UTC ISO8601) | Creation timestamp | Included in sidecar hash |
| model_path | str | Path to serialized model artifact | Included in sidecar hash |
| metrics_path | str | Path to metrics JSON | Included in sidecar hash |
| model_hash | str (sha256) | Hash of model file bytes | Recomputed by validator |
| metrics_hash | str (sha256) | Hash of metrics JSON (canonical dump) | Recomputed by validator |
| rule_version | str|null | Rule configuration version used | Included in sidecar hash |
| feature_schema_hash | str|null | Hash of sorted feature columns | Part of composite_provenance_hash |
| corpus_hash | str|null | Aggregate expert corpus hash | Part of composite_provenance_hash |
| dataset_manifest_hash | str|null | Hash of `datasets/manifest.json` if present | Part of composite_provenance_hash |
| config_hash | str|null | Normalized config hash | Part of composite_provenance_hash |
| threshold_map_hash | str|null | Hash of threshold snapshot used (if any) | Included in sidecar hash |
| composite_provenance_hash | str|null | sha256 of pipe-joined present provenance components | Validator recomputes |
| git_sha | str|null | Optional source commit reference | Included in sidecar hash |
| metrics | object | Raw metrics payload (e.g. val_accuracy, stratified) | metrics_hash covers canonical form |
| environment_fingerprint | object | Python/platform/package versions | Included in sidecar hash |
| training_command | str | Full training invocation | Included in sidecar hash |
| sidecar_hash | str (sha256) | Hash of entire sidecar excluding `sidecar_hash` | Recomputed & compared |

### Promotion Decision Matrix

| Condition | Exit Code | Action | Notes |
|-----------|-----------|--------|-------|
| Sidecar validator fail | 1 | Abort | Fix corruption / missing field |
| Regression: accuracy drop > tolerance | 2 | Block activation | Optionally register for audit only |
| Feature schema mismatch (no override) | 3 | Block activation | Re-run with `--allow-schema-change` if intentional |
| All guards pass | 0 | Register + Activate | Update active pointer |

### CI Gating (Planned / In Progress)
The CI pipeline trains a lightweight candidate model, validates the sidecar, runs evaluation gating, and only activates on exit code 0. Non-zero governance exit codes fail the workflow (regression / schema mismatch) or abort early (validator failure).

### Dataset Manifest & Synthetic Generators (R1 Complete)
Lightweight dataset metadata is produced via:
```bash
python scripts/generate_synthetic_datasets.py --outdir datasets/synth
python scripts/generate_dataset_manifest.py "datasets/synth/*.csv" --out datasets/manifest.json
```
The training script automatically detects `datasets/manifest.json` and injects its hash into the sidecar (`dataset_manifest_hash`). Manifest fields: dataset_id, path, sha256, shape stats, dtype counts, overall missing percentage, optional target column, deterministic generated_utc surrogate.

Determinism: The manifest uses canonical JSON (sorted keys, compact separators) and a stable timestamp surrogate derived from file hash to avoid spurious hash drift.

Synthetic dataset coverage axes:
- high_missing.csv: Missingness ~45% across numeric + categorical column
- correlated_wide.csv: Redundant feature clusters (future Milestone 7 clustering target)
- skew_heavy_tail.csv: Log-normal + Pareto heavy-tailed distributions (exercise skew thresholds)

Drift Monitoring & Signature (Implemented R4 Stretch):
```
python scripts/generate_signing_key.py              # one-time (creates Ed25519 keypair)
python learning/model.py --train ... --val ... --model-out ... --metrics-out ...  # auto-signs sidecar if key present
python scripts/validate_sidecar.py --sidecar learning/models/<model>.sidecar.json  # verifies hashes + signature
python scripts/drift_monitor.py --csv path/to/sample.csv --active-sidecar metadata/active_model_sidecar.json
```
The drift monitor emits `reports/drift/drift_<ts>.json` with a canonical `distribution_hash` over summary stats for numeric (mean/std/missing_frac) and categorical (top values/counts/missing_frac) columns; hash stability guarantees tamper-evident longitudinal comparison. The sidecar now includes a `signature` field (base64 Ed25519) covering sidecar content (including `sidecar_hash`). The validator fails if the signature is present but invalid or if the public key is missing.

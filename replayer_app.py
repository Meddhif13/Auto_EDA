# replayer_app.py

import streamlit as st
import json
import subprocess
from pathlib import Path
from logs.feedback_logger import FeedbackLogger
import yaml
import pandas as pd
import numpy as np
import altair as alt
import warnings
import inspect
from datetime import datetime
import textwrap

# Optional imports for local evaluation and plugins
try:
    from metadata.metadata_extractor import MetadataExtractor  # type: ignore
    from thinker.rule_engine import ThinkerRuleEngine  # type: ignore
    from thinker.plugin_loader import load_plugins  # type: ignore
except Exception:
    MetadataExtractor = None  # type: ignore
    ThinkerRuleEngine = None  # type: ignore
    load_plugins = None  # type: ignore


def compute_override_stats(steps):
    total_actions = 0
    bc_overrides = 0
    same_action_conf = 0
    bc_conf_sum = 0.0
    bc_conf_count = 0
    for s in steps:
        action = s.get("action", {})
        act_name = action.get("action")
        if act_name == "calibration_info":
            continue
        total_actions += 1
        source = action.get("source")
        conf = action.get("confidence")
        if source == "bc":
            bc_overrides += 1
            if conf is not None:
                bc_conf_sum += conf
                bc_conf_count += 1
        elif source == "rule" and conf is not None:
            # rule source with confidence implies BC agreed (same-action confidence retention)
            same_action_conf += 1
    return {
        "total_actions": total_actions,
        "bc_overrides": bc_overrides,
        "override_rate": (bc_overrides / total_actions) if total_actions else 0.0,
        "avg_bc_confidence": (bc_conf_sum / bc_conf_count) if bc_conf_count else None,
        "same_action_conf": same_action_conf,
    }

HISTORY_PATH = Path("logs/threshold_history.json")

LOG_DIR = "logs"

def load_logs():
    return sorted(Path(LOG_DIR).glob("*.json"))

def load_session(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))

def main():
    st.set_page_config(layout="wide")
    st.title("EDA Log Replayer & Feedback")

    # Mode selector
    mode = st.sidebar.radio(
        "Mode",
        ["Replay", "Feedback", "Summary", "Plugins", "Evaluate", "Demo"],
        index=0,
    )

    # Session picker
    log_files = load_logs()
    if not log_files:
        st.sidebar.error("No log files found in ‘logs/’")
        return

    selected = st.sidebar.selectbox("Select session", log_files)
    session = load_session(selected)
    steps = session.get("steps", [])

    rule_version = session.get("rule_version", "unknown")
    calib = session.get("calibration")
    st.markdown(f"**Session:** `{session['session_id']}`  •  **Ruleset:** `{rule_version}`")
    if calib:
        regime = calib.get("regime")
        ds_size = calib.get("dataset_size")
        with st.expander("Calibration Summary", expanded=False):
            st.write(f"Dataset size: {ds_size}  •  Regime: {regime}")
            changes = calib.get("changes", {})
            if changes:
                st.table({k: {"old": v[0], "new": v[1]} for k, v in changes.items()})

    if mode in ("Replay", "Feedback"):
        # Step picker
        step_numbers = [s["step"] for s in steps]
        step_idx = st.sidebar.selectbox("Step", step_numbers)
        step_data = next(s for s in steps if s["step"] == step_idx)

        # Display step details
        st.subheader(f"Step {step_idx} — {step_data['timestamp']}")
        st.markdown("**Metadata Before**")
        st.json(step_data["metadata_before"])
        st.markdown("**Action Proposed**")
        action = step_data["action"]
        st.json(action)
        rationale = action.get("rationale")
        if rationale:
            st.info(f"Rationale: {rationale}")
        # Additional provenance details
        if action.get("action") != "calibration_info":
            src = action.get("source", "rule")
            conf = action.get("confidence")
            orig = action.get("original_action")
            meta_line = f"Source: `{src}`"
            if conf is not None:
                meta_line += f" • Confidence: {conf:.3f}"
            if orig:
                meta_line += f" • Original: {orig}"
            st.caption(meta_line)
        st.markdown("**Metadata After**")
        st.json(step_data["metadata_after"])

    # Feedback mode
    if mode == "Feedback":
        fb = FeedbackLogger(session["session_id"])
        approved = st.radio("Approve this action?", ("Yes", "No"), index=0)
        # Reuse selected step from replay; else fall back to last step index.
        current_step = locals().get('step_idx', steps[-1]["step"] if steps else 0)
        if st.button("Submit Feedback"):
            fb.log(current_step, approved == "Yes")
            st.success("Feedback recorded.")

    if mode == "Summary":
        fb_path = Path("feedback") / f"{session['session_id']}.feedback.json"
        if fb_path.exists():
            data = json.loads(fb_path.read_text(encoding="utf-8"))
            approvals = sum(1 for f in data["feedback"] if f.get("approved"))
            total = len(data["feedback"])
            st.write(f"Approvals: {approvals}/{total}")
        else:
            st.info("No feedback collected for this session yet.")

        # Report generation
        st.markdown("### Report Generation")
        report_col1, report_col2, report_col3 = st.columns([1,1,2])
        with report_col1:
            include_truth = st.checkbox("Attach ground truth", value=False, help="If checked, provide a ground truth YAML path below.")
        with report_col2:
            config_path = st.text_input("Config path", value="config/eda_rules.yaml", help="Path to rules config for hash embedding.")
        truth_path = None
        if include_truth:
            truth_path = st.text_input("Ground truth YAML", value="", help="Path to ground truth template for validation metrics.")
        gen_btn = st.button("Generate Report", type="primary")
        if gen_btn:
            try:
                from reports.generate_report import generate as gen_report
                result = gen_report(str(selected), truth_path if truth_path else None, feedback_dir="feedback", config_path=config_path if config_path else None)
                md_content = result["markdown"]
                json_content = json.dumps(result, indent=2)
                st.success("Report generated.")
                st.download_button("Download Markdown", data=md_content, file_name=f"{session['session_id']}.md", mime="text/markdown")
                st.download_button("Download JSON", data=json_content, file_name=f"{session['session_id']}.report.json", mime="application/json")
                with st.expander("Preview Markdown", expanded=False):
                    st.code(md_content, language="markdown")
                with st.expander("Preview JSON", expanded=False):
                    st.code(json_content, language="json")
            except Exception as e:
                st.error(f"Failed to generate report: {e}")

        # Override statistics
        stats = compute_override_stats(steps)
        with st.expander("Hybrid Override Statistics", expanded=True):
            col_a, col_b, col_c, col_d, col_e = st.columns(5)
            col_a.metric("Total actions", stats["total_actions"])
            col_b.metric("BC overrides", stats["bc_overrides"])
            col_c.metric("Override rate", f"{stats['override_rate']*100:.1f}%")
            col_d.metric("Same-action conf", stats["same_action_conf"])
            if stats["avg_bc_confidence"] is not None:
                col_e.metric("Avg BC conf", f"{stats['avg_bc_confidence']:.3f}")
            else:
                col_e.metric("Avg BC conf", "—")
            # Simple table of bc overrides if any
            overrides = [s for s in steps if s.get("action", {}).get("source") == "bc"]
            if overrides:
                st.markdown("**Overrides Detail**")
                rows = []
                for s in overrides:
                    a = s["action"]
                    rows.append({
                        "step": s.get("step"),
                        "column": a.get("column"),
                        "new_action": a.get("action"),
                        "original": a.get("original_action"),
                        "confidence": a.get("confidence"),
                    })
                st.dataframe(rows, use_container_width=True)

        with st.expander("Adaptive Thresholds", expanded=False):
            if HISTORY_PATH.exists():
                hist = json.loads(HISTORY_PATH.read_text(encoding="utf-8"))
                last = hist.get("last_change", {})
                if last.get("changes"):
                    st.markdown("**Last Applied Changes**")
                    st.json(last["changes"])
            col1, col2 = st.columns(2)
            with col1:
                if st.button("Preview (dry-run)"):
                    result = subprocess.run(
                        ["python", "research/update_rules_from_feedback.py", "--dry-run"],
                        capture_output=True,
                        text=True,
                    )
                    st.markdown("**Dry-run Result**")
                    try:
                        st.json(json.loads(result.stdout))
                    except Exception:
                        st.code(result.stdout)
            with col2:
                if st.button("Apply Update"):
                    result = subprocess.run(
                        ["python", "research/update_rules_from_feedback.py"],
                        capture_output=True,
                        text=True,
                    )
                    st.markdown("**Applied Update Output**")
                    try:
                        st.json(json.loads(result.stdout))
                    except Exception:
                        st.code(result.stdout)
                    # Refresh history display
                    if HISTORY_PATH.exists():
                        hist = json.loads(HISTORY_PATH.read_text(encoding="utf-8"))
                        last = hist.get("last_change", {})
                        if last.get("changes"):
                            st.markdown("**New Changes**")
                            st.json(last["changes"])

    # Plugins configuration and dry-run
    if mode == "Plugins":
        st.subheader("User-Defined Rules (Plugins)")
        cfg_path = Path("config/eda_rules.yaml")
        if not cfg_path.exists():
            st.error("Config not found: config/eda_rules.yaml")
            return
        cfg_obj = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
        ur = cfg_obj.get("user_rules") or {}
        enabled = st.checkbox("Enable plugins", value=bool(ur.get("enabled", False)))
        strict = st.checkbox("Strict mode (fail on plugin errors)", value=bool(ur.get("strict", False)))
        specs_list = ur.get("plugins") or []
        specs_text = st.text_area(
            "Plugin specs (one per line)",
            value="\n".join(map(str, specs_list)),
            height=120,
            help="Each line: path/to/file.py[:callable] or package.module[:callable]",
        )
        col_save, col_sep, col_test = st.columns([1, 0.2, 1])
        with col_save:
            if st.button("Save Config", type="primary"):
                cfg_obj.setdefault("user_rules", {})
                cfg_obj["user_rules"]["enabled"] = enabled
                cfg_obj["user_rules"]["strict"] = strict
                cfg_obj["user_rules"]["plugins"] = [s.strip() for s in specs_text.splitlines() if s.strip()]
                cfg_path.write_text(yaml.safe_dump(cfg_obj, sort_keys=False), encoding="utf-8")
                st.success("Saved user_rules to config/eda_rules.yaml")
        with col_test:
            st.markdown("**Dry-run plugins on a dataset (compare to core rules)**")
            csv_path = st.text_input("CSV path", value="", placeholder="stress_data/real/titanic.csv")
            if st.button("Run Dry-Run"):
                if not (MetadataExtractor and ThinkerRuleEngine):
                    st.error("Local evaluation imports unavailable")
                elif not csv_path:
                    st.warning("Provide a CSV path")
                else:
                    try:
                        df = pd.read_csv(csv_path, low_memory=False)
                        meta = MetadataExtractor(df, compute_correlations=False).extract()  # type: ignore
                        # Core-only actions
                        eng_core = ThinkerRuleEngine()  # type: ignore
                        # Force-disable plugins regardless of config
                        eng_core.rules.setdefault("user_rules", {})
                        eng_core.rules["user_rules"]["enabled"] = False
                        acts_core = eng_core.decide(meta)
                        # Plugins-enabled actions
                        eng_pl = ThinkerRuleEngine()  # type: ignore
                        eng_pl.rules.setdefault("user_rules", {})
                        eng_pl.rules["user_rules"]["enabled"] = True
                        # Adopt specs as entered in UI (don’t require file save)
                        eng_pl.rules["user_rules"]["plugins"] = [s.strip() for s in specs_text.splitlines() if s.strip()]
                        eng_pl.rules["user_rules"]["strict"] = strict
                        acts_all = eng_pl.decide(meta)
                        # Compute plugin-only
                        core_keys = {(a.get("action"), a.get("column")) for a in acts_core if a.get("action") != "calibration_info"}
                        plugin_only = [a for a in acts_all if a.get("action") != "calibration_info" and (a.get("action"), a.get("column")) not in core_keys]
                        st.success(f"Plugin-only actions: {len(plugin_only)}")
                        if plugin_only:
                            rows = [{
                                "action": a.get("action"),
                                "column": a.get("column"),
                                "rationale": a.get("rationale"),
                            } for a in plugin_only]
                            st.dataframe(rows, use_container_width=True)
                    except Exception as e:
                        st.error(f"Dry-run failed: {e}")

        # Help / reference: signature, schema, example, and a template creator
        with st.expander("How to write a plugin", expanded=False):
            st.markdown("**Callable signature**")
            st.code(
                "def apply(metadata: dict, config: dict, current_actions: list[dict]) -> list[dict]:\n"
                "    '''Return additional action dicts. Must include action and column.\n"
                "    Optional: params (dict), rationale (str).\n"
                "    '''\n"
                "    return []\n",
                language="python",
            )

            st.markdown("**Action schema (example)**")
            st.json({"action": "drop_column", "column": "ColA", "params": {}, "rationale": "user_rule: reason"})

            # Available primitive names
            try:
                from learning.rl.env import ACTIONS as _ACTIONS  # type: ignore
                actions_list = list(_ACTIONS)
            except Exception:
                actions_list = ["drop_column","impute_missing","impute_mode","log_transform","yeo_johnson_transform","remove_outliers","encode_one_hot","scale_standard","scale_robust","add_indicator","STOP"]
            st.markdown("**Available primitive actions**")
            st.code(", ".join(a for a in actions_list if a != "STOP"))

            st.markdown("**Metadata keys you can use per column**")
            st.code("missing_pct, n_unique, skew, kurtosis, mean, median, std, iqr, min, max, pct_zeros, entropy, dtype, semantic_type", language="text")

            st.markdown("**Template** (click 'Create from template' to scaffold into plugins/)")
            template = textwrap.dedent('''
                from __future__ import annotations
                from typing import Dict, Any, List

                def apply(metadata: Dict[str, Any], config: Dict[str, Any], current_actions: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
                    cols = metadata.get("columns", {})
                    out: List[Dict[str, Any]] = []
                    # Example: flag very-high-missing columns not already dropped by core rules
                    thresh = float((config.get("user_rules") or {}).get("example_missing_ratio", 0.98))
                    for name, info in cols.items():
                        if any(a.get("action") == "drop_column" and a.get("column") == name for a in current_actions):
                            continue
                        if float(info.get("missing_pct", 0.0) or 0.0) >= thresh:
                            out.append({
                                "action": "drop_column",
                                "column": name,
                                "rationale": f"user_rule: missing_pct>={thresh}",
                            })
                    return out
            ''')
            st.code(template, language="python")
            col_gen1, col_gen2 = st.columns([1,1])
            with col_gen1:
                new_name = st.text_input("New plugin filename", value=f"plugins/custom_rule_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}.py")
            with col_gen2:
                if st.button("Create from template"):
                    p = Path(new_name)
                    p.parent.mkdir(parents=True, exist_ok=True)
                    p.write_text(template, encoding="utf-8")
                    st.success(f"Created {p.as_posix()}")

        # Validate callable signatures quickly
        with st.expander("Validate plugin callables", expanded=False):
            if st.button("Validate now"):
                specs = [s.strip() for s in specs_text.splitlines() if s.strip()]
                if load_plugins is None:
                    st.warning("Plugin loader not available in this environment.")
                else:
                    try:
                        loaded = load_plugins(specs, strict=False)  # type: ignore
                        rows = []
                        for name, fn in loaded:
                            sig = str(inspect.signature(fn)) if callable(fn) else "<not callable>"
                            rows.append({"plugin": name, "signature": sig})
                        if rows:
                            st.table(rows)
                        else:
                            st.info("No plugins loaded.")
                    except Exception as e:
                        st.error(f"Validation failed: {e}")

    # Evaluation tools
    if mode == "Evaluate":
        st.subheader("Advisory & Hybrid Evaluation")
        datasets_dir = Path("stress_data/real")
        avail = sorted([p for p in datasets_dir.glob("*.csv")]) if datasets_dir.exists() else []
        ds_label = st.selectbox("Dataset", [str(p) for p in avail] + ["<custom path>"])
        if ds_label == "<custom path>":
            df_path = st.text_input("CSV path", value="")
        else:
            df_path = ds_label
        # Truth YAML: try to auto-map
        name_map = {
            "creditcard": "creditcardfraud",
            "house_Prices": "house_prices",
            "household_power_consumption": "electric_power_consumption",
        }
        default_truth = ""
        try:
            stem = Path(df_path).stem
            cand = datasets_dir.parent / "ground_truth_templates" / "real" / f"{name_map.get(stem, stem)}.yaml"
            if cand.exists():
                default_truth = str(cand)
        except Exception:
            pass
        truth_path = st.text_input("Ground truth YAML", value=default_truth)
        bc_model = st.text_input("BC model (optional)", value="")
        gail_dir = st.text_input("GAIL policy dir (optional)", value="")
        thr = st.slider("Advisory threshold τ", min_value=0.2, max_value=0.99, value=0.7, step=0.01)
        c1, c2 = st.columns(2)
        with c1:
            if st.button("Run Rule vs Hybrid (evaluate_hybrid)"):
                if not df_path or not truth_path:
                    st.warning("Provide dataset and ground-truth paths")
                else:
                    cmd = [
                        "python", "research/evaluate_hybrid.py", df_path, truth_path,
                        "--out", "reports/_tmp_eval_ui.json",
                    ]
                    if bc_model:
                        cmd += ["--bc-model", bc_model, "--threshold", str(thr)]
                    try:
                        proc = subprocess.run(cmd, capture_output=True, text=True)
                        out_txt = proc.stdout or proc.stderr
                        # Try to parse last JSON block
                        try:
                            data = json.loads(out_txt.splitlines()[-1])
                            st.json(data)
                        except Exception:
                            st.code(out_txt)
                    except Exception as e:
                        st.error(f"Failed to run evaluate_hybrid: {e}")
        with c2:
            if st.button("Run GAIL Advisory (evaluate_gail_advisory)"):
                if not (df_path and truth_path and gail_dir):
                    st.warning("Provide dataset, ground truth, and GAIL dir")
                else:
                    cmd = [
                        "python", "research/evaluate_gail_advisory.py", df_path, truth_path,
                        "--gail-dir", gail_dir, "--threshold", str(thr),
                        "--out", "reports/_tmp_gail_eval_ui.json",
                    ]
                    try:
                        proc = subprocess.run(cmd, capture_output=True, text=True)
                        out_txt = proc.stdout or proc.stderr
                        try:
                            data = json.loads(out_txt.splitlines()[-1])
                            st.json(data)
                        except Exception:
                            st.code(out_txt)
                    except Exception as e:
                        st.error(f"Failed to run evaluate_gail_advisory: {e}")

    # Demo / Orchestrator
    if mode == "Demo":
        st.subheader("Thesis Demo Orchestrator")
        st.caption("Guided flow: inspect → rules → hybrid → advisory → pipeline → report → plugins → governance → GAIL")
        # Dataset selection
        datasets_dir = Path("stress_data/real")
        avail = sorted([p for p in datasets_dir.glob("*.csv")]) if datasets_dir.exists() else []
        ds_label = st.selectbox("Dataset", [str(p) for p in avail] + ["<custom path>"])
        if ds_label == "<custom path>":
            df_path = st.text_input("CSV path", value="")
        else:
            df_path = ds_label
        bc_model = st.text_input("BC model (optional)", value="")
        gail_dir = st.text_input("GAIL policy dir (optional)", value="")
        thr = st.slider("Advisory threshold τ", min_value=0.2, max_value=0.99, value=0.7, step=0.01)
        tab_meta, tab_rules, tab_hybrid, tab_eval, tab_pipeline, tab_report, tab_plugins, tab_govern, tab_gail = st.tabs([
            "Metadata", "Rules", "Hybrid", "Advisory Eval", "Run Pipeline", "Report", "Plugins", "Governance", "GAIL"
        ])
        # Metadata
        with tab_meta:
            st.caption("Interactive dataset profile: types, missingness, skew, uniques, correlations; preview distributions and target associations")
            inc_corr = st.checkbox("Include correlations (slower)", value=False)
            topk = st.slider("Top-K for charts", 5, 50, 15)
            target_col = st.text_input("Target column (optional)", value="", help="If provided, show simple associations (MI/corr)")
            if st.button("Inspect Metadata", key="dm_meta"):
                if not (MetadataExtractor and df_path):
                    st.warning("Provide dataset path.")
                else:
                    try:
                        df = pd.read_csv(df_path, low_memory=False)
                        meta = MetadataExtractor(df, compute_correlations=bool(inc_corr)).extract()  # type: ignore
                        st.session_state["_demo_meta"] = meta
                        st.session_state["_demo_df_head"] = df.head(1000)  # small sample for quick plots
                        # Keep smaller subset for missingness heatmap (limit columns to top missing)
                        st.session_state["_demo_df_heat"] = df.head(200)
                    except Exception as e:
                        st.error(f"Metadata failed: {e}")

            meta = st.session_state.get("_demo_meta")
            df_sample: pd.DataFrame | None = st.session_state.get("_demo_df_head")
            df_heat: pd.DataFrame | None = st.session_state.get("_demo_df_heat")
            if isinstance(meta, dict) and df_sample is not None:
                n_rows = int(meta.get("num_rows", len(df_sample)))
                n_cols = int(meta.get("num_columns", df_sample.shape[1]))
                overall_missing = float(df_sample.isna().mean().mean())
                c1, c2, c3 = st.columns(3)
                c1.metric("Rows", f"{n_rows:,}")
                c2.metric("Columns", f"{n_cols:,}")
                c3.metric("Missing (overall)", f"{overall_missing*100:.1f}%")
                # Load thresholds once for visuals (safe defaults)
                try:
                    cfg_obj = yaml.safe_load(Path("config/eda_rules.yaml").read_text(encoding="utf-8")) or {}
                except Exception:
                    cfg_obj = {}
                miss_th = float(cfg_obj.get("missing_threshold", 0.3))
                skew_th = float(cfg_obj.get("skew_threshold", 1.0))
                kurt_th = float(cfg_obj.get("kurtosis_threshold", 3.0))
                corr_th = float(cfg_obj.get("correlation_threshold", 0.95))
                cat_card_th = int(cfg_obj.get("max_categorical_cardinality", 10))

                cols = meta.get("columns", {})
                # Flatten to DataFrame
                rows = []
                for name, info in cols.items():
                    row = {"column": name}
                    row.update({
                        "missing_pct": float(info.get("missing_pct", 0.0) or 0.0),
                        "n_unique": float(info.get("n_unique", 0.0) or 0.0),
                        "skew": float(info.get("skew", 0.0) or 0.0),
                        "kurtosis": float(info.get("kurtosis", 0.0) or 0.0),
                        "dtype": str(info.get("dtype", "unknown")),
                        "semantic_type": str(info.get("semantic_type", "unknown")),
                    })
                    rows.append(row)
                cdf = pd.DataFrame(rows)
                if not cdf.empty:
                    cdf["abs_skew"] = cdf["skew"].abs()

                    # Type / semantic breakdown (donut)
                    type_counts = cdf["semantic_type"].value_counts().reset_index()
                    type_counts.columns = ["semantic_type", "count"]
                    if not type_counts.empty:
                        donut = alt.Chart(type_counts).mark_arc(innerRadius=60).encode(
                            theta="count:Q",
                            color=alt.Color("semantic_type:N", legend=alt.Legend(title="Semantic type")),
                            tooltip=["semantic_type", "count"],
                        ).properties(title="Semantic type breakdown")
                        st.altair_chart(donut, use_container_width=True)

                    # Missingness bar (top-k)
                    miss_top = cdf.sort_values("missing_pct", ascending=False).head(topk)
                    miss_chart = (
                        alt.Chart(miss_top)
                        .mark_bar()
                        .encode(
                            x=alt.X("missing_pct:Q", axis=alt.Axis(format=".0%"), title="Missing fraction"),
                            y=alt.Y("column:N", sort="-x", title="Column"),
                            color=alt.Color("semantic_type:N", legend=None),
                            tooltip=["column", alt.Tooltip("missing_pct:Q", format=".1%"), "dtype", "semantic_type"],
                        )
                        .properties(height=alt.Step(16), title="Top missing")
                    )
                    st.altair_chart(miss_chart, use_container_width=True)

                    # Skew bar (top-k numeric) + skew distribution
                    cnum = cdf[cdf["dtype"].str.contains("int|float|double|decimal|number", case=False, regex=True)].copy()
                    skew_top = cnum.sort_values("abs_skew", ascending=False).head(topk)
                    if not skew_top.empty:
                        skew_chart = (
                            alt.Chart(skew_top)
                            .mark_bar(color="#4C78A8")
                            .encode(
                                x=alt.X("abs_skew:Q", title="|skew|"),
                                y=alt.Y("column:N", sort="-x", title="Column"),
                                tooltip=["column", alt.Tooltip("skew:Q", format=".2f"), "dtype"],
                            )
                            .properties(height=alt.Step(16), title="Top |skew| (numeric)")
                        )
                        st.altair_chart(skew_chart, use_container_width=True)
                        # Simple summary of skewness threshold exceedances
                        if not cnum.empty:
                            skdf = cnum[["column","skew","abs_skew"]].copy()
                            flagged = (skdf["abs_skew"] > skew_th)
                            cnt = int(flagged.sum())
                            st.caption(f"Skewed > threshold: {cnt}/{len(skdf)} numeric columns (threshold={skew_th})")

                    # Uniques (categorical)
                    cat_top = (
                        cdf[(cdf["dtype"].str.startswith(("object", "category"))) | (cdf["semantic_type"] == "categorical_code")]
                        .sort_values("n_unique", ascending=False)
                        .head(topk)
                    )
                    if not cat_top.empty:
                        uniq_chart = (
                            alt.Chart(cat_top)
                            .mark_bar(color="#E45756")
                            .encode(
                                x=alt.X("n_unique:Q", title="n_unique"),
                                y=alt.Y("column:N", sort="-x", title="Column"),
                                tooltip=["column", alt.Tooltip("n_unique:Q", format=",.0f"), "dtype"],
                            )
                            .properties(height=alt.Step(16), title="Top unique counts (categorical)")
                        )
                        st.altair_chart(uniq_chart, use_container_width=True)

                    # Correlation matrix (numeric, abs value) with pair selector
                    if inc_corr and not df_sample.select_dtypes(include=[np.number]).empty:
                        num_df = df_sample.select_dtypes(include=[np.number]).copy()
                        corr = num_df.corr()
                        # Reorder columns for nicer blocks (simple fallback ordering)
                        try:
                            import scipy.cluster.hierarchy as sch  # type: ignore
                            from scipy.spatial.distance import squareform  # type: ignore
                            d = 1 - corr.abs()
                            d_cond = squareform(d.values, checks=False)
                            # Silence SciPy's ClusterWarning on well-formed condensed vectors
                            try:
                                from scipy.cluster.hierarchy import ClusterWarning as _ClWarn  # type: ignore
                            except Exception:
                                _ClWarn = Warning  # type: ignore
                            with warnings.catch_warnings():
                                warnings.simplefilter("ignore", category=_ClWarn)
                                link = sch.linkage(d_cond, method="average")
                            order = sch.leaves_list(link)  # type: ignore
                            cols_ord = corr.columns[order]
                            corr = corr.loc[cols_ord, cols_ord]
                        except Exception:
                            means = corr.abs().mean().sort_values(ascending=False).index
                            corr = corr.loc[means, means]
                        cm = corr.reset_index().melt(id_vars="index", var_name="column", value_name="corr")
                        cm.columns = ["row","col","corr"]
                        heat = alt.Chart(cm).mark_rect().encode(
                            x=alt.X("row:N", title=""), y=alt.Y("col:N", title=""), color=alt.Color("corr:Q", scale=alt.Scale(scheme="redblue", domain=[-1,1])),
                            tooltip=["row","col", alt.Tooltip("corr:Q", format=".2f")]
                        ).properties(height=400, title="Correlation matrix (numeric)")
                        st.altair_chart(heat, use_container_width=True)
                        # Pair selector + scatter
                        pairs_df = cm.copy()
                        pairs_df["abs"] = pairs_df["corr"].abs()
                        pairs_df = pairs_df[pairs_df["row"] != pairs_df["col"]].sort_values("abs", ascending=False)
                        options = [f"{r.row} ↔ {r.col} ({r.corr:.2f})" for r in pairs_df.head(100).itertuples(index=False)]
                        pick = st.selectbox("Inspect pair (scatter)", options)
                        if pick:
                            # parse names until last space before '(' 
                            names = pick.split(" (", 1)[0].split(" ↔ ")
                            xname, yname = names[0], names[1]
                            scatter = alt.Chart(df_sample).mark_circle(size=25, opacity=0.5).encode(
                                x=alt.X(f"{xname}:Q"), y=alt.Y(f"{yname}:Q"), tooltip=[xname, yname]
                            ).properties(height=300, title=f"Scatter: {xname} vs {yname}")
                            st.altair_chart(scatter, use_container_width=True)

                    # Target associations
                    if target_col and target_col in df_sample.columns:
                        tgt = df_sample[target_col]
                        assoc_rows = []
                        # For numeric target: use abs Pearson corr; for categorical: use mutual information (if available)
                        is_num_tgt = pd.api.types.is_numeric_dtype(tgt)
                        try:
                            from sklearn.feature_selection import mutual_info_classif, mutual_info_regression  # type: ignore
                        except Exception:
                            mutual_info_classif = mutual_info_regression = None  # type: ignore
                        num_df = df_sample.select_dtypes(include=[np.number]).copy()
                        if is_num_tgt and not num_df.empty:
                            for c in num_df.columns:
                                if c == target_col:
                                    continue
                                try:
                                    r = np.corrcoef(pd.to_numeric(df_sample[c], errors="coerce").fillna(0), pd.to_numeric(tgt, errors="coerce").fillna(0))[0,1]
                                except Exception:
                                    r = 0.0
                                assoc_rows.append({"feature": c, "score": abs(float(r)), "metric": "|corr|"})
                            if mutual_info_regression is not None:
                                try:
                                    X = num_df.drop(columns=[target_col], errors="ignore").fillna(0)
                                    y = pd.to_numeric(tgt, errors="coerce").fillna(0)
                                    mi = mutual_info_regression(X, y, discrete_features=False)
                                    for i, c in enumerate(X.columns):
                                        assoc_rows.append({"feature": c, "score": float(mi[i]), "metric": "MI"})
                                except Exception:
                                    pass
                        else:
                            # Treat as categorical target
                            if mutual_info_classif is not None:
                                try:
                                    X = num_df.fillna(0)
                                    # Encode target
                                    y = tgt.astype("category").cat.codes.fillna(-1).astype(int)
                                    if not X.empty:
                                        mi = mutual_info_classif(X, y)
                                        for i, c in enumerate(X.columns):
                                            if c == target_col:
                                                continue
                                            assoc_rows.append({"feature": c, "score": float(mi[i]), "metric": "MI"})
                                except Exception:
                                    pass
                        if assoc_rows:
                            assoc_df = pd.DataFrame(assoc_rows).sort_values("score", ascending=False).head(topk)
                            assoc_chart = alt.Chart(assoc_df).mark_bar().encode(
                                x=alt.X("score:Q", title="Association score"),
                                y=alt.Y("feature:N", sort="-x", title="Feature"),
                                color="metric:N",
                                tooltip=["feature", alt.Tooltip("score:Q", format=".3f"), "metric"],
                            ).properties(height=alt.Step(18), title=f"Target associations (top-{topk})")
                            st.altair_chart(assoc_chart, use_container_width=True)

                    st.markdown("---")
                    st.markdown("#### Missingness Heatmap (sample)")
                    if df_heat is not None and not df_heat.empty:
                        # pick top-k missing columns for readability
                        miss_cols = cdf.sort_values("missing_pct", ascending=False).head(min(topk, 30))["column"].tolist()
                        heat_df = df_heat[miss_cols].copy() if miss_cols else df_heat.copy()
                        long = heat_df.isna().reset_index().melt(id_vars="index", var_name="column", value_name="isna")
                        long["isna"] = long["isna"].astype(int)
                        heat = alt.Chart(long).mark_rect().encode(
                            x=alt.X("index:O", title="Row (sample)"),
                            y=alt.Y("column:N", sort=None),
                            color=alt.Color("isna:N", scale=alt.Scale(domain=[0,1], range=["#1f77b4","#e45756"]), legend=alt.Legend(title="Missing")),
                        ).properties(height=300)
                        st.altair_chart(heat, use_container_width=True)

                    st.markdown("---")
                    st.markdown("#### Column Distribution & Transform Preview")
                    sel_col = st.selectbox("Pick a column", list(df_sample.columns))
                    if sel_col:
                        s = df_sample[sel_col]
                        if pd.api.types.is_numeric_dtype(s):
                            bins = st.slider("Bins", 10, 100, 40)
                            vals = pd.to_numeric(s, errors="coerce")
                            base = alt.Chart(pd.DataFrame({"v": vals})).transform_filter(alt.datum.v != None)
                            raw = base.mark_bar(color="#9ecae1").encode(x=alt.X("v:Q", bin=alt.Bin(maxbins=bins), title=sel_col), y=alt.Y("count():Q", title="Count")).properties(title="Raw")
                            # log1p preview (safe shift)
                            minv = np.nanmin(vals)
                            shift = 1 - minv if (pd.notna(minv) and minv <= -1) else 0
                            logv = np.log1p(vals + shift)
                            log = alt.Chart(pd.DataFrame({"v": logv})).transform_filter(alt.datum.v != None).mark_bar(color="#a1d99b").encode(x=alt.X("v:Q", bin=alt.Bin(maxbins=bins), title=f"log1p(v{'+%.0f' % shift if shift else ''})"), y=alt.Y("count():Q")).properties(title="log1p")
                            # Yeo–Johnson preview
                            try:
                                from scipy.stats import yeojohnson as _yj
                                yj = _yj(pd.to_numeric(vals, errors="coerce").fillna(0).values)[0]
                                yjc = alt.Chart(pd.DataFrame({"v": yj})).mark_bar(color="#fdae6b").encode(x=alt.X("v:Q", bin=alt.Bin(maxbins=bins), title="yeo_johnson(v)"), y=alt.Y("count():Q")).properties(title="Yeo–Johnson")
                            except Exception:
                                yjc = None
                            col1, col2, col3 = st.columns(3)
                            col1.altair_chart(raw, use_container_width=True)
                            col2.altair_chart(log, use_container_width=True)
                            if yjc is not None:
                                col3.altair_chart(yjc, use_container_width=True)
                        else:
                            topc = st.slider("Top categories", 5, 30, 10)
                            vc = (
                                s.astype(str)
                                .replace({"nan": "<NA>"})
                                .value_counts(dropna=False)
                                .head(topc)
                                .reset_index()
                            )
                            vc.columns = ["value", "count"]
                            bar = alt.Chart(vc).mark_bar().encode(x=alt.X("count:Q"), y=alt.Y("value:N", sort="-x"))
                            st.altair_chart(bar, use_container_width=True)

                    # Download profile
                    st.download_button("Download profile CSV", data=cdf.to_csv(index=False).encode("utf-8"), file_name="profile.csv", mime="text/csv")

                    # Strategic insights (data engineer oriented)
                    st.markdown("---")
                    st.markdown("### Strategic Insights")
                    try:
                        from pathlib import Path as _P
                        cfg = yaml.safe_load(_P("config/eda_rules.yaml").read_text(encoding="utf-8")) if _P("config/eda_rules.yaml").exists() else {}
                    except Exception:
                        cfg = {}
                    miss_th = float(cfg.get("missing_threshold", 0.3))
                    skew_th = float(cfg.get("skew_threshold", 1.0))
                    kurt_th = float(cfg.get("kurtosis_threshold", 3.0))
                    corr_th = float(cfg.get("correlation_threshold", 0.95))
                    cat_card_th = int(cfg.get("max_categorical_cardinality", 10))

                    insights = []

                    # Primary-key candidates
                    pk_cands = cdf[(cdf["n_unique"] >= 0.95 * max(1, n_rows)) & (cdf["missing_pct"] <= 0.01)]
                    if not pk_cands.empty:
                        insights.append({
                            "severity": "info",
                            "title": f"Primary-key candidates ({len(pk_cands)})",
                            "detail": pk_cands[["column","n_unique","missing_pct"]].sort_values("n_unique", ascending=False).head(topk).to_dict(orient="records"),
                            "hint": "Consider designating as identifiers or dropping before modeling (avoid leakage).",
                            "kind": "table",
                        })

                    # Quasi-constant columns (sample-based)
                    quasi_rows = []
                    for col in df_sample.columns:
                        s = df_sample[col]
                        try:
                            vc = s.value_counts(dropna=False)
                            top_ratio = float(vc.iloc[0] / max(1, len(s)))
                            if top_ratio >= 0.98 and (vc.size > 1):
                                quasi_rows.append({"column": col, "top_value_ratio": top_ratio})
                        except Exception:
                            continue
                    if quasi_rows:
                        qdf = pd.DataFrame(quasi_rows).sort_values("top_value_ratio", ascending=False)
                        insights.append({
                            "severity": "warn",
                            "title": f"Quasi-constant columns ({len(qdf)})",
                            "detail": qdf.head(topk).to_dict(orient="records"),
                            "hint": "Consider dropping to reduce noise; near-zero variance features add little signal.",
                            "kind": "table",
                        })

                    # High-cardinality categoricals
                    high_card = cdf[
                        ((cdf["dtype"].str.startswith(("object", "category"))) | (cdf["semantic_type"] == "categorical_code"))
                        & (cdf["n_unique"] > cat_card_th)
                    ]
                    if not high_card.empty:
                        htop = high_card.sort_values("n_unique", ascending=False).head(topk)
                        insights.append({
                            "severity": "info",
                            "title": f"High-cardinality categoricals ({len(high_card)})",
                            "detail": htop[["column","n_unique"]].to_dict(orient="records"),
                            "hint": "Use hashing/target encoding or reduce cardinality; avoid naive one-hot.",
                            "kind": "bar_unique",
                        })

                    # Rare-category burden
                    rare_rows = []
                    for col in df_sample.select_dtypes(include=["object", "category"]).columns:
                        vc = df_sample[col].astype(str).value_counts(dropna=False)
                        if not vc.empty:
                            rare_ratio = float((vc <= max(2, int(0.01 * len(df_sample)))).sum() / max(1, vc.size))
                            if rare_ratio >= 0.6:
                                rare_rows.append({"column": col, "rare_ratio": rare_ratio})
                    if rare_rows:
                        rdf = pd.DataFrame(rare_rows).sort_values("rare_ratio", ascending=False).head(topk)
                        insights.append({
                            "severity": "info",
                            "title": f"Columns with many rare categories ({len(rare_rows)})",
                            "detail": rdf.to_dict(orient="records"),
                            "hint": "Group rare levels into 'Other' or apply smoothing encoders.",
                            "kind": "bar_rare",
                        })

                    # Heavy tails / transform candidates
                    heavy = cdf[(cdf["dtype"].str.contains("int|float|double|decimal|number", case=False, regex=True)) & (cdf["abs_skew"] > skew_th)]
                    if not heavy.empty:
                        h2 = heavy.sort_values("abs_skew", ascending=False).head(topk)
                        insights.append({
                            "severity": "info",
                            "title": f"Skewed numerics ({len(heavy)})",
                            "detail": h2[["column","abs_skew"]].to_dict(orient="records"),
                            "hint": "Consider log1p / Yeo–Johnson transforms before modeling.",
                            "kind": "bar_skew",
                        })

                    # Outlier risk (IQR-based, sample)
                    outlier_cols = []
                    for col in df_sample.select_dtypes(include=[np.number]).columns:
                        s = pd.to_numeric(df_sample[col], errors="coerce").dropna()
                        if s.size > 10:
                            q1, q3 = s.quantile([0.25, 0.75])
                            iqr = q3 - q1
                            low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
                            frac = float(((s < low) | (s > high)).mean())
                            if frac >= 0.05:
                                outlier_cols.append(col)
                    if outlier_cols:
                        insights.append({
                            "severity": "info",
                            "title": f"Outlier-heavy numerics ({len(outlier_cols)})",
                            "detail": outlier_cols[:topk],
                            "hint": "Robust scaling or clipping may help (IQR).",
                            "kind": "boxplot",
                        })

                    # Correlation clusters (numeric)
                    if inc_corr and not df_sample.select_dtypes(include=[np.number]).empty:
                        corr = df_sample.select_dtypes(include=[np.number]).corr().abs()
                        cols_num = list(corr.columns)
                        parent = {c: c for c in cols_num}
                        def find(x):
                            while parent[x] != x:
                                parent[x] = parent[parent[x]]
                                x = parent[x]
                            return x
                        def union(a,b):
                            ra, rb = find(a), find(b)
                            if ra != rb:
                                parent[rb] = ra
                        for i in range(len(cols_num)):
                            for j in range(i+1, len(cols_num)):
                                if float(corr.iloc[i,j]) >= corr_th:
                                    union(cols_num[i], cols_num[j])
                        clusters = {}
                        for c in cols_num:
                            r = find(c)
                            clusters.setdefault(r, []).append(c)
                        big = [v for v in clusters.values() if len(v) >= 3]
                        if big:
                            insights.append({
                                "severity": "warn",
                                "title": f"Highly correlated clusters (≥{corr_th})",
                                "detail": big[:3],
                                "hint": "Consider dropping redundants or applying feature selection (SFS/PCA).",
                                "kind": "heat_corr_cluster",
                            })

                    # Leakage risk (if target provided)
                    if target_col and target_col in df_sample.columns:
                        tgt = df_sample[target_col]
                        leak_feats = []
                        if pd.api.types.is_numeric_dtype(tgt):
                            num_df = df_sample.select_dtypes(include=[np.number]).copy()
                            for c in num_df.columns:
                                if c == target_col:
                                    continue
                                try:
                                    r = abs(np.corrcoef(pd.to_numeric(df_sample[c], errors="coerce").fillna(0), pd.to_numeric(tgt, errors="coerce").fillna(0))[0,1])
                                    if r >= 0.98:
                                        leak_feats.append(c)
                                except Exception:
                                    continue
                        else:
                            eq_cols = []
                            tc = tgt.astype(str)
                            for c in df_sample.columns:
                                if c == target_col:
                                    continue
                                try:
                                    if (df_sample[c].astype(str) == tc).mean() >= 0.98:
                                        eq_cols.append(c)
                                except Exception:
                                    continue
                            leak_feats.extend(eq_cols)
                        if leak_feats:
                            insights.append({
                                "severity": "error",
                                "title": "Potential target leakage",
                                "detail": leak_feats[:topk],
                                "hint": "Remove or transform leaking features before training.",
                                "kind": "leak",
                            })

                    # Render insight cards with supporting visuals
                    if insights:
                        for ins in insights:
                            sev = ins.get("severity", "info")
                            label = ins.get("title", "Insight")
                            exp = st.expander(label, expanded=(sev in ("error","warn")))
                            with exp:
                                st.caption(ins.get("hint",""))
                                kind = ins.get("kind")
                                detail = ins.get("detail")
                                if kind == "table" and isinstance(detail, list):
                                    st.dataframe(pd.DataFrame(detail), use_container_width=True)
                                elif kind == "bar_unique" and isinstance(detail, list):
                                    d = pd.DataFrame(detail)
                                    ch = alt.Chart(d).mark_bar().encode(x=alt.X("n_unique:Q"), y=alt.Y("column:N", sort="-x"))
                                    st.altair_chart(ch, use_container_width=True)
                                elif kind == "bar_rare" and isinstance(detail, list):
                                    d = pd.DataFrame(detail)
                                    ch = alt.Chart(d).mark_bar(color="#F28E2B").encode(x=alt.X("rare_ratio:Q", axis=alt.Axis(format=".0%")), y=alt.Y("column:N", sort="-x"))
                                    st.altair_chart(ch, use_container_width=True)
                                    # Drilldown distribution
                                    sel = st.selectbox("Inspect one column", d["column"].tolist())
                                    if sel:
                                        vc = df_sample[sel].astype(str).replace({"nan":"<NA>"}).value_counts(dropna=False).head(20).reset_index()
                                        vc.columns = ["value","count"]
                                        bar = alt.Chart(vc).mark_bar().encode(x="count:Q", y=alt.Y("value:N", sort="-x"))
                                        st.altair_chart(bar, use_container_width=True)
                                elif kind == "bar_skew" and isinstance(detail, list):
                                    d = pd.DataFrame(detail)
                                    ch = alt.Chart(d).mark_bar(color="#4C78A8").encode(x="abs_skew:Q", y=alt.Y("column:N", sort="-x"))
                                    st.altair_chart(ch, use_container_width=True)
                                elif kind == "boxplot" and isinstance(detail, list):
                                    cols_pick = detail[: min(5, len(detail))]
                                    if cols_pick:
                                        long = df_sample[cols_pick].melt(var_name="column", value_name="value")
                                        long = long.replace([np.inf, -np.inf], np.nan).dropna()
                                        bp = alt.Chart(long).mark_boxplot(extent="min-max").encode(x=alt.X("value:Q"), y=alt.Y("column:N"))
                                        st.altair_chart(bp, use_container_width=True)
                                elif kind == "heat_corr_cluster" and isinstance(detail, list) and inc_corr:
                                    # Show heatmap for first cluster
                                    cluster = detail[0]
                                    num_cols = [c for c in cluster if c in df_sample.columns]
                                    if num_cols:
                                        corr = df_sample[num_cols].corr()
                                        heat_df = corr.reset_index().melt(id_vars="index", var_name="col", value_name="corr")
                                        heat = alt.Chart(heat_df).mark_rect().encode(
                                            x=alt.X("index:N", title=""), y=alt.Y("col:N", title=""), color=alt.Color("corr:Q", scale=alt.Scale(scheme="redblue"))
                                        )
                                        st.altair_chart(heat, use_container_width=True)
                                elif kind == "leak" and isinstance(detail, list) and target_col:
                                    # Show scatter for first numeric leaking feature
                                    first = None
                                    for c in detail:
                                        if pd.api.types.is_numeric_dtype(df_sample.get(c)) and pd.api.types.is_numeric_dtype(df_sample.get(target_col)):
                                            first = c
                                            break
                                    if first:
                                        sc = alt.Chart(df_sample).mark_circle(size=25, opacity=0.5).encode(x=f"{first}:Q", y=f"{target_col}:Q")
                                        st.altair_chart(sc, use_container_width=True)
                                    else:
                                        d = pd.DataFrame({"feature": detail})
                                        st.dataframe(d, use_container_width=True)

                        st.download_button("Download insights JSON", data=json.dumps(insights, indent=2).encode("utf-8"), file_name="insights.json", mime="application/json")
        # Rules
        with tab_rules:
            if st.button("Run Rule Engine", key="dm_rules"):
                try:
                    if not (MetadataExtractor and ThinkerRuleEngine and df_path):
                        st.warning("Metadata/engine imports missing or dataset not set")
                    else:
                        df = pd.read_csv(df_path, low_memory=False)
                        meta = MetadataExtractor(df, compute_correlations=False).extract()  # type: ignore
                        eng = ThinkerRuleEngine()  # type: ignore
                        acts = eng.decide(meta)
                        st.success(f"Actions: {sum(1 for a in acts if a.get('action')!='calibration_info')}")
                        st.dataframe([a for a in acts if a.get("action")!="calibration_info"][:10], use_container_width=True)
                except Exception as e:
                    st.error(f"Rule engine failed: {e}")
        # Hybrid
        with tab_hybrid:
            st.caption("Quick hybrid advisory (evaluate_hybrid with BC thresholds)")
            if st.button("Run Hybrid Advisory", key="dm_hybrid"):
                try:
                    # Use evaluate_hybrid for a quick summary without executing actions
                    name_map = {
                        "creditcard": "creditcardfraud",
                        "house_Prices": "house_prices",
                        "household_power_consumption": "electric_power_consumption",
                    }
                    stem = Path(df_path).stem
                    truth = Path("ground_truth_templates/real") / f"{name_map.get(stem, stem)}.yaml"
                    cmd = ["python", "research/evaluate_hybrid.py", df_path, str(truth), "--out", "reports/_tmp_demo_eval.json", "--advisory-only"]
                    if bc_model:
                        cmd += ["--bc-model", bc_model, "--threshold", str(thr)]
                    proc = subprocess.run(cmd, capture_output=True, text=True)
                    out_txt = proc.stdout or proc.stderr
                    try:
                        data = json.loads(out_txt.splitlines()[-1])
                        # Scoreboard
                        cols = st.columns(5)
                        cols[0].metric("Coverage", f"{data.get('hybrid',{}).get('coverage',0):.2f}")
                        cols[1].metric("Over-fire", f"{data.get('hybrid',{}).get('over_fire',0):.2f}")
                        cols[2].metric("Net Δ", f"{data.get('net_improvement',0):.2f}")
                        cols[3].metric("Override rate", f"{data.get('override_rate',0)*100:.1f}%")
                        pr = data.get('override_precision')
                        cols[4].metric("Override precision", (f"{pr*100:.1f}%" if isinstance(pr,(int,float)) else "—"))
                    except Exception:
                        st.code(out_txt)
                except Exception as e:
                    st.error(f"Hybrid advisory failed: {e}")
        # Pipeline
        with tab_eval:
            st.caption("GAIL advisory on a single dataset")
            if st.button("Run GAIL Advisory", key="dm_gail_eval"):
                if not (df_path and gail_dir):
                    st.warning("Provide dataset and GAIL dir")
                else:
                    cmd = ["python", "research/evaluate_gail_advisory.py", df_path, str(truth_path if 'truth_path' in locals() else ''), "--gail-dir", gail_dir, "--threshold", str(thr)]
                    proc = subprocess.run(cmd, capture_output=True, text=True)
                    st.code(proc.stdout or proc.stderr)
        with tab_pipeline:
            st.caption("Execute the hybrid pipeline to generate a log")
            advisory_only = st.checkbox("Advisory-only (no overrides)", value=True)
            if st.button("Run Hybrid Pipeline", key="dm_run_pipe"):
                if not df_path:
                    st.warning("Provide dataset path")
                else:
                    cmd = ["python", "research/run_pipeline_hybrid.py", df_path]
                    if bc_model:
                        cmd += ["--model", bc_model, "--threshold", str(thr)]
                    if advisory_only:
                        cmd += ["--advisory"]
                    proc = subprocess.run(cmd, capture_output=True, text=True)
                    out = (proc.stdout or proc.stderr).strip().splitlines()
                    log_hint = out[-1] if out else ""
                    st.success("Pipeline finished")
                    if log_hint:
                        st.write("Log:", log_hint)
        with tab_report:
            st.caption("Generate a Markdown report from the latest log (from Replay dropdown)")
            st.info("Use the Summary mode to generate and preview the report with optional truth + config.")
        with tab_plugins:
            st.caption("Plugins demo")
            st.info("Use the Plugins mode to configure and dry-run user-defined rules. Return here to summarise.")
        with tab_govern:
            st.caption("Governance snapshot")
            reg = Path("metadata/model_registry.json")
            act = Path("metadata/active_model.json")
            if reg.exists():
                try:
                    data = json.loads(reg.read_text(encoding="utf-8"))
                    st.write(f"Registry entries: {len(data)}")
                    if data:
                        st.json(data[-1])
                except Exception:
                    st.code(reg.read_text(encoding="utf-8"))
            if act.exists():
                st.markdown("**Active Model Pointer**")
                st.code(act.read_text(encoding="utf-8"))
        with tab_gail:
            st.caption("GAIL training artifacts")
            gdir = gail_dir or st.text_input("GAIL dir", value="")
            if gdir:
                p_acc = Path(gdir) / "plots" / "training_accuracy.png"
                p_loss = Path(gdir) / "plots" / "training_loss.png"
                if p_acc.exists():
                    st.image(str(p_acc), caption="GAIL Training Accuracy", use_column_width=True)
                if p_loss.exists():
                    st.image(str(p_loss), caption="GAIL Training Loss", use_column_width=True)
            st.info("Use scripts/run_thesis_pipeline.py to generate fresh models + plots.")

if __name__ == "__main__":
    main()

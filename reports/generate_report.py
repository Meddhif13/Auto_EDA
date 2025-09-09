from __future__ import annotations
import hashlib, json, yaml
from pathlib import Path
from typing import Optional, Dict, Any

MANDATORY_SECTIONS = [
    "# AutoEDA Session Report",
    "## Overview",
    "## Action Timeline",
    "## Source Breakdown",
    "## Action Distribution",
    "## Threshold Snapshot",
    "## Override Statistics",
    "## Per-Column Metric Deltas",
    "## Feedback Summary",
]


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _read_optional(path: Optional[str]) -> Optional[str]:
    if not path:
        return None
    p = Path(path)
    if not p.exists():
        return None
    return p.read_text(encoding="utf-8")


def _load_json(path: str) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def generate(log_path: str,
             truth_path: Optional[str] = None,
             *,
             feedback_dir: Optional[str] = None,
             config_path: Optional[str] = None,
             dataset_before: Optional[str] = None,
             dataset_after: Optional[str] = None,
             model_registry: Optional[str] = None,
             model_id: Optional[str] = None) -> Dict[str, Any]:
    """Generate a Markdown session report and structured JSON payload."""
    log = _load_json(log_path)
    session_id = log.get("session_id", "sess")

    # Optional config hash
    cfg_hash = None
    cfg_text = _read_optional(config_path)
    if cfg_text is not None:
        cfg_hash = _sha256_text(cfg_text)

    # Feedback aggregation (simple counts by step)
    approvals = {"approved": 0, "rejected": 0}
    if feedback_dir:
        fb_path = Path(feedback_dir) / f"{session_id}.feedback.json"
        if fb_path.exists():
            try:
                fb = json.loads(fb_path.read_text(encoding="utf-8"))
                for item in fb.get("feedback", []):
                    if item.get("approved"):
                        approvals["approved"] += 1
                    else:
                        approvals["rejected"] += 1
            except Exception:
                pass

    # Ground-truth validation (presence only; unit tests allow None or error)
    validation = None
    if truth_path:
        try:
            truth = yaml.safe_load(Path(truth_path).read_text(encoding="utf-8"))
            # Very light check: ensure keys are present
            if isinstance(truth, dict) and "expected_actions" in truth:
                validation = {"expected_actions": len(truth["expected_actions"]) }
        except Exception as e:
            validation = {"error": str(e)}

    # Collect actions
    steps = log.get("steps", [])
    sources: Dict[str, int] = {}
    for s in steps:
        src = s.get("action", {}).get("source") or "rule"
        sources[src] = sources.get(src, 0) + 1

    # Build markdown
    md_lines = []
    md_lines.append("# AutoEDA Session Report")
    md_lines.append("")
    md_lines.append("## Overview")
    md_lines.append(f"Session: `{session_id}`  ")
    if cfg_hash:
        md_lines.append(f"Config Hash: `{cfg_hash}`  ")
    md_lines.append("")

    # Optional ground truth validation summary
    if validation is not None:
        md_lines.append("## Ground Truth Validation")
        if isinstance(validation, dict) and "expected_actions" in validation:
            md_lines.append(f"Expected actions in truth: {validation['expected_actions']}")
        elif isinstance(validation, dict) and "error" in validation:
            md_lines.append(f"Error reading truth: {validation['error']}")
        md_lines.append("")

    md_lines.append("## Action Timeline")
    for s in steps:
        a = s.get("action", {})
        act = a.get("action")
        col = a.get("column", "")
        src = a.get("source", "")
        rationale = a.get("rationale", "")
        line = f"- step {s.get('step')}: `{act}` {col} [{src}] {rationale}"
        md_lines.append(line)
    md_lines.append("")

    md_lines.append("## Source Breakdown")
    # Deterministic ordering: sort by source name
    md_lines.append("| Source | Count |")
    md_lines.append("|--------|-------|")
    for src in sorted(sources.keys()):
        md_lines.append(f"| {src} | {sources[src]} |")
    md_lines.append("")

    # (Action Distribution moved below Threshold Snapshot to keep sections isolated)

    md_lines.append("## Threshold Snapshot")
    # We include a stub section – detailed diffs belong to other tools
    md_lines.append("(No threshold deltas captured in this report.)")
    md_lines.append("")

    md_lines.append("## Override Statistics")
    # Simple placeholder: count actions with original_action present
    overrides = [s for s in steps if s.get("action", {}).get("original_action")]
    md_lines.append(f"Overrides observed: {len(overrides)}")
    md_lines.append("")

    md_lines.append("## Per-Column Metric Deltas")
    md_lines.append("(QC deltas are tracked in evaluation runs; not embedded here.)")
    md_lines.append("")

    # Action distribution summary (sorted by count desc, then action asc)
    action_counts: Dict[str, int] = {}
    for s in steps:
        act = s.get("action", {}).get("action")
        if act:
            action_counts[act] = action_counts.get(act, 0) + 1
    md_lines.append("## Action Distribution")
    md_lines.append("| Action | Count |")
    md_lines.append("|--------|-------|")
    for action, count in sorted(action_counts.items(), key=lambda kv: (-kv[1], kv[0])):
        md_lines.append(f"| {action} | {count} |")
    md_lines.append("")

    # Optional dataset profiles section
    if dataset_before or dataset_after:
        md_lines.append("## Dataset Profiles")
        if dataset_before:
            md_lines.append("### Before")
            md_lines.append(f"{Path(dataset_before).name}")
        if dataset_after:
            md_lines.append("### After")
            md_lines.append(f"{Path(dataset_after).name}")
        md_lines.append("")

    # Optional feedback summary
    md_lines.append("## Feedback Summary")
    md_lines.append(f"Approved: {approvals['approved']}  Rejected: {approvals['rejected']}")

    payload: Dict[str, Any] = {
        "markdown": "\n".join(md_lines) + "\n",
        "config": {"hash": cfg_hash} if cfg_hash else {},
        "validation": validation,
    }

    # Optional model registry embedding
    if model_registry and model_id:
        try:
            reg = json.loads(Path(model_registry).read_text(encoding="utf-8"))
            entry = None
            if isinstance(reg, list):
                for e in reg:
                    if e.get("model_id") == model_id:
                        entry = e
                        break
            payload["model_registry_entry"] = entry
            if entry is not None:
                payload["markdown"] += "\n## Model Registry\n\n"
                payload["markdown"] += f"Model ID: `{model_id}`\n\n"
        except Exception:
            payload["model_registry_entry"] = None

    return payload


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("log", help="Session log JSON")
    p.add_argument("--truth")
    p.add_argument("--feedback-dir")
    p.add_argument("--config")
    p.add_argument("--dataset-before")
    p.add_argument("--dataset-after")
    p.add_argument("--out-markdown")
    p.add_argument("--out-json")
    p.add_argument("--model-registry")
    p.add_argument("--model-id")
    args = p.parse_args()
    out = generate(args.log, args.truth, feedback_dir=args.feedback_dir, config_path=args.config,
                   dataset_before=args.dataset_before, dataset_after=args.dataset_after,
                   model_registry=args.model_registry, model_id=args.model_id)
    if args.out_markdown:
        Path(args.out_markdown).write_text(out["markdown"], encoding="utf-8")
    if args.out_json:
        Path(args.out_json).write_text(json.dumps(out, indent=2), encoding="utf-8")

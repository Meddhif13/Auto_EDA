"""Registry Manager utilities: activate, rollback, list.

Implements:
 - activate: set active pointer to a given model_id present in registry
 - rollback: revert active pointer to previous chain entry (parent of current active)
 - list: print summary table (model_id, created_utc, val_accuracy, active*)
"""
from __future__ import annotations

import argparse, json, sys, datetime
from pathlib import Path
from typing import List, Dict, Any

REGISTRY_PATH = Path("metadata/model_registry.json")
ACTIVE_POINTER_PATH = Path("metadata/active_model.json")


def _load() -> List[Dict[str, Any]]:
    if not REGISTRY_PATH.exists():
        return []
    try:
        data = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
    except Exception as e:
        raise SystemExit(f"Failed reading registry: {e}")
    if not isinstance(data, list):
        raise SystemExit("Registry must be a JSON list")
    return data


def _active_id() -> str | None:
    if not ACTIVE_POINTER_PATH.exists():
        return None
    try:
        obj = json.loads(ACTIVE_POINTER_PATH.read_text(encoding="utf-8"))
        return obj.get("active_model_id")
    except Exception:
        return None


def list_models() -> None:
    entries = _load()
    active = _active_id()
    for e in entries:
        flag = "*" if e.get("model_id") == active else " "
        print(f"{flag} {e.get('model_id')} {e.get('created_utc')} acc={e.get('val_accuracy')}")


def activate(model_id: str) -> None:
    entries = _load()
    for e in entries:
        if e.get("model_id") == model_id:
            ACTIVE_POINTER_PATH.parent.mkdir(parents=True, exist_ok=True)
            pointer = {
                "active_model_id": model_id,
                "entry_hash": e.get("entry_hash"),
                "model_path": e.get("model_path"),
                "metrics_path": e.get("metrics_path"),
                "sidecar_path": e.get("sidecar_path"),
                "sidecar_hash": e.get("sidecar_hash"),
                "updated_utc": datetime.datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ"),
            }
            ACTIVE_POINTER_PATH.write_text(json.dumps(pointer, indent=2, sort_keys=True), encoding="utf-8")
            print(json.dumps({"activated": model_id}))
            return
    raise SystemExit(f"model_id not found: {model_id}")


def rollback() -> None:
    entries = _load()
    if not entries:
        raise SystemExit("Registry empty")
    active = _active_id()
    if not active:
        raise SystemExit("No active model set")
    # find active entry
    idx = None
    for i, e in enumerate(entries):
        if e.get("model_id") == active:
            idx = i
            break
    if idx is None:
        raise SystemExit("Active model missing from registry")
    if idx == 0:
        raise SystemExit("Cannot rollback: active is first entry")
    prev_entry = entries[idx - 1]
    pointer = {
        "active_model_id": prev_entry.get("model_id"),
        "entry_hash": prev_entry.get("entry_hash"),
        "model_path": prev_entry.get("model_path"),
        "metrics_path": prev_entry.get("metrics_path"),
        "sidecar_path": prev_entry.get("sidecar_path"),
        "sidecar_hash": prev_entry.get("sidecar_hash"),
        "updated_utc": datetime.datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    ACTIVE_POINTER_PATH.write_text(json.dumps(pointer, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps({"rolled_back_to": prev_entry.get("model_id")}))


def main():
    ap = argparse.ArgumentParser(description="Model registry manager")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list", help="List registered models")
    a = sub.add_parser("activate", help="Activate an existing model")
    a.add_argument("model_id")
    sub.add_parser("rollback", help="Rollback to previous model in chain")
    args = ap.parse_args()
    if args.cmd == "list":
        list_models()
    elif args.cmd == "activate":
        activate(args.model_id)
    elif args.cmd == "rollback":
        rollback()
    else:  # pragma: no cover
        ap.print_help()


if __name__ == "__main__":  # pragma: no cover
    main()

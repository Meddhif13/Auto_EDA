"""Model artifact vs registry guard.

Ensures every *.pkl under learning/models has a corresponding entry
in metadata/model_registry.json. Intended for CI gating.

Exit codes:
 0 OK
 1 Missing registry file (warn)
 2 Unregistered model artifacts found
"""
from __future__ import annotations

from pathlib import Path
import json, sys

MODELS_DIR = Path("learning/models")
REGISTRY_PATH = Path("metadata/model_registry.json")


def main() -> int:
    if not REGISTRY_PATH.exists():
        print("[warn] model registry missing; skip enforcement")
        return 1
    try:
        reg = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
    except Exception as e:
        print(f"[error] failed to parse registry: {e}")
        return 1
    registered = {entry.get("model_path") for entry in reg if isinstance(entry, dict)}
    if not MODELS_DIR.exists():
        return 0
    unregistered = []
    for p in MODELS_DIR.rglob("*.pkl"):
        # normalize path string like in registry (script stores str(Path))
        sp = str(p)
        if sp not in registered:
            unregistered.append(sp)
    if unregistered:
        print("[fail] Unregistered model artifacts detected:")
        for u in unregistered:
            print(" -", u)
        return 2
    print("[ok] All model artifacts registered")
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
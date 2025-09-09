from __future__ import annotations

import json, hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Any, List, Tuple


def _bucket(state: Dict[str, Any]) -> str:
    # Simple bucketing by semantic_type and is_constant flag
    sem = str(state.get("semantic_type", "unknown"))
    is_const = int(state.get("is_constant", 0))
    return f"{sem}|c{is_const}"


@dataclass
class SimplePolicy:
    # Mapping: bucket -> action -> count
    counts: Dict[str, Dict[str, int]]

    @classmethod
    def train_from_trajectories(cls, paths: List[str]) -> "SimplePolicy":
        counts: Dict[str, Dict[str, int]] = {}
        for p in paths:
            with open(p, "r", encoding="utf-8") as f:
                for line in f:
                    try:
                        rec = json.loads(line)
                    except Exception:
                        continue
                    state = rec.get("state", {})
                    action = rec.get("action")
                    if not isinstance(action, str):
                        continue
                    b = _bucket(state)
                    counts.setdefault(b, {})
                    counts[b][action] = counts[b].get(action, 0) + 1
        return cls(counts)

    def predict(self, state: Dict[str, Any]) -> Tuple[str, float]:
        b = _bucket(state)
        options = self.counts.get(b) or {}
        if not options:
            # default safe action: no-op equivalent (remove_outliers tends to be benign in this context)
            return "remove_outliers", 0.0
        total = sum(options.values())
        best = max(options.items(), key=lambda kv: kv[1])
        return best[0], (best[1] / total) if total > 0 else 0.0

    def save(self, path: str) -> str:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        payload: Dict[str, Any] = {"counts": self.counts}
        txt = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        h = hashlib.sha256(txt.encode("utf-8")).hexdigest()
        payload["hash"] = h
        Path(path).write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
        return h

    @classmethod
    def load(cls, path: str) -> "SimplePolicy":
        obj = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(counts=obj.get("counts", {}))

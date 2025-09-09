from __future__ import annotations

"""Lightweight user-rule plugin loader.

Allows end-users to register additional rule functions without modifying the
core rule engine. Plugins are specified in the config under:

  user_rules:
    enabled: true
    plugins:
      - "plugins/my_rule.py"                  # load module, default callable: apply
      - "plugins/other.py:my_custom_apply"    # load named callable
      - "my_pkg.rules:rule_fn"                # load from importable module path
    strict: false                              # if true, raise on plugin errors

Each plugin callable must have signature:

  def apply(metadata: dict, config: dict, current_actions: list[dict]) -> list[dict]

It should return action dicts with keys: action (str), column (str), optional
params (dict), rationale (str). Invalid entries are ignored with a warning.
"""

from importlib import import_module
from importlib.util import spec_from_file_location, module_from_spec
from pathlib import Path
from typing import Any, Callable, Iterable, List, Tuple


Action = dict
PluginFn = Callable[[dict, dict, List[Action]], List[Action]]


def _validate_action(a: Any) -> Action | None:
    if not isinstance(a, dict):
        return None
    act = a.get("action")
    col = a.get("column")
    if not isinstance(act, str) or not act:
        return None
    if not isinstance(col, str) or not col:
        return None
    out = dict(a)
    # Normalize optional fields
    if "params" in out and not isinstance(out["params"], dict):
        out["params"] = {}
    if "rationale" in out and not isinstance(out.get("rationale"), str):
        out["rationale"] = str(out["rationale"])
    return out


def _load_from_file(path: Path) -> Any:
    spec = spec_from_file_location(path.stem, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load plugin from {path}")
    mod = module_from_spec(spec)
    spec.loader.exec_module(mod)  # type: ignore[arg-type]
    return mod


def _resolve_callable(spec_str: str) -> Tuple[str, PluginFn]:
    """Resolve a plugin spec into (name, callable).

    Spec forms:
      - path/to/file.py[:callable]
      - package.module[:callable]
    Default callable name: 'apply'.
    """
    target = spec_str.strip()
    func_name = "apply"
    if ":" in target:
        target, func_name = target.split(":", 1)
        func_name = func_name.strip() or "apply"
    if target.endswith(".py") or Path(target).exists():
        mod = _load_from_file(Path(target))
    else:
        mod = import_module(target)
    fn = getattr(mod, func_name, None)
    if not callable(fn):
        raise AttributeError(f"Plugin callable '{func_name}' not found in {spec_str}")
    name = getattr(mod, "__name__", Path(target).stem)
    pretty = f"{name}:{func_name}"
    return pretty, fn  # type: ignore[return-value]


def load_plugins(plugin_specs: Iterable[str], strict: bool = False) -> List[Tuple[str, PluginFn]]:
    loaded: List[Tuple[str, PluginFn]] = []
    for spec in plugin_specs or []:
        try:
            loaded.append(_resolve_callable(spec))
        except Exception as e:
            msg = f"[plugin_loader] Skipping plugin '{spec}': {e}"
            if strict:
                raise RuntimeError(msg) from e
            print(msg)
    return loaded


def apply_plugins(plugins: List[Tuple[str, PluginFn]], metadata: dict, config: dict, actions_so_far: List[Action], strict: bool = False) -> List[Action]:
    out: List[Action] = []
    for name, fn in plugins:
        try:
            produced = fn(metadata, config, list(actions_so_far)) or []
        except Exception as e:
            if strict:
                raise
            print(f"[plugin_loader] Plugin '{name}' failed: {e}")
            continue
        for a in produced:
            va = _validate_action(a)
            if va is None:
                print(f"[plugin_loader] Plugin '{name}' returned invalid action: {a}")
                continue
            # annotate provenance for traceability
            if "rationale" not in va:
                va["rationale"] = f"user_rule:{name}"
            out.append(va)
    return out


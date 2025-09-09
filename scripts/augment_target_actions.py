from __future__ import annotations

import argparse, json, glob, random
from pathlib import Path
from typing import List, Dict, Any


def load_jsonl(path: str) -> List[Dict[str, Any]]:
    out = []
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            try:
                out.append(json.loads(line))
            except Exception:
                continue
    return out


def write_jsonl(path: str, rows: List[Dict[str, Any]]) -> None:
    with open(path, 'w', encoding='utf-8') as f:
        for r in rows:
            f.write(json.dumps(r) + '\n')


def augment(paths: List[str], target_actions: List[str], factor: float, drop_stop: bool) -> List[str]:
    produced: List[str] = []
    for p in paths:
        rows = load_jsonl(p)
        base = [r for r in rows if (not drop_stop or str(r.get('action')) != 'STOP')]
        aug: List[Dict[str, Any]] = list(base)
        # collect target-class rows
        by_action: Dict[str, List[Dict[str, Any]]] = {}
        for r in base:
            a = str(r.get('action'))
            if a in target_actions:
                by_action.setdefault(a, []).append(r)
        # oversample each target class by given factor
        for a, samples in by_action.items():
            if not samples:
                continue
            k = max(1, int(round((factor - 1.0) * len(samples))))
            pool = samples
            for _ in range(k):
                r = random.choice(pool)
                # light jitter: bump a 'step' counter to avoid identical duplicates
                rr = dict(r)
                st = dict(rr.get('state', {}))
                st['step'] = int(st.get('step', 0)) + 1
                rr['state'] = st
                aug.append(rr)
        out_path = Path(p).with_suffix('').as_posix() + f".tgtaug.jsonl"
        write_jsonl(out_path, aug)
        produced.append(out_path)
    return produced


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--trajectories', nargs='+', required=True, help='Glob(s) or files')
    ap.add_argument('--targets', nargs='+', required=True, help='Actions to oversample')
    ap.add_argument('--factor', type=float, default=3.0, help='Oversampling multiplier for target actions')
    ap.add_argument('--drop-stop', action='store_true')
    ap.add_argument('--out-list', default='reports/augmented_targets.txt')
    args = ap.parse_args()

    # expand globs
    files: List[str] = []
    for p in args.trajectories:
        if any(ch in p for ch in '*?[]'):
            files.extend(sorted(glob.glob(p)))
        else:
            files.append(p)
    files = sorted(set(files))

    produced = augment(files, args.targets, args.factor, args.drop_stop)
    Path(args.out_list).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_list).write_text('\n'.join(produced), encoding='utf-8')
    print('\n'.join(produced))


if __name__ == '__main__':
    main()

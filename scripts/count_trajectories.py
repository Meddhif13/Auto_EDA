from __future__ import annotations
import argparse, json, glob
from pathlib import Path

def count_lines(path: str) -> int:
    n = 0
    with open(path, 'r', encoding='utf-8', errors='ignore') as f:
        for _ in f:
            n += 1
    return n

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--pattern', default='learning/data/trajectories/real_*.jsonl')
    args = ap.parse_args()
    files = sorted(glob.glob(args.pattern))
    per_file = {}
    total = 0
    for p in files:
        c = count_lines(p)
        per_file[p] = c
        total += c
    print(json.dumps({'per_file': per_file, 'total': total}, indent=2))

if __name__ == '__main__':
    main()

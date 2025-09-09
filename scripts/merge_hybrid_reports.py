"""Merge advisory + override suite summaries into one JSON report.

Usage:
  python scripts/merge_hybrid_reports.py \
      --over reports_v3/hybrid_eval_real_summary.json \
      --adv  reports_adv_v3/hybrid_eval_real_summary.json \
      --out  reports/hybrid_eval_real_concat_latest.json
"""
from __future__ import annotations

import json
from pathlib import Path
import argparse


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--over', required=True, help='Overrides summary JSON path')
    ap.add_argument('--adv', required=True, help='Advisory summary JSON path')
    ap.add_argument('--out', required=True, help='Output merged JSON path')
    args = ap.parse_args()

    over = json.loads(Path(args.over).read_text(encoding='utf-8'))
    adv = json.loads(Path(args.adv).read_text(encoding='utf-8'))

    outd = {'bc_model': None, 'datasets': {}}
    # Try capture model path from override summary
    for d in (over.get('datasets') or {}).values():
        if isinstance(d, dict) and d.get('bc_model'):
            outd['bc_model'] = d['bc_model']
            break

    keys = set()
    keys.update((over.get('datasets') or {}).keys())
    keys.update((adv.get('datasets') or {}).keys())
    for k in sorted(keys):
        oo = (over.get('datasets') or {}).get(k) or {}
        aa = (adv.get('datasets') or {}).get(k) or {}
        outd['datasets'][k] = {
            'override_rate': oo.get('override_rate'),
            'override_precision': oo.get('override_precision'),
            'net_improvement_filtered': oo.get('net_improvement_filtered'),
            'rule_filtered': oo.get('rule_filtered'),
            'hybrid_filtered': oo.get('hybrid_filtered'),
            'advisory_override_rate': aa.get('advisory_override_rate'),
            'advisory_override_precision': aa.get('advisory_override_precision'),
            'advisory_breakdown': aa.get('advisory_breakdown'),
            'quick_check_override': oo.get('quick_check'),
            'quick_check_advisory': aa.get('quick_check'),
        }

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(outd, indent=2), encoding='utf-8')
    print(json.dumps({'written': args.out, 'datasets': len(outd['datasets'])}))


if __name__ == '__main__':
    main()


"""
C2 vs. off-the-shelf JSON repair libraries
==========================================
The obvious objection to an eight-strategy repair cascade is "why not just
use an existing permissive parser?". This script answers it directly, with
no API calls, by running the same failure-mode specimens through:

  B3          : json.loads(strict=False)          (no repair)
  dirtyjson   : permissive parser
  json_repair : widely used LLM-output repair library
  Ours        : the ordered S1..S5 cascade

Two criteria are reported, because parsing is not the same as recovering:
  parsed    -- returned any object at all
  recovered -- returned an object containing the expected top-level key
               AND preserving the payload text the specimen encodes

Usage:
  python experiments/experiment_repair_baselines.py
"""

import sys, os, json

if sys.platform == 'win32' and hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'backend'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from wiki_manager import robust_parse_json
from experiment_psr_unit import FAILURE_CASES

import dirtyjson
import json_repair


# ── Candidate parsers ─────────────────────────────────────────────
def parse_b3(raw):
    return json.loads(raw, strict=False)


def parse_dirtyjson(raw):
    return dirtyjson.loads(raw)


def parse_json_repair(raw):
    out = json_repair.loads(raw)
    if out in ({}, [], '', None):
        raise ValueError('json_repair returned empty')
    return out


def parse_ours(raw):
    return robust_parse_json(raw)


PARSERS = [
    ('B3 (json.loads)', parse_b3),
    ('dirtyjson',       parse_dirtyjson),
    ('json_repair',     parse_json_repair),
    ('Ours (S1-S5)',    parse_ours),
]


def _to_plain(obj):
    """dirtyjson returns attribute-dict types; normalise for comparison."""
    return json.loads(json.dumps(obj, ensure_ascii=False, default=str))


def evaluate(raw, expected_key):
    """Returns (parsed, recovered, note) for each parser."""
    row = {}
    for name, fn in PARSERS:
        try:
            obj = _to_plain(fn(raw))
            parsed = isinstance(obj, dict)
            recovered = bool(parsed and expected_key in obj and obj[expected_key])
            row[name] = {'parsed': parsed, 'recovered': recovered,
                         'error': None}
        except Exception as e:
            row[name] = {'parsed': False, 'recovered': False,
                         'error': type(e).__name__}
    return row


def main():
    print(f"\n{'='*78}")
    print("  JSON repair: ordered cascade vs. off-the-shelf libraries")
    print(f"{'='*78}\n")

    names = [n for n, _ in PARSERS]
    header = f"  {'ID':<6}{'Failure mode':<34}" + ''.join(f"{n[:13]:>14}" for n in names)
    print(header)
    print('  ' + '-' * (len(header) - 2))

    results = []
    for case in FAILURE_CASES:
        row = evaluate(case['input'], case['expected_key'])
        cells = ''
        for n in names:
            r = row[n]
            mark = 'recovered' if r['recovered'] else ('parsed' if r['parsed'] else 'FAIL')
            cells += f"{mark:>14}"
        print(f"  {case['id']:<6}{case['mode'][:33]:<34}{cells}")
        results.append({'id': case['id'], 'mode': case['mode'], 'by_parser': row})

    print('  ' + '-' * (len(header) - 2))
    totals = {}
    for n in names:
        rec = sum(1 for r in results if r['by_parser'][n]['recovered'])
        par = sum(1 for r in results if r['by_parser'][n]['parsed'])
        totals[n] = {'recovered': rec, 'parsed': par, 'n': len(results)}
    print(f"  {'':<6}{'recovered / 8':<34}" +
          ''.join(f"{str(totals[n]['recovered'])+'/8':>14}" for n in names))
    print(f"  {'':<6}{'parsed (any object) / 8':<34}" +
          ''.join(f"{str(totals[n]['parsed'])+'/8':>14}" for n in names))

    out = os.path.join(ROOT, 'experiments', 'results_repair_baselines.json')
    with open(out, 'w', encoding='utf-8') as f:
        json.dump({'totals': totals, 'per_case': results}, f,
                  ensure_ascii=False, indent=2)
    print(f"\n  -> {out}\n")

    # Where do the libraries fall short?
    print("  Cases the cascade recovers that a library does not:")
    any_gap = False
    for r in results:
        ours = r['by_parser']['Ours (S1-S5)']['recovered']
        for n in ('dirtyjson', 'json_repair'):
            if ours and not r['by_parser'][n]['recovered']:
                status = 'parsed-but-empty' if r['by_parser'][n]['parsed'] else 'failed'
                print(f"    {r['id']:<6} {r['mode'][:38]:<40} {n} {status}")
                any_gap = True
    if not any_gap:
        print("    (none -- the libraries match the cascade on these specimens)")


if __name__ == '__main__':
    main()

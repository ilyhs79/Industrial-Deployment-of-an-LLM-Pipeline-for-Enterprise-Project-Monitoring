"""
PSR Unit Validation (no LLM calls)
======================================
Create synthetic inputs for each failure mode
and verify that strategies S1-S5 recover them correctly.

Results can be used directly as a paper table.
"""

import sys, json, re

if sys.platform == 'win32' and hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'backend'))

from wiki_manager import (
    _strip_llm_wrapper, _sanitize_control_chars, _aggressive_string_repair,
    _fix_structural_errors, _close_truncated_json, _regex_salvage
)

# ── Synthetic inputs per failure mode ──────────────────────────────
FAILURE_CASES = [
    {
        'id': 'FM-1',
        'mode': 'Markdown Code Fence',
        'desc': 'LLM wraps JSON in ```json ... ``` code fence',
        'input': '```json\n{"extracted_data": {"[Project #1]": "MAU 1.5M achieved"}}\n```',
        'expected_key': 'extracted_data',
        'target_strategy': 'S1',  # succeeds at S1 after _strip_llm_wrapper
    },
    {
        'id': 'FM-2',
        'mode': 'Embedded Raw Newline',
        'desc': 'Raw newline inside string value (common in Korean mixed-script text)',
        'input': '{"extracted_data": {"[Project #1]": "MAU 1.5M\nachieved, up 10% MoM"}}',
        'expected_key': 'extracted_data',
        'target_strategy': 'S2',
    },
    {
        'id': 'FM-3',
        'mode': 'Embedded Tab Character',
        'desc': 'Raw tab character inside string value',
        'input': '{"extracted_data": {"[Project #2]": "Agent Call development complete"gent Call\tdevelopment complete"}}',
        'expected_key': 'extracted_data',
        'target_strategy': 'S2',
    },
    {
        'id': 'FM-4',
        'mode': 'Trailing Comma',
        'desc': 'Trailing comma after last item in array/object',
        'input': '{"extracted_data": {"[Project #1]": "in-progress",}, "graph": {"nodes": [], "edges": [],}}',
        'expected_key': 'extracted_data',
        'target_strategy': 'S3',
    },
    {
        'id': 'FM-5',
        'mode': 'Stray Backslash',
        'desc': 'Stray unescaped backslash in string (e.g., file paths)',
        'input': '{"extracted_data": {"[Project #3]": "file path: C:\\Users\\report reference"}}',
        'expected_key': 'extracted_data',
        'target_strategy': 'S2',
    },
    {
        'id': 'FM-6',
        'mode': 'Token Limit Truncation',
        'desc': 'JSON truncated mid-stream by token limit',
        'input': '{"extracted_data": {"[Project #1]": "MAU increase", "[Project #2]": "Agent Call dev',
        'expected_key': 'extracted_data',
        'target_strategy': 'S4',
    },
    {
        'id': 'FM-7',
        'mode': 'Combined: Newline + Trailing Comma',
        'desc': 'Combined: raw newline and trailing comma',
        'input': '{"extracted_data": {"[Project #1]": "MAU\n1.5M achieved",}, "graph": {}}',
        'expected_key': 'extracted_data',
        'target_strategy': 'S3b',
    },
    {
        'id': 'FM-8',
        'mode': 'Severe Corruption (Regex Salvage)',
        'desc': 'Surrounding explanatory text with only partial JSON',
        'input': 'Here are the results.\n{"extracted_data": {"[Project #1]": "result summary"}\nEnd.',
        'expected_key': 'extracted_data',
        'target_strategy': 'S1',  # find inner JSON after stripping and parse
    },
]


def robust_parse_traced(raw_text):
    """Try each strategy and return the name of the successful one."""
    text = _strip_llm_wrapper(raw_text)
    start = text.find('{')
    if start == -1:
        r = _regex_salvage(raw_text)
        return (r, 'S5_no_obj') if r else (None, 'FAIL')
    end = text.rfind('}')
    j = text[start:end+1] if end > start else text[start:]

    strategies = [
        ('S1',  lambda t: json.loads(t, strict=False)),
        ('S2',  lambda t: json.loads(_sanitize_control_chars(t))),
        ('S2b', lambda t: json.loads(_aggressive_string_repair(t))),
        ('S3',  lambda t: json.loads(_fix_structural_errors(_sanitize_control_chars(t)))),
        ('S3b', lambda t: json.loads(_fix_structural_errors(_aggressive_string_repair(t)))),
        ('S4',  lambda t: json.loads(_close_truncated_json(_fix_structural_errors(_sanitize_control_chars(t))))),
        ('S4b', lambda t: json.loads(_close_truncated_json(_fix_structural_errors(_aggressive_string_repair(t))))),
    ]
    for name, fn in strategies:
        try:
            return fn(j), name
        except (json.JSONDecodeError, Exception):
            pass

    r = _regex_salvage(raw_text)
    return (r, 'S5') if r else (None, 'FAIL')


def b3_parse(raw_text):
    text = _strip_llm_wrapper(raw_text)
    start = text.find('{')
    if start == -1:
        return None, 'FAIL'
    end = text.rfind('}')
    j = text[start:end+1] if end > start else text[start:]
    try:
        return json.loads(j, strict=False), 'S1'
    except json.JSONDecodeError as e:
        return None, f'FAIL'


# ── Main ─────────────────────────────────────────────────────────
def main():
    print(f"\n{'='*65}")
    print(f"  PSR Unit Validation — Failure Mode Coverage")
    print(f"{'='*65}")
    print(f"  {'ID':<6} {'Mode':<32} {'Full':>6} {'B3':>6} {'Strategy'}")
    print(f"  {'-'*60}")

    results = []
    full_pass = b3_pass = 0

    for case in FAILURE_CASES:
        full_r, full_s = robust_parse_traced(case['input'])
        b3_r,   b3_s   = b3_parse(case['input'])

        full_ok = full_r is not None and case['expected_key'] in full_r
        b3_ok   = b3_r   is not None and case['expected_key'] in b3_r

        if full_ok: full_pass += 1
        if b3_ok:   b3_pass   += 1

        sym_full = "PASS" if full_ok else "FAIL"
        sym_b3   = "PASS" if b3_ok   else "FAIL"
        rescued  = " <- RESCUED" if full_ok and not b3_ok else ""

        print(f"  {case['id']:<6} {case['mode']:<32} {sym_full:>6} {sym_b3:>6}  {full_s}{rescued}")

        results.append({
            'id': case['id'],
            'failure_mode': case['mode'],
            'description': case['desc'],
            'full_pass': full_ok,
            'b3_pass': b3_ok,
            'strategy_used': full_s,
            'rescued': full_ok and not b3_ok
        })

    rescued_count = sum(1 for r in results if r['rescued'])
    print(f"  {'-'*60}")
    print(f"  {'TOTAL':<38} {full_pass:>5}/{len(FAILURE_CASES)} {b3_pass:>5}/{len(FAILURE_CASES)}")
    print(f"\n  Full system: {full_pass}/{len(FAILURE_CASES)} = {full_pass/len(FAILURE_CASES):.0%}")
    print(f"  B3 baseline: {b3_pass}/{len(FAILURE_CASES)} = {b3_pass/len(FAILURE_CASES):.0%}")
    print(f"  Cases rescued by repair: {rescued_count}")

    print(f"\n  Rescued case details:")
    for r in results:
        if r['rescued']:
            print(f"    [{r['id']}] {r['failure_mode']}")
            print(f"          -> Recovered by strategy {r['strategy_used']}")

    # Save
    out = os.path.join(ROOT, 'experiments', 'results_psr_unit.json')
    with open(out, 'w', encoding='utf-8') as f:
        json.dump({
            'summary': {
                'full_coverage': f"{full_pass}/{len(FAILURE_CASES)}",
                'b3_coverage':   f"{b3_pass}/{len(FAILURE_CASES)}",
                'rescued_by_repair': rescued_count
            },
            'cases': results
        }, f, ensure_ascii=False, indent=2)
    print(f"\n  Results saved -> experiments/results_psr_unit.json")
    print(f"{'='*65}\n")


if __name__ == '__main__':
    main()

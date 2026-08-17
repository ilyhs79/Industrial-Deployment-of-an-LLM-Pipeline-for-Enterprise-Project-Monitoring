"""
Repair completeness: does the 4096-budget + repair path recover the same
DATA as the 8192-budget (no-truncation) path, or does it just make
truncated output parseable while silently dropping whatever generation
had not reached yet?

PSR only asks "did it parse" (parseable != complete). This re-runs the
5 documents that needed S4 (bracket-stack truncation closure) under
gpt-4.1-mini at max_tokens=4096, and compares extracted project count /
graph size against the same documents run at max_tokens=8192 (which
completes without truncating -- see results_psr_gpt_41_mini.json,
S1 for all 22 docs).

This is the empirical check behind reframing C2 as: repair is not "more
necessary for newer backbones" (that was the 4096-vs-8192 artifact) but
"a cost-effective substitute for a larger token budget, IF it recovers
comparable data" -- which this script tests directly rather than assumes.

Usage:
  python experiments/experiment_repair_completeness.py
"""
import sys, os, json

if sys.platform == 'win32' and hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BACKEND = os.path.join(ROOT, 'backend')
RAW_DIR = os.path.join(BACKEND, 'raw')
sys.path.insert(0, BACKEND)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from dotenv import load_dotenv
load_dotenv(os.path.join(BACKEND, '.env'))

from llm_client import generate_text
import experiment_psr as PSR

with open(os.path.join(ROOT, 'experiments', '_pre8192_backup', 'results_psr_gpt_41_mini.json'), encoding='utf-8') as f:
    prior = json.load(f)

TARGET_DOCS = [r['doc'] for r in prior['per_doc'] if not r.get('b3_success')]
print(f"[INFO] Testing {len(TARGET_DOCS)} docs that needed S4 repair at max_tokens=4096\n")

os.environ['LLM_MODEL_NAME'] = 'gpt-4.1-mini'

results = []
for fname in TARGET_DOCS:
    fpath = os.path.join(RAW_DIR, fname)
    with open(fpath, encoding='utf-8') as f:
        text = f.read()
    doc = {'title': fname, 'text': text}
    user_content = PSR.build_user_content(doc)

    print(f"[{fname[:50]}]")

    # Constrained path: 4096 budget, full repair cascade applied
    raw_4096, meta_4096 = generate_text(
        system_prompt=PSR.SYSTEM_PROMPT, user_content=user_content,
        temperature=0.1, max_tokens=4096, return_meta=True)
    parsed_4096, strategy_4096 = PSR.robust_parse_json_instrumented(raw_4096)

    # Unconstrained path: 8192 budget, should need no repair
    raw_8192, meta_8192 = generate_text(
        system_prompt=PSR.SYSTEM_PROMPT, user_content=user_content,
        temperature=0.1, max_tokens=8192, return_meta=True)
    parsed_8192, strategy_8192 = PSR.robust_parse_json_instrumented(raw_8192)

    def summarize(parsed):
        if not parsed:
            return {'projects': 0, 'proj_names': [], 'nodes': 0, 'edges': 0,
                    'total_summary_chars': 0}
        ed = parsed.get('extracted_data', {}) or {}
        g = parsed.get('graph', {}) or {}
        return {
            'projects': len(ed),
            'proj_names': list(ed.keys()),
            'nodes': len(g.get('nodes', []) or []),
            'edges': len(g.get('edges', []) or []),
            'total_summary_chars': sum(len(v) for v in ed.values() if isinstance(v, str)),
        }

    s4096 = summarize(parsed_4096)
    s8192 = summarize(parsed_8192)

    missing = sorted(set(s8192['proj_names']) - set(s4096['proj_names']))

    row = {
        'doc': fname,
        'completion_tokens_4096run': meta_4096.get('completion_tokens'),
        'completion_tokens_8192run': meta_8192.get('completion_tokens'),
        'repair_strategy_4096': strategy_4096,
        'projects_4096_repaired': s4096['projects'],
        'projects_8192_reference': s8192['projects'],
        'summary_chars_4096_repaired': s4096['total_summary_chars'],
        'summary_chars_8192_reference': s8192['total_summary_chars'],
        'nodes_4096_repaired': s4096['nodes'],
        'nodes_8192_reference': s8192['nodes'],
        'edges_4096_repaired': s4096['edges'],
        'edges_8192_reference': s8192['edges'],
        'projects_missing_after_repair': missing,
    }
    results.append(row)

    print(f"  completion_tokens: 4096-run={row['completion_tokens_4096run']}  8192-run={row['completion_tokens_8192run']}")
    print(f"  repair strategy (4096 path): {strategy_4096}")
    print(f"  projects: 4096+repair={s4096['projects']}  8192(no repair)={s8192['projects']}  missing={missing}")
    print(f"  summary chars: 4096+repair={s4096['total_summary_chars']}  8192={s8192['total_summary_chars']}")
    print(f"  graph: 4096+repair nodes={s4096['nodes']}/edges={s4096['edges']}  8192 nodes={s8192['nodes']}/edges={s8192['edges']}")
    print()

out = os.path.join(ROOT, 'experiments', 'results_repair_completeness.json')
with open(out, 'w', encoding='utf-8') as f:
    json.dump(results, f, ensure_ascii=False, indent=2)

n = len(results)
n_project_loss = sum(1 for r in results if r['projects_4096_repaired'] < r['projects_8192_reference'])
n_char_loss = sum(1 for r in results if r['summary_chars_4096_repaired'] < r['summary_chars_8192_reference'])
avg_char_ratio = sum(r['summary_chars_4096_repaired'] / r['summary_chars_8192_reference']
                     for r in results if r['summary_chars_8192_reference']) / n

print(f"{'='*60}\n  SUMMARY ({n} docs)\n{'='*60}")
print(f"  Docs with fewer projects after 4096+repair vs 8192: {n_project_loss}/{n}")
print(f"  Docs with fewer summary chars after 4096+repair vs 8192: {n_char_loss}/{n}")
print(f"  Mean (4096+repair chars / 8192 chars) ratio: {avg_char_ratio:.1%}")
print(f"\n  -> {out}")

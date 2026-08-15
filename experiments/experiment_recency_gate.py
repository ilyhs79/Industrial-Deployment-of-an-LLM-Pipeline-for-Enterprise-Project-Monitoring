"""
Stage-4 recency-gate artifact
=============================
Stage 4 distils "the most recent two weeks" of history into a dashboard.
The evaluation corpus is historical (Jan-May 2026) but is replayed at a much
later wall-clock date. A model that applies the two-week rule against *today*
correctly concludes there is no recent data and emits an empty dashboard,
yielding zero extractable issues -- which the IE-F1 metric scores as total
failure.

This script measures how often each backbone does that, which determines
whether IE-F1 differences across backbones reflect extraction quality or
this evaluation artifact.

Usage:
  python experiments/experiment_recency_gate.py
"""

import sys, os, json, re

if sys.platform == 'win32' and hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')

ROOT    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BACKEND = os.path.join(ROOT, 'backend')
RAW_DIR = os.path.join(BACKEND, 'raw')
EVAL_LIST = os.path.join(ROOT, 'experiments', 'eval_doc_list.txt')
OUT = os.path.join(ROOT, 'experiments', 'results_recency_gate.json')
sys.path.insert(0, BACKEND)

from dotenv import load_dotenv
load_dotenv(os.path.join(BACKEND, '.env'))

from wiki_manager import manage_wiki

MODELS = ['gpt-4o-mini-2024-07-18', 'gpt-4.1-mini', 'gpt-5.2']
PROJECTS = ['[Consumer]', '[Telephony]', '[Enterprise]']
N_DOCS = 5

# Phrases indicating the model declined to report due to recency.
GATE_PATTERNS = [
    r'14일', r'2주.{0,6}(이내|내).{0,10}(없|미제공)', r'최신.{0,8}없',
    r'데이터\s*없음', r'판단\s*근거\s*없',
]


def is_gated(dashboard):
    if not dashboard.strip():
        return False
    return any(re.search(p, dashboard) for p in GATE_PATTERNS)


def main():
    with open(EVAL_LIST, encoding='utf-8') as f:
        names = [l.strip() for l in f if l.strip()]
    step = max(1, len(names) // N_DOCS)
    docs = names[::step][:N_DOCS]

    results = {m: {'gated': 0, 'total': 0, 'empty_dash': 0, 'detail': []}
               for m in MODELS}

    for model in MODELS:
        os.environ['LLM_MODEL_NAME'] = model
        print(f"\n{'='*60}\n  {model}\n{'='*60}")
        for fname in docs:
            path = os.path.join(RAW_DIR, fname)
            if not os.path.exists(path):
                continue
            with open(path, encoding='utf-8') as f:
                text = f.read()
            for proj in PROJECTS:
                try:
                    h = manage_wiki(new_sources=[{'title': fname, 'text': text}],
                                    wiki_state={}, target_project=proj,
                                    generate_history_only=True)
                    hist = json.loads(h).get('files_to_update', [{}])[0].get('content', '')
                    if not hist.strip():
                        continue
                    d = manage_wiki(new_sources=[],
                                    wiki_state={f'wiki/{proj}/{proj}_history.md': hist},
                                    target_project=proj, main_file_only=True)
                    dash = json.loads(d).get('files_to_update', [{}])[0].get('content', '')
                except Exception as e:
                    print(f"    [ERR] {fname[:30]} {proj}: {e}")
                    continue

                g = is_gated(dash)
                results[model]['total'] += 1
                results[model]['gated'] += int(g)
                results[model]['empty_dash'] += int(not dash.strip())
                results[model]['detail'].append(
                    {'doc': fname, 'project': proj, 'gated': g,
                     'dash_len': len(dash), 'dash_head': dash[:160]})
                print(f"    {fname[:34]:<34} {proj:<14} gated={g}")

        r = results[model]
        rate = r['gated'] / r['total'] if r['total'] else 0
        print(f"  -> recency-gated {r['gated']}/{r['total']} = {rate:.1%}")

    with open(OUT, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"\n{'='*60}\n  RECENCY-GATE RATE\n{'='*60}")
    print(f"  {'Backbone':<28}{'gated':>8}{'total':>8}{'rate':>9}")
    print('  ' + '-' * 52)
    for m in MODELS:
        r = results[m]
        rate = r['gated'] / r['total'] if r['total'] else 0
        print(f"  {m:<28}{r['gated']:>8}{r['total']:>8}{rate:>8.1%}")
    print(f"\n  -> {OUT}")


if __name__ == '__main__':
    main()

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

It runs each (doc, project) pair TWICE: once with the real wall-clock date
(replicating the original bug) and once with reference_date pinned to
shortly after the document's own week (the fix in wiki_manager.py). This
turns the diagnosis into a controlled before/after comparison rather than a
one-sided demonstration.

Usage:
  python experiments/experiment_recency_gate.py
"""

import sys, os, json, re
from datetime import datetime, timedelta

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
PROJECTS = ['[Line A]', '[Line B]', '[Line C]']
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


def reference_date_for(fname):
    m = re.search(r'(20\d{6})', fname)
    if not m:
        return None
    d = datetime.strptime(m.group(1), '%Y%m%d')
    return (d + timedelta(days=3)).strftime('%Y-%m-%d')


def main():
    with open(EVAL_LIST, encoding='utf-8') as f:
        names = [l.strip() for l in f if l.strip()]
    step = max(1, len(names) // N_DOCS)
    docs = names[::step][:N_DOCS]

    results = {m: {'unpinned': {'gated': 0, 'total': 0, 'detail': []},
                    'pinned':   {'gated': 0, 'total': 0, 'detail': []}}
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
            refdate = reference_date_for(fname)
            for proj in PROJECTS:
                try:
                    h = manage_wiki(new_sources=[{'title': fname, 'text': text}],
                                    wiki_state={}, target_project=proj,
                                    generate_history_only=True)
                    hist = json.loads(h).get('files_to_update', [{}])[0].get('content', '')
                    if not hist.strip():
                        continue
                    ws = {f'wiki/{proj}/{proj}_history.md': hist}

                    d_un = manage_wiki(new_sources=[], wiki_state=ws,
                                       target_project=proj, main_file_only=True)
                    dash_un = json.loads(d_un).get('files_to_update', [{}])[0].get('content', '')

                    d_pin = manage_wiki(new_sources=[], wiki_state=ws,
                                        target_project=proj, main_file_only=True,
                                        reference_date=refdate)
                    dash_pin = json.loads(d_pin).get('files_to_update', [{}])[0].get('content', '')
                except Exception as e:
                    print(f"    [ERR] {fname[:30]} {proj}: {e}")
                    continue

                for arm, dash in (('unpinned', dash_un), ('pinned', dash_pin)):
                    g = is_gated(dash)
                    results[model][arm]['total'] += 1
                    results[model][arm]['gated'] += int(g)
                    results[model][arm]['detail'].append(
                        {'doc': fname, 'project': proj, 'gated': g,
                         'dash_len': len(dash), 'dash_head': dash[:160]})
                print(f"    {fname[:34]:<34} {proj:<14} "
                      f"unpinned_gated={is_gated(dash_un)}  pinned_gated={is_gated(dash_pin)}")

        for arm in ('unpinned', 'pinned'):
            r = results[model][arm]
            rate = r['gated'] / r['total'] if r['total'] else 0
            print(f"  -> {arm}: recency-gated {r['gated']}/{r['total']} = {rate:.1%}")

    with open(OUT, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"\n{'='*60}\n  RECENCY-GATE RATE: BEFORE (unpinned) vs AFTER (pinned) FIX\n{'='*60}")
    print(f"  {'Backbone':<20}{'unpinned':>12}{'pinned':>12}")
    print('  ' + '-' * 44)
    for m in MODELS:
        ru = results[m]['unpinned']; rp = results[m]['pinned']
        rate_u = ru['gated'] / ru['total'] if ru['total'] else 0
        rate_p = rp['gated'] / rp['total'] if rp['total'] else 0
        print(f"  {m:<20}{rate_u:>11.1%}{rate_p:>12.1%}")
    print(f"\n  -> {OUT}")


if __name__ == '__main__':
    main()

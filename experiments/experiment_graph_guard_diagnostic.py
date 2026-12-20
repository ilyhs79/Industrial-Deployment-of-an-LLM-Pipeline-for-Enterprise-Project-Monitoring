"""
Graph-cleaner diagnostic: report date on/off x guard on/off (paired).
=====================================================================
In August 2026 the unguarded scoping comparison produced sections for 43 of
44 extractions. In December 2026, 101 of 129 extraction responses held graph
nodes that the production cleaner (wiki_manager._clean_graph_projects)
cannot process. The two rounds differ in one input: December passes the
report date (lastModified) as production does, so the extraction prompt
carries a week label. August passed only the file name, and the
production title regex (\\b(20\\d{6})\\b) does not match names such as
"20260106_0105_...", so its prompt had no week label.

Design, deployed backbone (gpt-4o-mini-2024-07-18), 22 evaluation documents:
  factor A  date passed (lastModified) vs file name only      -> separate calls
  factor B  guard on vs off                                    -> same response
For every extraction call the graph is copied before cleaning, then:
  - the unmodified production cleaner is run on one copy (guard off);
    if it raises, production returns {"error"} and writes no section;
  - the guarded cleaner (_graph_guard) is run inside the pipeline (guard on).
Recorded per call: string nodes, whether the production cleaner raises,
the routed projects (sections the history stage would write).

Production code is not modified.
Usage: python experiments/experiment_graph_guard_diagnostic.py [--runs 3]
Output: experiments/results_graph_guard_diagnostic.json (resumable)
"""
import sys, os, json, copy, argparse, time

if sys.platform == 'win32' and hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import experiment_contamination as C          # loads .env, backend path
import wiki_manager as W
from wiki_manager import manage_wiki
from experiment_scoping_controlled import src as src_dated

import _graph_guard as G   # imported by experiment_scoping_controlled too

OUT = os.path.join(HERE, 'results_graph_guard_diagnostic.json')
MODEL = 'gpt-4o-mini-2024-07-18'
# the unmodified production cleaner (the guard module keeps the original)
ORIG = G._orig
assert ORIG.__module__ == 'wiki_manager' and ORIG.__name__ == '_clean_graph_projects'
PROBE = {}


def probe_cleaner(graph, hierarchy_content):
    """Run the production cleaner on a copy (guard off), then the guard."""
    PROBE['seen'] = True
    nodes = graph.get('nodes') if isinstance(graph, dict) else None
    PROBE['graph_is_dict'] = isinstance(graph, dict)
    PROBE['n_nodes'] = len(nodes) if isinstance(nodes, list) else 0
    PROBE['n_string_nodes'] = (sum(1 for x in nodes if not isinstance(x, dict))
                               if isinstance(nodes, list) else 0)
    try:
        ORIG(copy.deepcopy(graph), hierarchy_content)
        PROBE['unguarded_raises'] = False
    except Exception as e:
        PROBE['unguarded_raises'] = True
        PROBE['error'] = f'{type(e).__name__}: {str(e)[:80]}'
    # guard on: drop non-dict nodes, then the production cleaner
    if not isinstance(graph, dict):
        return {}
    if isinstance(nodes, list):
        graph['nodes'] = [x for x in nodes if isinstance(x, dict)]
    return ORIG(graph, hierarchy_content)


W._clean_graph_projects = probe_cleaner


def call(fname, text, dated):
    PROBE.clear()
    sources = src_dated(fname, text) if dated else [{'title': fname, 'text': text}]
    res = manage_wiki(new_sources=sources, wiki_state={}, extract_info_only=True)
    rec = {'doc': fname, 'dated': dated, 'cleaner_called': bool(PROBE.get('seen'))}
    rec.update({k: v for k, v in PROBE.items() if k != 'seen'})
    try:
        out = json.loads(res)
    except Exception:
        out = {'error': 'unparseable'}
    if 'error' in out:
        rec['pipeline_error'] = str(out['error'])[:120]
        rec['projects'] = []
    else:
        ext = out.get('extracted_data', {}) or {}
        rec['projects'] = [p for p, c in ext.items() if p in C.PROJECTS and str(c).strip()]
    # guard off: production writes no section when the cleaner raises
    rec['sections_guard_on'] = len(rec['projects'])
    rec['sections_guard_off'] = 0 if rec.get('unguarded_raises') else len(rec['projects'])
    return rec


def summarise(recs):
    S = {}
    for dated in (True, False):
        R = [r for r in recs if r['dated'] == dated and 'pipeline_error' not in r]
        E = [r for r in recs if r['dated'] == dated and 'pipeline_error' in r]
        n = len(R)
        S['dated' if dated else 'undated'] = {
            'calls': n + len(E),
            'pipeline_errors_other': len(E),
            'calls_with_string_nodes': sum(r.get('n_string_nodes', 0) > 0 for r in R),
            'string_nodes': sum(r.get('n_string_nodes', 0) for r in R),
            'unguarded_cleaner_raises': sum(bool(r.get('unguarded_raises')) for r in R),
            'sections_guard_on': sum(r['sections_guard_on'] for r in R),
            'sections_guard_off': sum(r['sections_guard_off'] for r in R),
            'calls_with_sections_guard_on': sum(r['sections_guard_on'] > 0 for r in R),
            'calls_with_sections_guard_off': sum(r['sections_guard_off'] > 0 for r in R),
        }
    return S


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', type=int, default=3)
    ap.add_argument('--limit', type=int)
    a = ap.parse_args()
    os.environ['LLM_MODEL_NAME'] = MODEL
    names = [l.strip() for l in open(C.EVAL_LIST, encoding='utf-8') if l.strip()]
    if a.limit:
        names = names[:a.limit]
    state = {'meta': {'model': MODEL, 'n_docs': len(names), 'runs': a.runs}, 'calls': []}
    if os.path.exists(OUT) and not a.limit:
        state = json.load(open(OUT, encoding='utf-8'))
    done = {(c['run'], c['doc'], c['dated']) for c in state['calls']}
    t0 = time.time()
    for r in range(a.runs):
        for i, fname in enumerate(names, 1):
            text = open(os.path.join(C.RAW_DIR, fname), encoding='utf-8').read()
            for dated in (True, False):
                if (r, fname, dated) in done:
                    continue
                rec = call(fname, text, dated)
                rec['run'] = r
                state['calls'].append(rec)
                if not a.limit:
                    json.dump(state, open(OUT, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
                print(f"run {r+1} [{i:02d}] dated={dated} str={rec.get('n_string_nodes')} "
                      f"raise={rec.get('unguarded_raises')} secs={rec['sections_guard_on']} "
                      f"({(time.time()-t0)/60:.1f}m)", flush=True)
    state['summary'] = summarise(state['calls'])
    if not a.limit:
        json.dump(state, open(OUT, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print(json.dumps(state['summary'], ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()

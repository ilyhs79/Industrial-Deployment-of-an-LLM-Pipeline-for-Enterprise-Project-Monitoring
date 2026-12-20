"""
Context scoping with shared upstream outputs (controlled comparison).
=====================================================================
experiment_contamination.py ran Stage-2 extraction separately for the
deployed arm and the scoped arm. The two arms therefore routed different
project sets (93 vs 98 sections), and the CCR difference mixed the scoping
effect with extraction variability. A reviewer asked for the comparison to
hold the upstream outputs fixed.

Here each run makes ONE Stage-2 extraction per document. Both arms then
receive the same routed projects, the same E[P_i] and the same (empty)
archive state. The only difference is the text Stage 3 reads:
    deployed : the raw document (production behaviour)
    scoped   : E[P_i] only (scope_to_extracted=True)

Per run we record, for every (document, project) pair:
  - every bullet of both arms, with the blind CCR judge's attribution;
  - which deployed-arm bullets have no equivalent in the scoped arm
    (equivalence judge, ie_judge.py), i.e. what scoping removed;
  - for removed bullets, whether the CCR judge attributed them to another
    project (foreign) or to the section's own project.

The script does not decide whether removed own-project content mattered.
That needs a person (make_scoping_audit_sheet.py builds the sheet).

Usage:
  python experiments/experiment_scoping_controlled.py [--runs 3] [--limit N]
"""
import sys, os, json, time, argparse, statistics

if sys.platform == 'win32' and hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import experiment_contamination as C          # loads .env, backend path
import ie_judge as J
import _graph_guard as G       # see _graph_guard.py (production defect)
from wiki_manager import manage_wiki

OUT_PATH = os.path.join(HERE, 'results_scoping_controlled.json')


def src(fname, text):
    """Source dict with lastModified, as production passes it."""
    import re
    m = re.search(r'(20\d{2})(\d{2})(\d{2})', fname)
    lm = f'{m.group(1)}-{m.group(2)}-{m.group(3)}' if m else None
    return [{'title': fname, 'text': text, 'lastModified': lm}]


def history_call(fname, text, proj, ctx, scoped):
    kw = dict(new_sources=src(fname, text), wiki_state={},
              target_project=proj, generate_history_only=True,
              extracted_context=ctx)
    if scoped:
        kw['scope_to_extracted'] = True
    r = manage_wiki(**kw)
    if isinstance(r, str) and r.lstrip().startswith('Error'):
        raise RuntimeError(f'history call failed ({proj}): {r[:150]}')
    try:
        parsed = json.loads(r)
    except Exception:
        return '', []
    content = parsed.get('files_to_update', [{}])[0].get('content', '')
    return content, parsed.get('_usage', [])


def judged_rows(proj, md):
    bl = C.extract_bullets(md)
    if not bl:
        return []
    att = C.judge_bullets(bl)
    if len(att) != len(bl):
        raise RuntimeError('CCR judge returned no attributions')
    out = []
    for b, a in zip(bl, att):
        unclear = C.norm(a) == C.norm('UNCLEAR')
        out.append({'bullet': b, 'judge_project': a, 'is_unclear': unclear,
                    'is_foreign': (not unclear) and C.norm(a) != C.norm(proj)})
    return out


def run_doc(fname, text, cache):
    res = manage_wiki(new_sources=src(fname, text),
                      wiki_state={}, extract_info_only=True)
    if isinstance(res, str) and res.lstrip().startswith('Error'):
        raise RuntimeError(f'extraction failed: {res[:150]}')
    try:
        extracted = json.loads(res).get('extracted_data', {})
    except Exception:
        return {'doc': fname, 'extraction_parsed': False, 'pairs': []}

    pairs = []
    for proj, ctx in extracted.items():
        if proj not in C.PROJECTS or not str(ctx).strip():
            continue
        dep_md, dep_u = history_call(fname, text, proj, ctx, scoped=False)
        sc_md, sc_u = history_call(fname, text, proj, ctx, scoped=True)
        dep = judged_rows(proj, dep_md)
        sc = judged_rows(proj, sc_md)

        # which deployed bullets have no equivalent in the scoped section
        removed = []
        sc_b = [r['bullet'] for r in sc]
        sc_set = set(sc_b)
        cand = [r for r in dep if r['bullet'] not in sc_set]
        if cand and sc_b:
            prs = [(r['bullet'], s) for r in cand for s in sc_b]
            v = J.judge_pairs(prs, cache=cache, verbose=False)
            k = 0
            for r in cand:
                hit = any(v[k + j] for j in range(len(sc_b)))
                k += len(sc_b)
                if not hit:
                    removed.append(r)
        else:
            removed = cand

        pairs.append({'project': proj,
                      'deployed': dep, 'scoped': sc,
                      'removed': removed,
                      'usage': {'deployed': dep_u, 'scoped': sc_u}})
    return {'doc': fname, 'extraction_parsed': True, 'pairs': pairs}


def summarise(run):
    s = {}
    for arm in ('deployed', 'scoped'):
        secs = [p for d in run for p in d['pairs'] if p[arm]]
        bl = [r for p in secs for r in p[arm]]
        judged = [r for r in bl if not r['is_unclear']]
        foreign = [r for r in judged if r['is_foreign']]
        s[arm] = {'sections': len(secs), 'bullets': len(bl),
                  'judged': len(judged), 'foreign': len(foreign),
                  'ccr': round(len(foreign) / len(judged), 4) if judged else None,
                  'bullets_per_section': round(len(bl) / len(secs), 2) if secs else None}
    rem = [r for d in run for p in d['pairs'] for r in p['removed']]
    s['routed_pairs'] = sum(len(d['pairs']) for d in run)
    s['removed'] = {'total': len(rem),
                    'foreign': sum(r['is_foreign'] for r in rem),
                    'own_project': sum((not r['is_foreign']) and (not r['is_unclear']) for r in rem),
                    'unclear': sum(r['is_unclear'] for r in rem)}
    s['deployed_bullets'] = s['deployed']['bullets']
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', type=int, default=3)
    ap.add_argument('--limit', type=int, default=None)
    ap.add_argument('--out', default=OUT_PATH)
    a = ap.parse_args()
    os.environ['LLM_MODEL_NAME'] = C.GEN_MODEL

    with open(C.EVAL_LIST, encoding='utf-8') as f:
        names = [l.strip() for l in f if l.strip()]
    if a.limit:
        names = names[:a.limit]

    state = {'meta': {'gen_model': C.GEN_MODEL, 'judge_model': C.JUDGE_MODEL,
                      'n_docs': len(names), 'runs': a.runs}, 'runs': []}
    if os.path.exists(a.out):
        with open(a.out, encoding='utf-8') as f:
            state = json.load(f)
        print(f'[RESUME] {len(state["runs"])} run(s) on disk')

    cache = J.load_cache()
    t0 = time.time()
    for r in range(a.runs):
        if r < len(state['runs']) and state['runs'][r].get('complete'):
            continue
        if r >= len(state['runs']):
            state['runs'].append({'docs': [], 'complete': False})
        run = state['runs'][r]
        done = {d['doc'] for d in run['docs']}
        for i, fname in enumerate(names, 1):
            if fname in done:
                continue
            path = os.path.join(C.RAW_DIR, fname)
            if not os.path.exists(path):
                continue
            with open(path, encoding='utf-8') as f:
                text = f.read()
            d = run_doc(fname, text, cache)
            run['docs'].append(d)
            J.save_cache(cache)
            with open(a.out, 'w', encoding='utf-8') as f:
                json.dump(state, f, ensure_ascii=False, indent=1)
            print(f'  run {r+1} [{i:02d}/{len(names)}] {len(d["pairs"])} pairs '
                  f'({(time.time()-t0)/60:.1f}m)', flush=True)
        run['complete'] = True
        run['summary'] = summarise(run['docs'])
        with open(a.out, 'w', encoding='utf-8') as f:
            json.dump(state, f, ensure_ascii=False, indent=1)
        print(json.dumps(run['summary'], ensure_ascii=False), flush=True)

    sums = [r['summary'] for r in state['runs'] if r.get('complete')]
    def agg(get):
        v = [x for x in (get(s) for s in sums) if x is not None]
        if not v:
            return None
        return {'mean': round(statistics.mean(v), 4),
                'sd': round(statistics.stdev(v), 4) if len(v) > 1 else 0.0,
                'per_run': v}
    state['graph_guard'] = dict(G.STATS)
    state['aggregate'] = {
        'ccr_deployed': agg(lambda s: s['deployed']['ccr']),
        'ccr_scoped': agg(lambda s: s['scoped']['ccr']),
        'bps_deployed': agg(lambda s: s['deployed']['bullets_per_section']),
        'bps_scoped': agg(lambda s: s['scoped']['bullets_per_section']),
        'sections_deployed': agg(lambda s: s['deployed']['sections']),
        'sections_scoped': agg(lambda s: s['scoped']['sections']),
        'removed_share_foreign': agg(lambda s: s['removed']['foreign'] / s['removed']['total'] if s['removed']['total'] else 0),
        'removed_share_own': agg(lambda s: s['removed']['own_project'] / s['removed']['total'] if s['removed']['total'] else 0),
        'removed_of_deployed': agg(lambda s: s['removed']['total'] / s['deployed_bullets'] if s['deployed_bullets'] else 0),
    }
    with open(a.out, 'w', encoding='utf-8') as f:
        json.dump(state, f, ensure_ascii=False, indent=1)
    print(json.dumps(state['aggregate'], ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()

"""
Scoping and issue loss under a shared extraction.
=================================================
The human-reference rescoring found that the scoped arm loses issues
(issue F1 -0.129), but those stored outputs came from a run in which each
arm made its own Stage-2 extraction. Here both arms share ONE extraction
per document and run, and differ only in scope_to_extracted on the
Stage-3 history call. Stage 4 (dashboard) and issue extraction follow
experiment_pma_f1.run_full_dashboard exactly.

Documents: the six documents of the adjudicated human reference.
Scoring: issue F1 by the equivalence judge (ie_judge.score_judged),
against the human reference and against the gpt-5.2 reference, with and
without severity. Paired document bootstrap on the per-document mean over
runs. The graph guard (_graph_guard) is active, as in the other
December 2026 experiments, and sources carry lastModified as production
passes it.

Usage:
  python experiments/experiment_scoping_issues_controlled.py [--runs 5]
Output: experiments/results_scoping_issues_controlled.json (resumable)
"""
import sys, os, json, argparse, random, statistics as st, time

if sys.platform == 'win32' and hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import experiment_contamination as C          # loads .env, backend path
import experiment_pma_f1 as P
import ie_judge as J
import _graph_guard as G
from wiki_manager import manage_wiki
from experiment_scoping_controlled import src

OUT = os.path.join(HERE, 'results_scoping_issues_controlled.json')
REF = os.path.join(HERE, 'human_reference', 'human_reference_final.json')
ANN = os.path.join(HERE, 'annotation_results.json')


def history(fname, text, proj, ctx, scoped):
    kw = dict(new_sources=src(fname, text), wiki_state={}, target_project=proj,
              generate_history_only=True, extracted_context=ctx)
    if scoped:
        kw['scope_to_extracted'] = True
    r = manage_wiki(**kw)
    if isinstance(r, str) and r.lstrip().startswith('Error'):
        raise RuntimeError(f'history call failed ({proj}): {r[:150]}')
    try:
        return json.loads(r).get('files_to_update', [{}])[0].get('content', '')
    except Exception:
        return ''


def dashboard_issues(fname, proj, hist):
    r = manage_wiki(new_sources=[], wiki_state={f"wiki/{proj}/{proj}_history.md": hist},
                    target_project=proj, main_file_only=True,
                    reference_date=P.reference_date_for(fname))
    try:
        dash = json.loads(r).get('files_to_update', [{}])[0].get('content', '')
    except Exception:
        dash = hist
    return P.extract_issues_from_dashboard(dash, proj)


def run_doc(fname, text):
    res = manage_wiki(new_sources=src(fname, text), wiki_state={}, extract_info_only=True)
    if isinstance(res, str) and res.lstrip().startswith('Error'):
        raise RuntimeError(f'extraction failed: {res[:150]}')
    try:
        extracted = json.loads(res).get('extracted_data', {})
    except Exception:
        return None
    out = {'deployed': [], 'scoped': [], 'sections': {'deployed': 0, 'scoped': 0},
           'projects': []}
    for proj, ctx in extracted.items():
        if proj not in P.PROJECTS or not str(ctx).strip():
            continue
        out['projects'].append(proj)
        for arm, scoped in (('deployed', False), ('scoped', True)):
            h = history(fname, text, proj, ctx, scoped)
            if not h.strip():
                continue
            out['sections'][arm] += 1
            out[arm].extend(dashboard_issues(fname, proj, h))
    return out


def score(state):
    ref = json.load(open(REF, encoding='utf8'))
    hum = {v['file']: v['issues'] for v in ref.values()}
    gold = {d['doc']: d.get('task2', []) for d in json.load(open(ANN, encoding='utf8'))['documents']}
    cache = J.load_cache()
    per = {}
    for run in state['runs']:
        for fname, rec in run.items():
            if rec is None:
                continue
            for refname, R in (('human', hum[fname]), ('gpt52', gold[fname])):
                for sev in (False, True):
                    k = f"{refname}_{'sev' if sev else 'nosev'}"
                    for arm in ('deployed', 'scoped'):
                        f1 = J.score_judged(R, rec[arm], cache=cache, require_severity=sev)[2]
                        per.setdefault(k, {}).setdefault(arm, {}).setdefault(fname, []).append(f1)
        J.save_cache(cache)
    agg = {}
    rng = random.Random(0)
    for k, arms in per.items():
        docs = sorted(arms['deployed'])
        dep = {d: st.mean(arms['deployed'][d]) for d in docs}
        sc = {d: st.mean(arms['scoped'][d]) for d in docs}
        diff = [dep[d] - sc[d] for d in docs]
        bs = sorted(st.mean(rng.choice(diff) for _ in docs) for _ in range(10000))
        agg[k] = {'deployed_F1': round(st.mean(dep.values()), 3),
                  'scoped_F1': round(st.mean(sc.values()), 3),
                  'diff_deployed_minus_scoped': round(st.mean(diff), 3),
                  'ci95': [round(bs[249], 3), round(bs[9749], 3)],
                  'docs': len(docs),
                  'runs_per_doc': min(len(v) for v in arms['deployed'].values())}
    n = {arm: st.mean(sum(len(r[f][arm]) for f in r if r[f]) for r in state['runs'])
         for arm in ('deployed', 'scoped')}
    s = {arm: st.mean(sum(r[f]['sections'][arm] for f in r if r[f]) for r in state['runs'])
         for arm in ('deployed', 'scoped')}
    return {'scores': agg, 'issues_per_run': n, 'sections_per_run': s}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', type=int, default=5)
    ap.add_argument('--limit', type=int, default=None)
    a = ap.parse_args()
    os.environ['LLM_MODEL_NAME'] = C.GEN_MODEL
    ref = json.load(open(REF, encoding='utf8'))
    files = [v['file'] for v in ref.values()][:a.limit]
    state = json.load(open(OUT, encoding='utf8')) if os.path.exists(OUT) else {'runs': []}
    t0 = time.time()
    for ri in range(a.runs):
        if ri >= len(state['runs']):
            state['runs'].append({})
        run = state['runs'][ri]
        for fname in files:
            if fname in run:
                continue
            with open(os.path.join(P.RAW_DIR, fname), encoding='utf-8') as f:
                text = f.read()
            run[fname] = run_doc(fname, text)
            r = run[fname]
            print(f"run {ri+1} {fname[:30]} sections={r and r['sections']} "
                  f"issues={r and (len(r['deployed']), len(r['scoped']))} "
                  f"{(time.time()-t0)/60:.1f}min", flush=True)
            state['graph_guard'] = dict(G.STATS)
            json.dump(state, open(OUT, 'w', encoding='utf8'), ensure_ascii=False, indent=1)
    state['meta'] = {'model': C.GEN_MODEL, 'judge': J.JUDGE_MODEL,
                     'docs': len(files), 'runs': a.runs}
    state['aggregate'] = score(state)
    json.dump(state, open(OUT, 'w', encoding='utf8'), ensure_ascii=False, indent=1)
    print(json.dumps(state['aggregate'], ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()

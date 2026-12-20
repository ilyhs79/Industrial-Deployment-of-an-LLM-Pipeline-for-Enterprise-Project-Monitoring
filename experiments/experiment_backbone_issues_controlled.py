"""
Backbone comparison with production-equivalent inputs.
======================================================
The stored IE-F1 predictions (September 2026) passed only the file name to
the pipeline, so the history stage ran in append mode, and they ran
without the graph guard. Here the deployed backbone and gpt-4.1-mini run
the full pipeline (Stage 2 -> Stage 3 -> Stage 4) on the six documents of
the human reference, with the report date passed as production passes it
(lastModified) and the graph guard active, as in the other December 2026
experiments. Everything else follows experiment_pma_f1.run_full_dashboard.

Scoring: issue F1 by the equivalence judge (ie_judge.score_judged), against
the human reference and the gpt-5.2 reference, without and with severity.
Paired differences and the reference effect (difference in differences)
with a document bootstrap and a document-plus-run bootstrap.

Usage:
  python experiments/experiment_backbone_issues_controlled.py [--runs 5]
Output: experiments/results_backbone_issues_controlled.json (resumable)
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
from experiment_scoping_issues_controlled import history, dashboard_issues

OUT = os.path.join(HERE, 'results_backbone_issues_controlled.json')
REF = os.path.join(HERE, 'human_reference', 'human_reference_final.json')
ANN = os.path.join(HERE, 'annotation_results.json')
MODELS = ['gpt-4o-mini-2024-07-18', 'gpt-4.1-mini']


def run_doc(fname, text):
    res = manage_wiki(new_sources=src(fname, text), wiki_state={}, extract_info_only=True)
    if isinstance(res, str) and res.lstrip().startswith('Error'):
        raise RuntimeError(f'extraction failed: {res[:150]}')
    try:
        extracted = json.loads(res).get('extracted_data', {})
    except Exception:
        return {'issues': [], 'sections': 0, 'extraction_parsed': False}
    issues, n = [], 0
    for proj, ctx in extracted.items():
        if proj not in P.PROJECTS or not str(ctx).strip():
            continue
        h = history(fname, text, proj, ctx, scoped=False)
        if not h.strip():
            continue
        n += 1
        issues.extend(dashboard_issues(fname, proj, h))
    return {'issues': issues, 'sections': n, 'extraction_parsed': True}


def boot(stat, docs, rng, n=10000):
    return sorted(stat([rng.choice(docs) for _ in docs]) for _ in range(n))


def score(state):
    ref = json.load(open(REF, encoding='utf8'))
    hum = {v['file']: v['issues'] for v in ref.values()}
    gold = {d['doc']: d.get('task2', []) for d in json.load(open(ANN, encoding='utf8'))['documents']}
    cache = J.load_cache()
    F = {}   # F[sev][model][ref][doc] = [f1 per run]
    for sev in (False, True):
        sk = 'sev' if sev else 'nosev'
        for m in MODELS:
            for run in state['runs'][m]:
                for d, rec in run.items():
                    for rn, R in (('human', hum[d]), ('gpt52', gold[d])):
                        f = J.score_judged(R, rec['issues'], cache=cache, require_severity=sev)[2]
                        F.setdefault(sk, {}).setdefault(m, {}).setdefault(rn, {}).setdefault(d, []).append(f)
        J.save_cache(cache)
    rng = random.Random(0)
    out = {}
    a, b = MODELS[1], MODELS[0]
    for sk, M in F.items():
        docs = sorted(M[a]['human'])
        mean = lambda m, r, d: st.mean(M[m][r][d])
        res = {'means': {m: {r: round(st.mean(mean(m, r, d) for d in docs), 3)
                             for r in ('human', 'gpt52')} for m in MODELS}}
        for r in ('human', 'gpt52'):
            diff = lambda ds, r=r: st.mean(mean(a, r, d) - mean(b, r, d) for d in ds)
            bs = boot(diff, docs, rng)
            res[f'diff_{r}'] = {'point': round(diff(docs), 3), 'ci95_doc': [round(bs[249], 3), round(bs[9749], 3)]}
        did = lambda ds: st.mean((mean(a, 'human', d) - mean(b, 'human', d))
                                 - (mean(a, 'gpt52', d) - mean(b, 'gpt52', d)) for d in ds)
        bs = boot(did, docs, rng)
        b2 = []
        for _ in range(10000):
            vals = []
            for d in [rng.choice(docs) for _ in docs]:
                ia = [rng.randrange(len(M[a]['human'][d])) for _ in M[a]['human'][d]]
                ib = [rng.randrange(len(M[b]['human'][d])) for _ in M[b]['human'][d]]
                g = lambda m, r, idx: st.mean(M[m][r][d][i] for i in idx)
                vals.append((g(a, 'human', ia) - g(b, 'human', ib)) - (g(a, 'gpt52', ia) - g(b, 'gpt52', ib)))
            b2.append(st.mean(vals))
        b2.sort()
        res['reference_effect'] = {'point': round(did(docs), 3),
                                   'ci95_doc': [round(bs[249], 3), round(bs[9749], 3)],
                                   'ci95_doc_and_runs': [round(b2[249], 3), round(b2[9749], 3)]}
        out[sk] = res
    for m in MODELS:
        out.setdefault('volume', {})[m] = {
            'issues_per_run': st.mean(sum(len(r[d]['issues']) for d in r) for r in state['runs'][m]),
            'sections_per_run': st.mean(sum(r[d]['sections'] for d in r) for r in state['runs'][m])}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', type=int, default=5)
    ap.add_argument('--limit', type=int, default=None)
    a = ap.parse_args()
    ref = json.load(open(REF, encoding='utf8'))
    files = [v['file'] for v in ref.values()][:a.limit]
    state = json.load(open(OUT, encoding='utf8')) if os.path.exists(OUT) else {'runs': {}}
    t0 = time.time()
    for m in MODELS:
        os.environ['LLM_MODEL_NAME'] = m
        runs = state['runs'].setdefault(m, [])
        for ri in range(a.runs):
            if ri >= len(runs):
                runs.append({})
            for fname in files:
                if fname in runs[ri]:
                    continue
                with open(os.path.join(P.RAW_DIR, fname), encoding='utf-8') as f:
                    text = f.read()
                runs[ri][fname] = run_doc(fname, text)
                r = runs[ri][fname]
                print(f"{m} run {ri+1} {fname[:28]} sections={r['sections']} "
                      f"issues={len(r['issues'])} {(time.time()-t0)/60:.1f}min", flush=True)
                state['graph_guard'] = dict(G.STATS)
                json.dump(state, open(OUT, 'w', encoding='utf8'), ensure_ascii=False, indent=1)
    state['meta'] = {'models': MODELS, 'judge': J.JUDGE_MODEL, 'docs': len(files), 'runs': a.runs,
                     'date_passed': True, 'graph_guard': True}
    state['aggregate'] = score(state)
    json.dump(state, open(OUT, 'w', encoding='utf8'), ensure_ascii=False, indent=1)
    print(json.dumps(state['aggregate'], ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()

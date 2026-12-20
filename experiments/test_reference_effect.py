"""
Direct test of the reference effect (difference in differences).
=================================================================
For a system pair (X, Y) and the two references (human, gpt-5.2), the
per-document statistic is
    DiD(d) = [F1_X,human(d) - F1_Y,human(d)] - [F1_X,gpt52(d) - F1_Y,gpt52(d)]
where each F1 is the mean over runs. The test asks whether the X-Y
difference changes with the reference.

Two intervals are reported:
  doc     resample documents only (run means fixed): document-sampling
          uncertainty.
  two-lvl resample documents, then runs within each document and system:
          document plus generation uncertainty.
Judge verdicts come from the cache, so judge variability is not included.

Comparisons:
  4.1-mini full vs 4o-mini full   (stored predictions, 3 runs)
  4o-mini full vs 4o-mini scoped  (shared-extraction runs, 5 runs)
Issue F1 without severity (ie_judge.score_judged).
Output: human_reference/results_reference_effect.json
"""
import sys, os, json, random, statistics as st
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
if sys.platform == 'win32': sys.stdout.reconfigure(encoding='utf-8')
import ie_judge as J

ref = json.load(open(os.path.join(HERE, 'human_reference', 'human_reference_final.json'), encoding='utf8'))
HUM = {v['file']: v['issues'] for v in ref.values()}
GOLD = {d['doc']: d.get('task2', []) for d in
        json.load(open(os.path.join(HERE, 'annotation_results.json'), encoding='utf8'))['documents']}
DOCS = sorted(HUM)
cache = J.load_cache()


def f1(R, pred):
    return J.score_judged(R, pred or [], cache=cache, require_severity=False)[2]


def from_stored(model, arm):
    """{doc: {'human': [f1 per run], 'gpt52': [...]}}"""
    out = {}
    for run in (1, 2, 3):
        p = json.load(open(os.path.join(HERE, 'preds', f'{model}__{arm}__run{run}.json'), encoding='utf8'))
        for r in p['records']:
            if r['doc'] in HUM:
                o = out.setdefault(r['doc'], {'human': [], 'gpt52': []})
                o['human'].append(f1(HUM[r['doc']], r.get('pred')))
                o['gpt52'].append(f1(r['gold'], r.get('pred')))
    return out


def from_controlled(arm):
    s = json.load(open(os.path.join(HERE, 'results_scoping_issues_controlled.json'), encoding='utf8'))
    out = {}
    for run in s['runs']:
        for d, rec in run.items():
            o = out.setdefault(d, {'human': [], 'gpt52': []})
            o['human'].append(f1(HUM[d], rec[arm]))
            o['gpt52'].append(f1(GOLD[d], rec[arm]))
    return out


def did(X, Y, docs, pick):
    vals = []
    for d in docs:
        m = {k: st.mean(pick(X[d][k])) for k in ('human', 'gpt52')}
        n = {k: st.mean(pick(Y[d][k])) for k in ('human', 'gpt52')}
        vals.append((m['human'] - n['human']) - (m['gpt52'] - n['gpt52']))
    return st.mean(vals)


def test(name, X, Y, paired_runs):
    rng = random.Random(0)
    point = did(X, Y, DOCS, lambda v: v)
    b1 = sorted(did(X, Y, [rng.choice(DOCS) for _ in DOCS], lambda v: v) for _ in range(10000))
    b2 = []
    for _ in range(10000):
        ds = [rng.choice(DOCS) for _ in DOCS]
        vals = []
        for d in ds:
            k = len(X[d]['human'])
            idx = [rng.randrange(k) for _ in range(k)]
            # the same run index serves both references (same outputs);
            # for paired arms (shared extraction) it also serves both systems
            idy = idx if paired_runs else [rng.randrange(len(Y[d]['human'])) for _ in range(len(Y[d]['human']))]
            mx = {r: st.mean(X[d][r][i] for i in idx) for r in ('human', 'gpt52')}
            my = {r: st.mean(Y[d][r][i] for i in idy) for r in ('human', 'gpt52')}
            vals.append((mx['human'] - my['human']) - (mx['gpt52'] - my['gpt52']))
        b2.append(st.mean(vals))
    b2.sort()
    p_two = 2 * min(sum(v <= 0 for v in b1), sum(v >= 0 for v in b1)) / len(b1)
    res = {'did': round(point, 3),
           'ci95_doc': [round(b1[249], 3), round(b1[9749], 3)],
           'ci95_doc_and_runs': [round(b2[249], 3), round(b2[9749], 3)],
           'bootstrap_p_two_sided_doc': round(p_two, 4)}
    print(name, res)
    return res


out = {
 '4.1-mini minus 4o-mini (full), human minus gpt52':
     test('backbone', from_stored('gpt_41_mini', 'full'),
          from_stored('gpt_4o_mini_2024_07_18', 'full'), paired_runs=False),
 'full minus scoped (shared extraction), human minus gpt52':
     test('scoping', from_controlled('deployed'), from_controlled('scoped'), paired_runs=True),
}
J.save_cache(cache)
json.dump(out, open(os.path.join(HERE, 'human_reference', 'results_reference_effect.json'), 'w',
                    encoding='utf8'), ensure_ascii=False, indent=1)

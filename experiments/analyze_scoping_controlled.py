"""Summarise results_scoping_controlled.json: means over runs and a
95% document-level cluster bootstrap for the CCR difference."""
import json, random, statistics as st
s = json.load(open('results_scoping_controlled.json', encoding='utf8'))
runs = s['runs']
def cnt(bl):
    j = [b for b in bl if not b['is_unclear']]
    return len(bl), len(j), sum(b['is_foreign'] for b in j)
docs = {}
tok = {'deployed': 0, 'scoped': 0}
for r in runs:
    for d in r['docs']:
        acc = docs.setdefault(d['doc'], [0]*6)
        for p in d['pairs']:
            for i, arm in enumerate(('deployed', 'scoped')):
                n, j, f = cnt(p[arm])
                acc[3*i+1] += j; acc[3*i+2] += f; acc[3*i] += n
                tok[arm] += sum(u['total_tokens'] for u in p['usage'][arm])
names = sorted(docs)
def diff(sample):
    dj = sum(docs[k][1] for k in sample); df = sum(docs[k][2] for k in sample)
    sj = sum(docs[k][4] for k in sample); sf = sum(docs[k][5] for k in sample)
    return 100*(df/dj - sf/sj)
point = diff(names)
rng = random.Random(0)
bs = sorted(diff([rng.choice(names) for _ in names]) for _ in range(10000))
print('docs', len(names), 'point diff', round(point, 1),
      'CI', round(bs[249], 1), round(bs[9749], 1))
print('generation tokens per run', {k: round(v/len(runs)) for k, v in tok.items()})
rem = [r['summary']['removed'] for r in runs]
dep = [r['summary']['deployed'] for r in runs]
own_dep = [d['judged'] - d['foreign'] for d in dep]
print('own-project deployed bullets per run', own_dep)
print('share of own-project bullets removed',
      round(st.mean(x['own_project']/o for x, o in zip(rem, own_dep)), 3))
print('share of foreign bullets removed',
      round(st.mean(x['foreign']/d['foreign'] for x, d in zip(rem, dep)), 3))
for k in ('total', 'foreign', 'own_project', 'unclear'):
    print(k, round(st.mean(x[k] for x in rem), 1))

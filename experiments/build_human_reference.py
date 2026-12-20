"""Build the adjudicated human reference from human_reference/returned/
adjudication_done.xlsx (rows with final inclusion Y, final severity) and
compare the gpt-5.2 reference against it.
Output: human_reference/human_reference_final.json and
human_reference/results_gold_vs_human.json"""
import sys, os, json, random
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
if sys.platform == 'win32': sys.stdout.reconfigure(encoding='utf-8')
import openpyxl, ie_judge as J, score_human_reference as H
HR = os.path.join(HERE, 'human_reference')
wb = openpyxl.load_workbook(os.path.join(HR, 'returned', 'adjudication_done.xlsx'), data_only=True)
ref = {}
for d in H.DOCS:
    items = []
    for r in wb[d].iter_rows(min_row=2, values_only=True):
        if r[0] is None or str(r[9]).strip().upper() != 'Y':
            continue
        a, b = (r[1], r[2], r[3]), (r[5], r[6], r[7])
        src = a if a[1] else b
        sev = (r[10] or src[2] or '').strip().upper()
        assert sev in ('BLOCKED', 'WARNING'), (d, r)
        items.append({'project': src[0], 'summary': src[1], 'severity': sev,
                      'origin': r[0], 'summary_other': b[1] if a[1] else None})
    ref[d] = {'file': H.key[d]['file'], 'issues': items}
json.dump(ref, open(os.path.join(HR, 'human_reference_final.json'), 'w', encoding='utf8'),
          ensure_ascii=False, indent=1)
cache = J.load_cache()
per = {}
sev = []
for d in H.DOCS:
    hum = ref[d]['issues']; gold = H.sets_for(d)['gold']
    m = H.match(hum, gold, cache)
    per[d] = {'human': len(hum), 'gold': len(gold), 'matched': len(m),
              'blocked_human': sum(i['severity'] == 'BLOCKED' for i in hum)}
    sev += [(hum[i]['severity'], gold[j]['severity']) for i, j in m]
J.save_cache(cache)
def agg(ds):
    m = sum(per[d]['matched'] for d in ds); h = sum(per[d]['human'] for d in ds)
    g = sum(per[d]['gold'] for d in ds)
    return m, h, g
m, h, g = agg(H.DOCS)
rng = random.Random(0)
def rec(ds):
    m, h, g = agg(ds); return m / h
bs = sorted(rec([rng.choice(H.DOCS) for _ in H.DOCS]) for _ in range(10000))
res = {'per_document': per, 'human_issues': h, 'gold_issues': g, 'matched': m,
       'gold_recall_vs_human': round(m / h, 3),
       'gold_recall_ci95_doc_bootstrap': [round(bs[249], 3), round(bs[9749], 3)],
       'gold_precision_vs_human': round(m / g, 3),
       'severity_agree': round(sum(a == b for a, b in sev) / len(sev), 3),
       'severity_kappa': H.kappa(sev),
       'origin_counts': {k: sum(i['origin'] == k for d in H.DOCS for i in ref[d]['issues'])
                         for k in ('일치', 'A만', 'B만')}}
json.dump(res, open(os.path.join(HR, 'results_gold_vs_human.json'), 'w', encoding='utf8'),
          ensure_ascii=False, indent=1)
print(json.dumps(res, ensure_ascii=False, indent=1))

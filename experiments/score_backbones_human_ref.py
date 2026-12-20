"""Score stored predictions (preds/*.json) against the adjudicated human
reference on its six documents, and, for comparison, against the gpt-5.2
reference on the same documents. Judged one-to-one matching (ie_judge).
Reports issue F1 without severity (found the issue) and with severity
(IE-F1 as in the paper). Output: human_reference/results_backbones_human_ref.json"""
import sys, os, json, glob, statistics as st
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
if sys.platform == 'win32': sys.stdout.reconfigure(encoding='utf-8')
import ie_judge as J
ref = json.load(open(os.path.join(HERE, 'human_reference', 'human_reference_final.json'), encoding='utf8'))
byfile = {v['file']: v['issues'] for v in ref.values()}
cache = J.load_cache()
out = {}
for f in sorted(glob.glob(os.path.join(HERE, 'preds', '*.json'))):
    p = json.load(open(f, encoding='utf8'))
    arm = f"{p['model']}|{p['arm']}"
    row = {}
    for refname in ('human', 'gpt52'):
        for sevreq in (False, True):
            prs, rcs, f1s = [], [], []
            for r in p['records']:
                if r['doc'] not in byfile:
                    continue
                gold = byfile[r['doc']] if refname == 'human' else r['gold']
                pred = r.get('pred') or []
                pr, rc, f1, _ = J.score_judged(gold, pred, cache=cache, require_severity=sevreq)
                prs.append(pr); rcs.append(rc); f1s.append(f1)
            if f1s:
                k = f"{refname}_{'sev' if sevreq else 'nosev'}"
                row[k] = {'P': st.mean(prs), 'R': st.mean(rcs), 'F1': st.mean(f1s), 'docs': len(f1s)}
    J.save_cache(cache)
    out.setdefault(arm, []).append(row)
    print(os.path.basename(f), {k: round(v['F1'], 3) for k, v in row.items()}, flush=True)
agg = {}
for arm, rows in out.items():
    agg[arm] = {}
    for k in rows[0]:
        vals = [r[k]['F1'] for r in rows]
        agg[arm][k] = {'F1_mean': round(st.mean(vals), 3),
                       'F1_sd': round(st.stdev(vals), 3) if len(vals) > 1 else 0.0,
                       'P_mean': round(st.mean(r[k]['P'] for r in rows), 3),
                       'R_mean': round(st.mean(r[k]['R'] for r in rows), 3),
                       'runs': len(vals), 'docs': rows[0][k]['docs']}
json.dump({'per_run': out, 'aggregate': agg},
          open(os.path.join(HERE, 'human_reference', 'results_backbones_human_ref.json'), 'w', encoding='utf8'),
          ensure_ascii=False, indent=1)
print(json.dumps(agg, ensure_ascii=False, indent=1))

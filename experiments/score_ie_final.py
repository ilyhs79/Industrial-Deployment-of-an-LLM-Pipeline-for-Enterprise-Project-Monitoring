"""
Final IE scoring over every saved prediction unit.
===================================================
Reads preds/*.json and scores each document four ways without regenerating
anything:

  legacy        the original formula (duplicates score repeatedly; recall
                can exceed 1)
  pairset       one-to-one on (project, severity), issue text ignored
  judged        one-to-one over pairs the validated judge calls the same
                issue -- issue recovery
  judged_nosev  same, severity ignored

The judge agrees with a blind human at 96.2% (75/78, kappa = 0.923,
Wilson [89.3%, 98.7%]), with 2 false SAME against 1 false DIFFERENT, so
its residual bias is small and roughly balanced.

Every verdict is cached, so a rerun after adding units only judges what is
new, and the scoped/full comparison reuses the pairs the other arms
already paid for.

Produces the three things the paper needs:
  - Table 1 column: deployed backbone, all arms
  - Table 3 column: full system and B5 per backbone
  - scoped vs full: paired per-document delta with a bootstrap CI over
    documents, which is the form the scoping claim is stated in

Usage:
  python experiments/score_ie_final.py
"""

import sys, os, json, glob, random, statistics, collections

if sys.platform == 'win32' and hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
PRED_DIR = os.path.join(ROOT, 'experiments', 'preds')
OUT = os.path.join(ROOT, 'experiments', 'results_ie_final.json')

import ie_metrics as M
import ie_judge as J

VARIANTS = ['legacy', 'pairset', 'judged', 'judged_nosev']
N_BOOT, SEED = 10000, 20260910


def score_doc(gold, pred, cache):
    lp, lr, lf = M.score_legacy(gold, pred)
    sp, sr, sf, _ = M.score_matched(gold, pred, use_severity=True, tau=None)
    jp, jr, jf, _ = J.score_judged(gold, pred, cache=cache, require_severity=True)
    np_, nr, nf, _ = J.score_judged(gold, pred, cache=cache, require_severity=False)
    return {'legacy': (lp, lr, lf), 'pairset': (sp, sr, sf),
            'judged': (jp, jr, jf), 'judged_nosev': (np_, nr, nf)}


def boot_ci(vals, n_boot=N_BOOT, seed=SEED):
    if not vals:
        return (0.0, 0.0)
    rng = random.Random(seed)
    n = len(vals)
    means = sorted(sum(vals[rng.randrange(n)] for _ in range(n)) / n
                   for _ in range(n_boot))
    return (round(means[int(0.025 * n_boot)], 4),
            round(means[int(0.975 * n_boot)], 4))


def main():
    units = sorted(glob.glob(os.path.join(PRED_DIR, '*.json')))
    print(f"[INFO] {len(units)} prediction units\n")
    cache = J.load_cache()

    # per (model, arm) -> variant -> list of run means; plus per-doc for pairing
    runs = collections.defaultdict(lambda: collections.defaultdict(list))
    perdoc = collections.defaultdict(dict)   # (model,arm,run) -> {doc: judged f1}

    for n, fp in enumerate(units, 1):
        u = json.load(open(fp, encoding='utf-8'))
        key = (u['model'], u['arm'])
        acc = {v: {'p': [], 'r': [], 'f': []} for v in VARIANTS}
        for rec in u['records']:
            sc = score_doc(rec['gold'], rec['pred'], cache)
            for v in VARIANTS:
                p, r, f = sc[v]
                acc[v]['p'].append(p); acc[v]['r'].append(r); acc[v]['f'].append(f)
            perdoc[(u['model'], u['arm'], u['run'])][rec['doc']] = sc['judged'][2]
        for v in VARIANTS:
            runs[key][v].append({
                'f1': statistics.mean(acc[v]['f']),
                'p': statistics.mean(acc[v]['p']),
                'r': statistics.mean(acc[v]['r'])})
        J.save_cache(cache)
        print(f"  [{n}/{len(units)}] {u['model']:<24}{u['arm']:<8}run{u['run']}  "
              f"legacy={runs[key]['legacy'][-1]['f1']:.4f}  "
              f"judged={runs[key]['judged'][-1]['f1']:.4f}", flush=True)

    res = {'units': len(units), 'judge_validated': True,
           'judge_agreement': 0.962, 'judge_kappa': 0.9231, 'arms': {}}
    for (model, arm), v in sorted(runs.items()):
        res['arms'][f'{model}|{arm}'] = {
            'n_runs': len(v['legacy']),
            **{var: {
                'f1_mean': round(statistics.mean(x['f1'] for x in v[var]), 4),
                'f1_sd': round(statistics.stdev([x['f1'] for x in v[var]]), 4)
                          if len(v[var]) > 1 else 0.0,
                'p_mean': round(statistics.mean(x['p'] for x in v[var]), 4),
                'r_mean': round(statistics.mean(x['r'] for x in v[var]), 4),
                'per_run': [round(x['f1'], 4) for x in v[var]],
            } for var in VARIANTS}}

    # scoped vs full, paired by document within run
    deltas = []
    for run in (1, 2, 3):
        f = perdoc.get(('gpt-4o-mini-2024-07-18', 'full', run), {})
        s = perdoc.get(('gpt-4o-mini-2024-07-18', 'scoped', run), {})
        for doc in set(f) & set(s):
            deltas.append(s[doc] - f[doc])
    if deltas:
        lo, hi = boot_ci(deltas)
        res['scoped_vs_full_judged'] = {
            'mean_delta': round(statistics.mean(deltas), 4),
            'ci95_bootstrap_documents': [lo, hi], 'n_pairs': len(deltas),
            'scoped_better': sum(1 for d in deltas if d > 0),
            'full_better': sum(1 for d in deltas if d < 0),
            'ties': sum(1 for d in deltas if d == 0)}

    with open(OUT, 'w', encoding='utf-8') as f:
        json.dump(res, f, ensure_ascii=False, indent=2)

    print(f"\n{'='*86}\n  IE-F1 BY ARM (same predictions, four metrics)\n{'='*86}")
    print(f"  {'backbone':<24}{'arm':<8}{'legacy':>9}{'pairset':>9}"
          f"{'judged':>9}{'j_nosev':>9}{'infl':>9}")
    print('  ' + '-' * 78)
    for k, d in res['arms'].items():
        m, a = k.split('|')
        lg, jd = d['legacy']['f1_mean'], d['judged']['f1_mean']
        print(f"  {m:<24}{a:<8}{lg:>9.4f}{d['pairset']['f1_mean']:>9.4f}"
              f"{jd:>9.4f}{d['judged_nosev']['f1_mean']:>9.4f}"
              f"{(lg/jd if jd else float('inf')):>8.1f}x")

    if 'scoped_vs_full_judged' in res:
        s = res['scoped_vs_full_judged']
        print(f"\n  scoped - full (judged, paired over documents): "
              f"{s['mean_delta']:+.4f}")
        print(f"    95% CI {s['ci95_bootstrap_documents']}  n={s['n_pairs']}  "
              f"(scoped better {s['scoped_better']}, full better {s['full_better']}, "
              f"ties {s['ties']})")
        lo, hi = s['ci95_bootstrap_documents']
        print(f"    -> CI {'includes' if lo <= 0 <= hi else 'excludes'} zero")

    print(f"\n  judge cache: {len(J.load_cache())} pairs\n  -> {OUT}")


if __name__ == '__main__':
    main()

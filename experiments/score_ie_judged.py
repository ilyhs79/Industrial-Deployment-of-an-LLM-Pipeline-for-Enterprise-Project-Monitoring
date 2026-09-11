"""
Rescore saved predictions under the judged metric.
===================================================
No generation: reads predictions_ie_deployed.json and scores the same
outputs three ways, so the differences are the metric's and nothing else's.

  legacy   original formula (duplicates score repeatedly, recall can
           exceed 1)
  pairset  one-to-one on (project, severity), text ignored
  judged   one-to-one over pairs an LLM judge calls the same issue
  judged_nosev
           same, severity ignored -- separates issue recovery from
           severity agreement

The judged columns are NOT reportable until score_ie_judge_validation.py
has checked the judge against a human on a blind sample; this script
prints that reminder with its results.

Usage:
  python experiments/score_ie_judged.py
"""

import sys, os, json, statistics

if sys.platform == 'win32' and hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
PRED = os.path.join(ROOT, 'experiments', 'predictions_ie_deployed.json')
OUT = os.path.join(ROOT, 'experiments', 'results_ie_judged.json')

import ie_metrics as M
import ie_judge as J


def main():
    with open(PRED, encoding='utf-8') as f:
        data = json.load(f)
    runs = data['runs']
    cache = J.load_cache()

    n_pairs = sum(
        1 for run in runs for rec in run
        for g in rec['gold'] for p in rec['pred']
        if M._norm(g.get('project')) == M._norm(p.get('project', '')))
    print(f"[INFO] {data['model']}, {len(runs)} runs, "
          f"{sum(len(r) for r in runs)} doc-runs, "
          f"{n_pairs} project-matched candidate pairs\n")

    variants = ['legacy', 'pairset', 'judged', 'judged_nosev']
    agg = {v: [] for v in variants}
    rec_agg = {v: [] for v in variants}
    pre_agg = {v: [] for v in variants}

    for ri, run in enumerate(runs, 1):
        per = {v: [] for v in variants}
        perr = {v: [] for v in variants}
        perp = {v: [] for v in variants}
        for rec in run:
            g, p = rec['gold'], rec['pred']
            lp, lr, lf = M.score_legacy(g, p)
            sp, sr, sf, _ = M.score_matched(g, p, use_severity=True, tau=None)
            jp, jr, jf, _ = J.score_judged(g, p, cache=cache, require_severity=True)
            np_, nr, nf, _ = J.score_judged(g, p, cache=cache, require_severity=False)
            for v, (a, b, c) in zip(variants, [(lp, lr, lf), (sp, sr, sf),
                                               (jp, jr, jf), (np_, nr, nf)]):
                perp[v].append(a); perr[v].append(b); per[v].append(c)
        for v in variants:
            agg[v].append(statistics.mean(per[v]))
            rec_agg[v].append(statistics.mean(perr[v]))
            pre_agg[v].append(statistics.mean(perp[v]))
        print(f"  run {ri}: " + "  ".join(
            f"{v}={agg[v][-1]:.4f}" for v in variants))
    J.save_cache(cache)

    res = {'model': data['model'], 'n_runs': len(runs),
           'variants': {v: {
               'f1_mean': round(statistics.mean(agg[v]), 4),
               'precision_mean': round(statistics.mean(pre_agg[v]), 4),
               'recall_mean': round(statistics.mean(rec_agg[v]), 4),
               'per_run': [round(x, 4) for x in agg[v]]} for v in variants},
           'judge_validated': False}
    with open(OUT, 'w', encoding='utf-8') as f:
        json.dump(res, f, ensure_ascii=False, indent=2)

    print(f"\n{'='*66}\n  SAME PREDICTIONS, FOUR METRICS\n{'='*66}")
    print(f"  {'variant':<16}{'IE-F1':>9}{'P':>9}{'R':>9}")
    print('  ' + '-' * 44)
    for v in variants:
        d = res['variants'][v]
        print(f"  {v:<16}{d['f1_mean']:>9.4f}{d['precision_mean']:>9.4f}"
              f"{d['recall_mean']:>9.4f}")
    leg = res['variants']['legacy']['f1_mean']
    jud = res['variants']['judged']['f1_mean']
    print(f"\n  legacy overstates judged issue recovery by "
          f"{leg - jud:+.4f} ({leg / jud if jud else float('inf'):.2f}x)")
    print(f"  severity costs {res['variants']['judged_nosev']['f1_mean'] - jud:+.4f} "
          f"of judged F1")
    print(f"\n  judge cache: {len(J.load_cache())} pairs")
    print("  NOT REPORTABLE until the judge is validated against a human "
          "sample\n  (make_ie_judge_sheet.py -> score_ie_judge_validation.py)")
    print(f"\n  -> {OUT}")


if __name__ == '__main__':
    main()

"""
Metric design check on the deployed backbone.
==============================================
Generates full-pipeline predictions once per run, SAVES THEM, and scores
the same saved predictions under every variant in ie_metrics. Saving is
the point: the current numbers had to be regenerated to rescore because no
experiment ever kept its predictions, which is why a metric defect cost a
full re-run instead of a rescore.

Answers three questions before committing to a full re-measurement:

  1. How much did the duplicate-counting bug inflate scores?
     -> legacy vs pairset.
  2. Does requiring issue content change the picture, and how sharply does
     it depend on the threshold?
     -> content@tau sweep. A conclusion that flips between 0.6 and 0.8 is
        threshold-driven and must not be reported as a finding.
  3. How much of the score is severity agreement rather than issue
     recovery?
     -> content vs content_nosev at matched tau, given kappa = 0.488.

Usage:
  python experiments/validate_ie_metric.py
"""

import sys, os, json, statistics

if sys.platform == 'win32' and hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
PRED_OUT = os.path.join(ROOT, 'experiments', 'predictions_ie_deployed.json')
OUT = os.path.join(ROOT, 'experiments', 'results_ie_metric_validation.json')

import experiment_pma_f1 as P
import ie_metrics as M

MODEL = 'gpt-4o-mini-2024-07-18'
N_RUNS = 2
TAUS = (0.5, 0.6, 0.7, 0.8, 0.9)


def generate(docs, gmap):
    """One pass; returns per-document gold and predicted issue lists."""
    recs = []
    for d in docs:
        fp = os.path.join(P.RAW_DIR, d['doc'])
        if not os.path.exists(fp):
            continue
        with open(fp, encoding='utf-8') as f:
            text = f.read()
        pred = P.run_full_dashboard(text, d['doc'])
        recs.append({'doc': d['doc'],
                     'gold': gmap.get(d['doc'], {}).get('task2', []),
                     'pred': pred})
        print(f"    {d['doc'][:44]:<46} gold={len(recs[-1]['gold']):>3} "
              f"pred={len(pred):>3}")
    return recs


def main():
    gold = P.load_gold()
    docs = gold.get('documents', [])
    gmap = {d['doc']: d for d in docs}
    os.environ['LLM_MODEL_NAME'] = MODEL
    print(f"[INFO] {MODEL}, {len(docs)} docs x {N_RUNS} runs\n")

    runs = []
    for i in range(1, N_RUNS + 1):
        print(f"{'='*72}\n  generation run {i}/{N_RUNS}\n{'='*72}")
        runs.append(generate(docs, gmap))
    with open(PRED_OUT, 'w', encoding='utf-8') as f:
        json.dump({'model': MODEL, 'runs': runs}, f, ensure_ascii=False, indent=2)
    print(f"\n  predictions saved -> {PRED_OUT}")

    print(f"\n{'='*72}\n  scoring (no further generation)\n{'='*72}")
    variants = ['legacy', 'pairset']
    for t in TAUS:
        variants += [f'content@{t}', f'content_nosev@{t}']

    agg = {v: [] for v in variants}
    over_one = 0
    for run in runs:
        per_variant = {v: [] for v in variants}
        for rec in run:
            sc = M.score_all(rec['gold'], rec['pred'], taus=TAUS)
            if sc['legacy']['r'] > 1.0:
                over_one += 1
            for v in variants:
                per_variant[v].append(sc[v]['f1'])
        for v in variants:
            agg[v].append(statistics.mean(per_variant[v]))

    res = {'model': MODEL, 'n_runs': N_RUNS, 'n_docs': len(docs),
           'legacy_recall_over_1_docs': over_one,
           'variants': {v: {'f1_mean': round(statistics.mean(agg[v]), 4),
                            'per_run': [round(x, 4) for x in agg[v]]}
                        for v in variants}}
    with open(OUT, 'w', encoding='utf-8') as f:
        json.dump(res, f, ensure_ascii=False, indent=2)

    print(f"\n  {'variant':<22}{'IE-F1':>9}{'per run':>22}")
    print('  ' + '-' * 54)
    for v in variants:
        d = res['variants'][v]
        print(f"  {v:<22}{d['f1_mean']:>9.4f}{str(d['per_run']):>22}")

    leg = res['variants']['legacy']['f1_mean']
    ps = res['variants']['pairset']['f1_mean']
    print(f"\n  duplicate-bug inflation : {leg:.4f} -> {ps:.4f} "
          f"({leg - ps:+.4f}); {over_one} doc-runs had legacy recall > 1")
    cs = [res['variants'][f'content@{t}']['f1_mean'] for t in TAUS]
    print(f"  content sweep           : "
          + '  '.join(f'{t}:{c:.3f}' for t, c in zip(TAUS, cs)))
    print(f"  sweep spread            : {max(cs) - min(cs):.4f} "
          f"({'threshold-sensitive' if max(cs) - min(cs) > 0.1 else 'stable'})")
    print(f"\n  -> {OUT}")


if __name__ == '__main__':
    main()

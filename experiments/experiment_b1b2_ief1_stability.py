"""
B1 / B2 IE-F1 under the corrected harness, repeated.
======================================================
Table 1's IE-F1 column mixed regimes: "Ours" was the post-recency-fix
3-run mean (0.423) while B1 (0.343) and B2 (0.019) were still the
pre-fix single-run values from _pre_recency_fix_backup/. A post-fix
single run exists (B1 0.447, B2 0.000) but was never carried into the
table, and neither baseline was ever repeated, so the column compared a
3-run mean against single runs from a different evaluation regime.

This re-runs both baselines on the deployed backbone over the full
22-document corpus, 3 runs each -- the same protocol as the full system's
IE-F1 (experiment_ief1_stability.py) -- so every cell in that column comes
from the same regime and the same number of repetitions.

Note on the two arms:
  B1  routes nothing: every taxonomy project gets a Stage-3 history call
      and a Stage-4 dashboard call, the latter with the pinned
      reference_date, so it is affected by the recency fix exactly as the
      full system is.
  B2  skips normalisation and reads issues straight from the history
      without a Stage-4 call, so the recency gate never applies to it;
      it is repeated here only because its single run is as exposed to
      run-to-run variance as any other LLM-judgement metric.

Usage:
  python experiments/experiment_b1b2_ief1_stability.py
"""

import sys, os, json, statistics

if sys.platform == 'win32' and hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, 'experiments', 'results_b1b2_ief1_stability.json')

import experiment_pma_f1 as P

N_RUNS = 3
MODEL = 'gpt-4o-mini-2024-07-18'   # Table 1 is a deployed-backbone ablation


def run_arm_once(arm, docs, gmap):
    """One pass over the corpus for one arm. Returns (per-doc F1 list,
    n_docs_with_no_prediction) -- the latter is a health signal: a network
    outage shows up as every document silently scoring zero."""
    f1s, empty = [], 0
    for doc_entry in docs:
        doc_name = doc_entry['doc']
        fpath = os.path.join(P.RAW_DIR, doc_name)
        if not os.path.exists(fpath):
            continue
        with open(fpath, 'r', encoding='utf-8') as f:
            doc_text = f.read()
        gold_issues = gmap.get(doc_name, {}).get('task2', [])

        if arm == 'b1':
            _found, pred_issues = P.run_b1_pipeline(doc_text, doc_name)
        else:
            pred_issues = P.run_b2_dashboard(doc_text, doc_name)

        if not pred_issues:
            empty += 1
        pr, rc, f1 = P.compute_ie_f1(gold_issues, pred_issues)
        f1s.append(f1)
    return f1s, empty


def main():
    gold = P.load_gold()
    docs = gold.get('documents', [])
    gmap = {d['doc']: d for d in docs}
    os.environ['LLM_MODEL_NAME'] = MODEL

    print(f"[INFO] {MODEL}: B1 and B2 IE-F1, {len(docs)} docs x {N_RUNS} runs each\n")

    results = {}
    for arm in ('b1', 'b2'):
        print(f"{'='*64}\n  {arm.upper()}\n{'='*64}")
        runs, empties = [], []
        for i in range(1, N_RUNS + 1):
            f1s, empty = run_arm_once(arm, docs, gmap)
            avg = sum(f1s) / len(f1s) if f1s else 0.0
            runs.append(avg)
            empties.append(empty)
            print(f"  run {i}: IE-F1={avg:.4f}  "
                  f"({len(f1s)} docs scored, {empty} produced no issues)")

        mean = statistics.mean(runs)
        sd = statistics.stdev(runs) if len(runs) > 1 else 0.0
        results[arm] = {
            'model': MODEL, 'n_runs': N_RUNS, 'n_docs': len(docs),
            'ief1_per_run': [round(x, 4) for x in runs],
            'mean_ief1': round(mean, 4),
            'sd_ief1': round(sd, 4),
            'min_ief1': round(min(runs), 4),
            'max_ief1': round(max(runs), 4),
            'range_pp': round((max(runs) - min(runs)) * 100, 1),
            'docs_with_no_issues_per_run': empties,
        }
        r = results[arm]
        print(f"\n  mean={r['mean_ief1']:.4f}  sd={r['sd_ief1']:.4f}  "
              f"range=[{r['min_ief1']:.4f}, {r['max_ief1']:.4f}]\n")

    with open(OUT, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"{'='*64}\n  SUMMARY (deployed backbone, corrected harness)\n{'='*64}")
    print(f"  {'Arm':<6}{'mean':>9}{'sd':>9}{'min':>9}{'max':>9}")
    print('  ' + '-' * 44)
    for arm, r in results.items():
        print(f"  {arm.upper():<6}{r['mean_ief1']:>9.4f}{r['sd_ief1']:>9.4f}"
              f"{r['min_ief1']:>9.4f}{r['max_ief1']:>9.4f}")
    print(f"\n  For comparison, full system (same protocol): 0.4233 "
          f"(3 runs, results_ief1_stability.json)")
    print(f"\n  -> {OUT}")


if __name__ == '__main__':
    main()

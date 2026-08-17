"""
PMA-F1 run-to-run stability
============================
While re-running IE-F1 with the recency-date fix (which only touches Stage-4
dashboard calls), the PMA-F1 numbers for the FULL system also changed
substantially between runs -- even though PMA is computed purely from
Stage-2 extraction (run_full_extraction), a code path the fix never touched.
That means the single-run point estimates in the paper may not be reliable.

This script repeats Stage-2 extraction + PMA scoring N times per backbone
(no Stage 3/4 needed, so it is cheap: 1 API call per document per run) and
reports the run-to-run distribution, not just a mean.

Usage:
  python experiments/experiment_pma_stability.py
"""

import sys, os, json, statistics

if sys.platform == 'win32' and hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, 'experiments', 'results_pma_stability.json')

import experiment_pma_f1 as P

N_RUNS = 5
MODEL_PLAN = P.MODEL_PLAN  # same backbones/subsets as the main IE-F1 experiment


EXTRACTORS = {
    'full': P.run_full_extraction,
    'b2':   P.run_b2_extraction,
}


def run_once(model_name, documents, mode='full'):
    os.environ['LLM_MODEL_NAME'] = model_name
    extractor = EXTRACTORS[mode]
    triples = []
    for doc_entry in documents:
        doc_name = doc_entry['doc']
        fpath = os.path.join(P.RAW_DIR, doc_name)
        if not os.path.exists(fpath):
            continue
        with open(fpath, 'r', encoding='utf-8') as f:
            doc_text = f.read()
        # matches the exact gold filter used in experiment_pma_f1.py's main();
        # verified empirically that gold contains zero ambiguous-labelled
        # items, so this exclusion is a no-op either way -- kept for parity.
        gold_projs = set(item['project'] for item in doc_entry.get('task1', [])
                         if item.get('project') and item['project'] != '[ambiguous]')
        pred = extractor(doc_text, doc_name)
        pr, rc, f1 = P.compute_pma_f1(gold_projs, pred)
        triples.append((pr, rc, f1))
    return triples


def main():
    gold = P.load_gold()
    documents = gold.get('documents', [])
    modes = ['full', 'b2']

    results = {mode: {} for mode in modes}
    for model_name, stride in MODEL_PLAN:
        docs = documents[::stride] if stride > 1 else documents
        for mode in modes:
            print(f"\n{'='*64}\n  {model_name} [{mode}]  ({len(docs)} docs x {N_RUNS} runs)\n{'='*64}")
            f1_runs = []
            for run_i in range(1, N_RUNS + 1):
                triples = run_once(model_name, docs, mode=mode)
                avg_p = sum(t[0] for t in triples) / len(triples)
                avg_r = sum(t[1] for t in triples) / len(triples)
                avg_f1 = sum(t[2] for t in triples) / len(triples)
                f1_runs.append(avg_f1)
                print(f"  run {run_i}: P={avg_p:.1%}  R={avg_r:.1%}  F1={avg_f1:.1%}")

            mean_f1 = statistics.mean(f1_runs)
            sd_f1 = statistics.stdev(f1_runs) if len(f1_runs) > 1 else 0.0
            results[mode][model_name] = {
                'n_runs': N_RUNS, 'n_docs': len(docs),
                'f1_per_run': [round(x, 4) for x in f1_runs],
                'mean_f1': round(mean_f1, 4),
                'stdev_f1': round(sd_f1, 4),
                'min_f1': round(min(f1_runs), 4),
                'max_f1': round(max(f1_runs), 4),
                'range_pp': round((max(f1_runs) - min(f1_runs)) * 100, 1),
            }
            r = results[mode][model_name]
            print(f"\n  mean={r['mean_f1']:.1%}  sd={r['stdev_f1']:.1%}  "
                  f"range=[{r['min_f1']:.1%}, {r['max_f1']:.1%}]  "
                  f"({r['range_pp']}pp spread across {N_RUNS} runs)")

    with open(OUT, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    for mode in modes:
        print(f"\n{'='*64}\n  PMA-F1 STABILITY SUMMARY [{mode}]\n{'='*64}")
        print(f"  {'Backbone':<24}{'mean':>8}{'sd':>8}{'min':>8}{'max':>8}{'range(pp)':>11}")
        print('  ' + '-' * 66)
        for m, r in results[mode].items():
            print(f"  {m:<24}{r['mean_f1']:>7.1%}{r['stdev_f1']:>8.1%}"
                  f"{r['min_f1']:>8.1%}{r['max_f1']:>8.1%}{r['range_pp']:>10.1f}")
    print(f"\n  -> {OUT}")


if __name__ == '__main__':
    main()

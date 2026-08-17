"""
IE-F1 run-to-run stability
============================
The PMA-F1 stability check found substantial run-to-run variance (~9-10pp
spread over 5 runs, all backbones) in Stage-2 project extraction alone, even
at temperature=0.1. IE-F1's "full" pipeline inherits that same Stage-2 step
AND adds two more LLM-judgment stages on top (Stage-3 history generation,
Stage-4 dashboard + issue extraction), so it is at least as likely to be
unstable -- and unlike PMA, it has never been stability-checked: the numbers
in the paper come from a single run, freshly recomputed after the
recency-date fix.

N_RUNS=3 rather than PMA's 5: the full 4-stage pipeline costs roughly
1 + 3k API calls per document (k = matched projects, extract + history +
dashboard + issue-extraction each), versus PMA's 1 call per document, so
matching N_RUNS=5 would cost ~15x more than the PMA check. 3 runs still
gives min/max/range, which is what mainly matters here: is the single-run
number reported in the paper within a plausible range, or an outlier.

Usage:
  python experiments/experiment_ief1_stability.py
"""

import sys, os, json, statistics

if sys.platform == 'win32' and hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, 'experiments', 'results_ief1_stability.json')

import experiment_pma_f1 as P

N_RUNS = 3
MODEL_PLAN = P.MODEL_PLAN


def run_once(model_name, documents, gmap):
    os.environ['LLM_MODEL_NAME'] = model_name
    f1s = []
    for doc_entry in documents:
        doc_name = doc_entry['doc']
        fpath = os.path.join(P.RAW_DIR, doc_name)
        if not os.path.exists(fpath):
            continue
        with open(fpath, 'r', encoding='utf-8') as f:
            doc_text = f.read()
        gold_issues = gmap.get(doc_name, {}).get('task2', [])
        pred_issues = P.run_full_dashboard(doc_text, doc_name)
        pr, rc, f1 = P.compute_ie_f1(gold_issues, pred_issues)
        f1s.append(f1)
    return f1s


def main():
    gold = P.load_gold()
    documents = gold.get('documents', [])
    gmap = {d['doc']: d for d in documents}

    results = {}
    for model_name, stride in MODEL_PLAN:
        docs = documents[::stride] if stride > 1 else documents
        print(f"\n{'='*64}\n  {model_name}  ({len(docs)} docs x {N_RUNS} runs)\n{'='*64}")
        f1_runs = []
        for run_i in range(1, N_RUNS + 1):
            f1s = run_once(model_name, docs, gmap)
            avg_f1 = sum(f1s) / len(f1s) if f1s else 0.0
            f1_runs.append(avg_f1)
            print(f"  run {run_i}: IE-F1={avg_f1:.1%}  (n_docs_scored={len(f1s)})")

        mean_f1 = statistics.mean(f1_runs)
        sd_f1 = statistics.stdev(f1_runs) if len(f1_runs) > 1 else 0.0
        results[model_name] = {
            'n_runs': N_RUNS, 'n_docs': len(docs),
            'f1_per_run': [round(x, 4) for x in f1_runs],
            'mean_f1': round(mean_f1, 4),
            'stdev_f1': round(sd_f1, 4),
            'min_f1': round(min(f1_runs), 4),
            'max_f1': round(max(f1_runs), 4),
            'range_pp': round((max(f1_runs) - min(f1_runs)) * 100, 1),
        }
        r = results[model_name]
        print(f"\n  mean={r['mean_f1']:.1%}  sd={r['stdev_f1']:.1%}  "
              f"range=[{r['min_f1']:.1%}, {r['max_f1']:.1%}]  "
              f"({r['range_pp']}pp spread across {N_RUNS} runs)")

    with open(OUT, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"\n{'='*64}\n  IE-F1 STABILITY SUMMARY\n{'='*64}")
    print(f"  {'Backbone':<24}{'mean':>8}{'sd':>8}{'min':>8}{'max':>8}{'range(pp)':>11}")
    print('  ' + '-' * 66)
    for m, r in results.items():
        print(f"  {m:<24}{r['mean_f1']:>7.1%}{r['stdev_f1']:>8.1%}"
              f"{r['min_f1']:>8.1%}{r['max_f1']:>8.1%}{r['range_pp']:>10.1f}")
    print(f"\n  -> {OUT}")


if __name__ == '__main__':
    main()

"""
Paired 8-document comparison across all three backbones.
===========================================================
Table 3 compares gpt-4o-mini/gpt-4.1-mini (full 22-doc corpus) against
gpt-5.2 (an 8-document stratified subset, cost-bounded) as if they were
directly comparable. A reviewer correctly flagged that they are not: the
gpt-5.2 numbers reflect a different, smaller document mix, so cross-row
comparisons in Table 3 are confounded by corpus composition as well as
backbone.

This script re-runs PMA-F1 (5 reps, matching experiment_pma_stability.py's
protocol) and IE-F1 (3 reps, matching experiment_ief1_stability.py's
protocol) for gpt-4o-mini and gpt-4.1-mini restricted to the SAME 8
documents gpt-5.2 already uses (eval_doc_list.txt[::3] -- see MODEL_PLAN
in experiment_pma_f1.py). gpt-5.2's existing stability results already use
this exact subset, so no re-run is needed for that arm; this script's
output is meant to be reported alongside them as a true paired comparison.

Usage:
  python experiments/experiment_paired8_stability.py
"""
import sys, os, json, statistics

if sys.platform == 'win32' and hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, 'experiments', 'results_paired8_stability.json')

import experiment_pma_f1 as P

PMA_N_RUNS = 5
IEF1_N_RUNS = 3
MODELS = ['gpt-4o-mini-2024-07-18', 'gpt-4.1-mini']


def load_paired_docs():
    gold = P.load_gold()
    documents = gold.get('documents', [])
    return documents[::3]  # same stride gpt-5.2 uses -- 8 of 22 docs


def run_pma_once(model_name, docs):
    os.environ['LLM_MODEL_NAME'] = model_name
    triples = []
    for doc_entry in docs:
        doc_name = doc_entry['doc']
        fpath = os.path.join(P.RAW_DIR, doc_name)
        if not os.path.exists(fpath):
            continue
        with open(fpath, 'r', encoding='utf-8') as f:
            doc_text = f.read()
        gold_projs = set(item['project'] for item in doc_entry.get('task1', [])
                         if item.get('project') and item['project'] != '[ambiguous]')
        pred = P.run_full_extraction(doc_text, doc_name)
        pr, rc, f1 = P.compute_pma_f1(gold_projs, pred)
        triples.append((pr, rc, f1))
    return triples


def run_ief1_once(model_name, docs, gmap):
    os.environ['LLM_MODEL_NAME'] = model_name
    f1s = []
    for doc_entry in docs:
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
    docs = load_paired_docs()
    gmap = {d['doc']: d for d in docs}
    print(f"[INFO] Paired subset: {len(docs)} documents (same 8 gpt-5.2 uses)\n")

    results = {}
    for model_name in MODELS:
        print(f"\n{'='*64}\n  {model_name}\n{'='*64}")

        pma_runs = []
        for i in range(1, PMA_N_RUNS + 1):
            triples = run_pma_once(model_name, docs)
            avg_p = sum(t[0] for t in triples) / len(triples)
            avg_r = sum(t[1] for t in triples) / len(triples)
            avg_f1 = sum(t[2] for t in triples) / len(triples)
            pma_runs.append(avg_f1)
            print(f"  PMA run {i}: P={avg_p:.1%} R={avg_r:.1%} F1={avg_f1:.1%}")

        ief1_runs = []
        for i in range(1, IEF1_N_RUNS + 1):
            f1s = run_ief1_once(model_name, docs, gmap)
            avg_f1 = sum(f1s) / len(f1s) if f1s else 0.0
            ief1_runs.append(avg_f1)
            print(f"  IE-F1 run {i}: {avg_f1:.1%}")

        results[model_name] = {
            'n_docs': len(docs),
            'pma_f1_per_run': [round(x, 4) for x in pma_runs],
            'pma_f1_mean': round(statistics.mean(pma_runs), 4),
            'pma_f1_sd': round(statistics.stdev(pma_runs), 4) if len(pma_runs) > 1 else 0.0,
            'pma_f1_range_pp': round((max(pma_runs) - min(pma_runs)) * 100, 1),
            'ief1_per_run': [round(x, 4) for x in ief1_runs],
            'ief1_mean': round(statistics.mean(ief1_runs), 4),
            'ief1_sd': round(statistics.stdev(ief1_runs), 4) if len(ief1_runs) > 1 else 0.0,
        }
        r = results[model_name]
        print(f"\n  PMA-F1: mean={r['pma_f1_mean']:.1%} sd={r['pma_f1_sd']:.1%} "
              f"range={r['pma_f1_range_pp']}pp")
        print(f"  IE-F1:  mean={r['ief1_mean']:.1%} sd={r['ief1_sd']:.1%}")

    with open(OUT, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\n[DONE] -> {OUT}")


if __name__ == '__main__':
    main()

"""
B5 (hybrid RAG) IE-F1, repeated.
==================================
The repeated-run protocol (\\S{setup}) repeats every metric that depends on
an LLM judgement, and B1's IE-F1 was brought under it by
experiment_b1b2_ief1_stability.py. B5 was still a single run per backbone
(results_b5_rag_*.json), so Table 3's hybrid-RAG column compared 3-run
means against single points -- the same regime mismatch that Table 1's
IE-F1 column had.

This re-runs B5 three times per backbone under the same MODEL_PLAN strides
the original used (full corpus for the two cheaper backbones, the
cost-bounded subset for gpt-5.2), so the reported figure is a 3-run mean
on the same document set as before.

Retrieval (chunking, BM25, dense embeddings, RRF) is rebuilt per run; the
index itself is deterministic, so the variance measured here is the
generation step's.

Usage:
  python experiments/experiment_b5_ief1_stability.py
"""

import sys, os, json, statistics

if sys.platform == 'win32' and hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, 'experiments', 'results_b5_ief1_stability.json')

import experiment_b5_rag as B5

N_RUNS = 3


def main():
    doc_list = B5.load_eval_docs()
    with open(B5.GOLD_PATH, 'r', encoding='utf-8') as f:
        gold_data = json.load(f)
    gold_map = {d['doc']: d for d in gold_data.get('documents', [])}

    results = {}
    for model_name, stride in B5.MODEL_PLAN:
        docs = doc_list[::stride] if stride > 1 else doc_list
        tag = model_name.replace('.', '').replace('-', '_')
        print(f"\n{'#'*64}\n#  {model_name}  ({len(docs)} docs x {N_RUNS} runs)\n{'#'*64}")

        runs = []
        for i in range(1, N_RUNS + 1):
            avg = B5.run_b5_for_model(model_name, docs, gold_map, f'{tag}_run{i}')
            runs.append(avg)
            print(f"  >> run {i}: IE-F1 = {avg:.4f}")

        results[model_name] = {
            'n_docs': len(docs), 'n_runs': N_RUNS,
            'per_run': [round(x, 4) for x in runs],
            'mean': round(statistics.mean(runs), 4),
            'sd': round(statistics.stdev(runs), 4) if len(runs) > 1 else 0.0,
            'min': round(min(runs), 4), 'max': round(max(runs), 4),
            'range_pp': round((max(runs) - min(runs)) * 100, 1),
        }
        r = results[model_name]
        print(f"\n  {model_name}: mean={r['mean']:.4f} sd={r['sd']:.4f} "
              f"range=[{r['min']:.4f}, {r['max']:.4f}]")

    with open(OUT, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"\n{'='*64}\n  B5 IE-F1: single run -> {N_RUNS}-run mean\n{'='*64}")
    prior = {'gpt-4o-mini-2024-07-18': 0.354, 'gpt-4.1-mini': 0.572,
             'gpt-5.2': 0.645}
    print(f"  {'backbone':<26}{'was':>8}{'mean':>9}{'sd':>8}{'range':>18}")
    print('  ' + '-' * 68)
    for m, r in results.items():
        rng = f"[{r['min']:.3f}, {r['max']:.3f}]"
        print(f"  {m:<26}{prior.get(m, 0):>8.3f}{r['mean']:>9.4f}"
              f"{r['sd']:>8.4f}{rng:>18}")
    print(f"\n  -> {OUT}")


if __name__ == '__main__':
    main()

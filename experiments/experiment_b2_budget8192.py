"""
B2 re-measured at the production token budget.
================================================
B2 (no normalisation) re-implements Stage-2 extraction locally so it can
skip _remap_extracted_data. That re-implementation capped completion at
4,096 tokens while the deployed extraction call allows 8,192 -- the same
harness/production budget mismatch that \\S{results} reports for PSR.
Leaving it in place would confound the normalisation ablation with the
token-budget artifact the paper itself identifies.

experiment_pma_f1.py now uses 8,192 for both B2 entry points. This script
re-measures B2 under that corrected budget on the deployed backbone, using
the protocols the paper states for each metric: PMA-F1 5 runs, IE-F1 3 runs.

Prior values (4,096 budget): PMA-F1 P/F1 = 2.8/2.9, IE-F1 = 0.000.

Usage:
  python experiments/experiment_b2_budget8192.py
"""

import sys, os, json, statistics

if sys.platform == 'win32' and hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, 'experiments', 'results_b2_budget8192.json')

import experiment_pma_f1 as P

MODEL = 'gpt-4o-mini-2024-07-18'   # Table 1 is a deployed-backbone ablation
PMA_RUNS = 5
IEF1_RUNS = 3


def pma_once(docs):
    triples = []
    for d in docs:
        fp = os.path.join(P.RAW_DIR, d['doc'])
        if not os.path.exists(fp):
            continue
        with open(fp, encoding='utf-8') as f:
            text = f.read()
        gold = set(i['project'] for i in d.get('task1', [])
                   if i.get('project') and i['project'] != '[ambiguous]')
        pred = P.run_b2_extraction(text, d['doc'])
        triples.append(P.compute_pma_f1(gold, pred))
    return triples


def ief1_once(docs, gmap):
    f1s, empty = [], 0
    for d in docs:
        fp = os.path.join(P.RAW_DIR, d['doc'])
        if not os.path.exists(fp):
            continue
        with open(fp, encoding='utf-8') as f:
            text = f.read()
        pred = P.run_b2_dashboard(text, d['doc'])
        if not pred:
            empty += 1
        _p, _r, f1 = P.compute_ie_f1(gmap.get(d['doc'], {}).get('task2', []), pred)
        f1s.append(f1)
    return f1s, empty


def main():
    gold = P.load_gold()
    docs = gold.get('documents', [])
    gmap = {d['doc']: d for d in docs}
    os.environ['LLM_MODEL_NAME'] = MODEL
    print(f"[INFO] B2 @ max_tokens=8192, {MODEL}, {len(docs)} docs\n")

    print('=' * 60 + '\n  PMA-F1 (5 runs)\n' + '=' * 60)
    p_runs, r_runs, f_runs = [], [], []
    for i in range(1, PMA_RUNS + 1):
        t = pma_once(docs)
        ap = sum(x[0] for x in t) / len(t)
        ar = sum(x[1] for x in t) / len(t)
        af = sum(x[2] for x in t) / len(t)
        p_runs.append(ap); r_runs.append(ar); f_runs.append(af)
        print(f"  run {i}: P={ap:.1%}  R={ar:.1%}  F1={af:.1%}")

    print('\n' + '=' * 60 + '\n  IE-F1 (3 runs)\n' + '=' * 60)
    i_runs, empties = [], []
    for i in range(1, IEF1_RUNS + 1):
        f1s, empty = ief1_once(docs, gmap)
        avg = sum(f1s) / len(f1s) if f1s else 0.0
        i_runs.append(avg); empties.append(empty)
        print(f"  run {i}: IE-F1={avg:.4f}  ({empty}/{len(f1s)} docs produced no issues)")

    res = {
        'model': MODEL, 'max_tokens': 8192, 'n_docs': len(docs),
        'pma': {
            'n_runs': PMA_RUNS,
            'P_mean': round(statistics.mean(p_runs) * 100, 1),
            'R_mean': round(statistics.mean(r_runs) * 100, 1),
            'F1_mean': round(statistics.mean(f_runs) * 100, 1),
            'F1_sd': round(statistics.stdev(f_runs) * 100, 1),
            'F1_per_run': [round(x, 4) for x in f_runs],
        },
        'ief1': {
            'n_runs': IEF1_RUNS,
            'mean': round(statistics.mean(i_runs), 4),
            'sd': round(statistics.stdev(i_runs), 4) if len(i_runs) > 1 else 0.0,
            'per_run': [round(x, 4) for x in i_runs],
            'docs_with_no_issues_per_run': empties,
        },
        'prior_4096_budget': {'P': 2.8, 'F1': 2.9, 'ief1': 0.000},
    }
    with open(OUT, 'w', encoding='utf-8') as f:
        json.dump(res, f, ensure_ascii=False, indent=2)

    print('\n' + '=' * 60 + '\n  B2: 4,096 -> 8,192 budget\n' + '=' * 60)
    print(f"  PMA-F1 P : 2.8  -> {res['pma']['P_mean']}")
    print(f"  PMA-F1 F1: 2.9  -> {res['pma']['F1_mean']} (sd {res['pma']['F1_sd']})")
    print(f"  IE-F1    : 0.000 -> {res['ief1']['mean']:.4f}")
    print(f"\n  -> {OUT}")


if __name__ == '__main__':
    main()

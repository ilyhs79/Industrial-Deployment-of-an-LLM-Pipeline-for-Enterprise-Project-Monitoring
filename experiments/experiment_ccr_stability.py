"""
CCR run-to-run stability.
============================
The PMA-F1/IE-F1 stability checks found substantial run-to-run variance in
single LLM judgement calls at temperature 0.1. CCR depends on TWO LLM
judgement steps per bullet (generation, then blind attribution by a judge
model) and has never been stability-checked -- Limitations flags this gap
explicitly. This repeats the CCR measurement (B1 / full / scoped arms)
N=3 times on a fixed 10-document subset (the same STRESS_DOCS subset
experiment_psr_stress.py uses) and reports mean/sd/range, rather than
running the full 22-document corpus 3x (cost-prohibitive for a stability
check rather than the headline result).

Usage:
  python experiments/experiment_ccr_stability.py
"""
import sys, os, json, statistics

if sys.platform == 'win32' and hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
BACKEND = os.path.join(ROOT, 'backend')
RAW_DIR = os.path.join(BACKEND, 'raw')
EVAL_LIST = os.path.join(ROOT, 'experiments', 'eval_doc_list.txt')
sys.path.insert(0, BACKEND)

from dotenv import load_dotenv
load_dotenv(os.path.join(BACKEND, '.env'))

import experiment_contamination as C

N_RUNS = 3
with open(EVAL_LIST, encoding='utf-8') as f:
    eval_docs = [l.strip() for l in f if l.strip()]
STRESS_DOCS = eval_docs[:10]


def run_once():
    os.environ['LLM_MODEL_NAME'] = C.GEN_MODEL
    docs_scored = {'full': [], 'scoped': [], 'b1': []}
    for fname in STRESS_DOCS:
        fpath = os.path.join(RAW_DIR, fname)
        if not os.path.exists(fpath):
            continue
        with open(fpath, encoding='utf-8') as f:
            text = f.read()
        docs_scored['full'].extend(C.score_sections(C.gen_full(fname, text)))
        docs_scored['scoped'].extend(C.score_sections(C.gen_full_scoped(fname, text)))
        docs_scored['b1'].extend(C.score_sections(C.gen_b1(fname, text)))

    out = {}
    for arm, rows in docs_scored.items():
        j = sum(r['n_judged'] for r in rows)
        fo = sum(r['n_foreign'] for r in rows)
        out[arm] = round(fo / j, 4) if j else None
    return out


def main():
    print(f"[INFO] CCR stability: {N_RUNS} runs x {len(STRESS_DOCS)} docs x 3 arms\n")
    runs = {'full': [], 'scoped': [], 'b1': []}
    for i in range(1, N_RUNS + 1):
        print(f"{'='*60}\n  Run {i}/{N_RUNS}\n{'='*60}")
        ccr = run_once()
        for arm in runs:
            if ccr[arm] is not None:
                runs[arm].append(ccr[arm])
        print(f"  B1={ccr['b1']}  Full={ccr['full']}  Scoped={ccr['scoped']}")

    results = {}
    for arm, vals in runs.items():
        if not vals:
            continue
        results[arm] = {
            'n_runs': len(vals),
            'ccr_per_run': vals,
            'mean': round(statistics.mean(vals), 4),
            'sd': round(statistics.stdev(vals), 4) if len(vals) > 1 else 0.0,
            'min': round(min(vals), 4),
            'max': round(max(vals), 4),
            'range_pp': round((max(vals) - min(vals)) * 100, 1),
        }

    out_path = os.path.join(ROOT, 'experiments', 'results_ccr_stability.json')
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"\n{'='*60}\n  CCR STABILITY SUMMARY (10-doc subset, {N_RUNS} runs)\n{'='*60}")
    for arm, r in results.items():
        print(f"  {arm:<8} mean={r['mean']:.1%}  sd={r['sd']:.1%}  "
              f"range=[{r['min']:.1%}, {r['max']:.1%}]  ({r['range_pp']}pp)")
    print(f"\n  -> {out_path}")


if __name__ == '__main__':
    main()

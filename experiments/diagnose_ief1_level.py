"""
Is Table 1's IE-F1 = 0.423 still what the current code produces?
================================================================
experiment_scoped_ief1.py's unscoped arm measured 0.379 (3 runs, sd 0.0017)
where results_ief1_stability.json records 0.4233 (3 runs, [0.392, 0.452]).
File times show why that comparison is not like-for-like:

  results_ief1_stability.json   2026-08-16 12:08
  backend/wiki_manager.py       2026-08-16 18:46   <- 6.5h later

The shared generate_text call site was instrumented after that measurement
(return_meta/_usage, and max_tokens hardcoded to 8192; max_tokens_budget at
line 941 is now assigned and never read). So 0.423 and 0.379 come from
different code.

This runs the paper's own harness -- experiment_ief1_stability.run_once,
which calls P.run_full_dashboard, the exact function that produced 0.423 --
on the deployed backbone under today's code.

  reproduces ~0.379 -> 0.423 is a superseded number; Table 1 (and the other
                       backbones' IE-F1) must be re-measured, and the scoped
                       experiment's unscoped arm is sound.
  reproduces ~0.423 -> the level shift is in experiment_scoped_ief1.py, not
                       in the pipeline, and that script needs debugging
                       before any of its numbers are used.

Usage:
  python experiments/diagnose_ief1_level.py
"""

import sys, os, json, statistics

if sys.platform == 'win32' and hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, 'experiments', 'results_ief1_level_diagnosis.json')

import experiment_pma_f1 as P
import experiment_ief1_stability as S

MODEL = 'gpt-4o-mini-2024-07-18'
N_RUNS = 3
PAPER = {'mean': 0.4233, 'per_run': [0.4262, 0.4517, 0.392], 'sd': 0.030}
SCOPED_ARM = {'mean': 0.379, 'per_run': [0.3809, 0.3784, 0.3777], 'sd': 0.0017}


def main():
    gold = P.load_gold()
    docs = gold.get('documents', [])
    gmap = {d['doc']: d for d in docs}
    print(f"[INFO] paper harness, current code | {MODEL} | {len(docs)} docs "
          f"x {N_RUNS} runs\n")

    runs = []
    for i in range(1, N_RUNS + 1):
        f1s = S.run_once(MODEL, docs, gmap)
        avg = sum(f1s) / len(f1s) if f1s else 0.0
        runs.append(avg)
        print(f"  run {i}: IE-F1 = {avg:.4f}  ({len(f1s)} docs scored)")

    mean = statistics.mean(runs)
    sd = statistics.stdev(runs) if len(runs) > 1 else 0.0
    res = {
        'model': MODEL, 'n_runs': N_RUNS, 'n_docs': len(docs),
        'per_run': [round(x, 4) for x in runs],
        'mean': round(mean, 4), 'sd': round(sd, 4),
        'paper_aug16': PAPER, 'scoped_script_unscoped_arm': SCOPED_ARM,
    }

    d_paper = mean - PAPER['mean']
    d_scoped = mean - SCOPED_ARM['mean']
    res['delta_vs_paper'] = round(d_paper, 4)
    res['delta_vs_scoped_arm'] = round(d_scoped, 4)
    res['verdict'] = ('code_change' if abs(d_scoped) < abs(d_paper)
                      else 'scoped_script_bug')

    with open(OUT, 'w', encoding='utf-8') as f:
        json.dump(res, f, ensure_ascii=False, indent=2)

    print(f"\n{'='*66}\n  WHERE DOES TODAY'S CODE LAND?\n{'='*66}")
    print(f"  paper (Aug 16, pre-instrumentation) : {PAPER['mean']:.4f}")
    print(f"  scoped script's unscoped arm        : {SCOPED_ARM['mean']:.4f}")
    print(f"  paper harness, today                : {mean:.4f}  (sd {sd:.4f})")
    print(f"\n  delta vs paper value    : {d_paper:+.4f}")
    print(f"  delta vs scoped arm     : {d_scoped:+.4f}")
    if res['verdict'] == 'code_change':
        print("\n  -> lands with the scoped arm: the pipeline changed after"
              "\n     Aug 16, so 0.423 is superseded and Table 1's IE-F1"
              "\n     column needs re-measuring on all three backbones.")
    else:
        print("\n  -> lands with the paper value: experiment_scoped_ief1.py"
              "\n     has a defect; do not use its numbers until it is fixed.")
    print(f"\n  -> {OUT}")


if __name__ == '__main__':
    main()

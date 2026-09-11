"""
Why is experiment_scoped_ief1's unscoped arm 0.07 below the paper harness?
==========================================================================
diagnose_ief1_level.py showed the pipeline is unchanged: the paper's own
harness gives 0.4485 today against 0.4233 on Aug 16 (overlapping ranges).
So the gap is in experiment_scoped_ief1.run_dashboard(scoped=False), which
was written to mirror experiment_pma_f1.run_full_dashboard.

Reading the two side by side finds no difference, so compare them
empirically: same process, same documents, alternating calls, so backbone
sampling and any environment difference apply equally to both. A gap that
survives this is a real code difference; a gap that vanishes was sampling.

Reports per-document issue counts as well as F1, since a systematic
difference should show up as one function recovering fewer issues.

Usage:
  python experiments/diagnose_scoped_arm.py
"""

import sys, os, json, statistics

if sys.platform == 'win32' and hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, 'experiments', 'results_scoped_arm_diagnosis.json')

import experiment_pma_f1 as P
import experiment_scoped_ief1 as SC

MODEL = 'gpt-4o-mini-2024-07-18'


def main():
    gold = P.load_gold()
    docs = gold.get('documents', [])
    gmap = {d['doc']: d for d in docs}
    os.environ['LLM_MODEL_NAME'] = MODEL
    print(f"[INFO] paper fn vs scoped-script fn | {MODEL} | {len(docs)} docs\n")
    print(f"  {'document':<44}{'paper':>16}{'mine':>16}")
    print('  ' + '-' * 74)

    rows = []
    for d in docs:
        fp = os.path.join(P.RAW_DIR, d['doc'])
        if not os.path.exists(fp):
            continue
        with open(fp, encoding='utf-8') as f:
            text = f.read()
        g = gmap.get(d['doc'], {}).get('task2', [])

        pred_a = P.run_full_dashboard(text, d['doc'])
        _pa, _ra, f1_a = P.compute_ie_f1(g, pred_a)

        pred_b, nsec_b = SC.run_dashboard(text, d['doc'], scoped=False)
        _pb, _rb, f1_b = P.compute_ie_f1(g, pred_b)

        rows.append({'doc': d['doc'], 'gold': len(g),
                     'paper': {'f1': round(f1_a, 4), 'n_issues': len(pred_a)},
                     'mine': {'f1': round(f1_b, 4), 'n_issues': len(pred_b),
                              'n_sections': nsec_b},
                     'delta_f1': round(f1_b - f1_a, 4)})
        print(f"  {d['doc'][:42]:<44}"
              f"{f1_a:>9.3f}({len(pred_a):>2}){f1_b:>9.3f}({len(pred_b):>2})")

    mp = statistics.mean(r['paper']['f1'] for r in rows)
    mm = statistics.mean(r['mine']['f1'] for r in rows)
    ip = statistics.mean(r['paper']['n_issues'] for r in rows)
    im = statistics.mean(r['mine']['n_issues'] for r in rows)
    res = {'model': MODEL, 'n_docs': len(rows),
           'paper_fn': {'ie_f1': round(mp, 4), 'issues_per_doc': round(ip, 2)},
           'scoped_script_fn': {'ie_f1': round(mm, 4),
                                'issues_per_doc': round(im, 2)},
           'delta_f1': round(mm - mp, 4),
           'delta_issues': round(im - ip, 2),
           'per_doc': rows}
    with open(OUT, 'w', encoding='utf-8') as f:
        json.dump(res, f, ensure_ascii=False, indent=2)

    print(f"\n{'='*78}\n  SAME PROCESS, SAME DOCUMENTS\n{'='*78}")
    print(f"  paper  run_full_dashboard : IE-F1 {mp:.4f}   issues/doc {ip:.2f}")
    print(f"  mine   run_dashboard      : IE-F1 {mm:.4f}   issues/doc {im:.2f}")
    print(f"  delta                     : {mm - mp:+.4f}   "
          f"issues {im - ip:+.2f}")
    if abs(mm - mp) < 0.02:
        print("\n  -> no material difference: the 0.379 vs 0.4485 gap was"
              "\n     run-to-run sampling, not a defect in the scoped script.")
    else:
        print("\n  -> the gap reproduces within one process: a real code"
              "\n     difference between the two functions.")
    print(f"\n  -> {OUT}")


if __name__ == '__main__':
    main()

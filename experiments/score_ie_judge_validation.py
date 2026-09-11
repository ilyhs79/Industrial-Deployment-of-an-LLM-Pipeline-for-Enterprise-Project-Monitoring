"""
Score the blind human check of the issue-equivalence judge.
============================================================
Reads the filled sheet, recovers each row's withheld judge verdict from
the cache by pair_id, and reports agreement, Cohen's kappa, and a Wilson
interval on raw agreement -- the same statistics used for the CCR judge
(92.3%, kappa = 0.90).

The two error directions are reported separately because they act in
opposite directions on the headline number:

  false SAME       judge says same, human says different
                   -> inflates issue recovery
  false DIFFERENT  judge says different, human says same
                   -> understates it

Rows were sampled 50/50 by judge verdict, so these rates are per-stratum
and must not be read as population rates; the reported agreement is
likewise agreement on a stratified sample, not on the pair population.

Usage:
  python experiments/score_ie_judge_validation.py
"""

import sys, os, json, math

if sys.platform == 'win32' and hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
SHEET = os.path.join(ROOT, 'experiments', 'ie_judge_validation_sheet.xlsx')
OUT = os.path.join(ROOT, 'experiments', 'results_ie_judge_validation.json')

import ie_judge as J


def wilson_ci(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (round(max(0.0, c - h), 4), round(min(1.0, c + h), 4))


def kappa(a, b):
    """Cohen's kappa for two binary labellings."""
    n = len(a)
    if n == 0:
        return 0.0
    po = sum(1 for x, y in zip(a, b) if x == y) / n
    pa1, pb1 = sum(a) / n, sum(b) / n
    pe = pa1 * pb1 + (1 - pa1) * (1 - pb1)
    return round((po - pe) / (1 - pe), 4) if pe != 1 else 0.0


def main():
    from openpyxl import load_workbook
    cache = J.load_cache()
    by_prefix = {k[:10]: v for k, v in cache.items()}

    ws = load_workbook(SHEET)['issue_equivalence']
    human, model, rows, skipped, unmatched = [], [], [], 0, 0
    for r in range(2, ws.max_row + 1):
        pid = str(ws.cell(row=r, column=1).value or '').strip()
        v = ws.cell(row=r, column=4).value
        s = str(v).strip().upper() if v is not None else ''
        if s in ('Y', 'YES', 'TRUE'):
            h = True
        elif s in ('N', 'NO', 'FALSE'):
            h = False
        else:
            skipped += 1
            continue
        rec = by_prefix.get(pid)
        if rec is None:
            unmatched += 1
            continue
        human.append(h)
        model.append(bool(rec['same']))
        rows.append({'pair_id': pid, 'gold': rec['gold'], 'pred': rec['pred'],
                     'judge': bool(rec['same']), 'human': h})

    n = len(human)
    agree = sum(1 for a, b in zip(human, model) if a == b)
    lo, hi = wilson_ci(agree, n)
    k = kappa([int(x) for x in human], [int(x) for x in model])

    fs = [x for x in rows if x['judge'] and not x['human']]   # false SAME
    fd = [x for x in rows if not x['judge'] and x['human']]   # false DIFFERENT
    n_js = sum(1 for x in rows if x['judge'])
    n_jd = sum(1 for x in rows if not x['judge'])

    res = {'n_scored': n, 'n_blank': skipped, 'n_unmatched': unmatched,
           'agreement': round(agree / n, 4) if n else 0.0,
           'agreement_raw': f'{agree}/{n}',
           'wilson_ci95': [lo, hi], 'cohens_kappa': k,
           'judged_same_stratum': {
               'n': n_js, 'human_agreed': n_js - len(fs),
               'false_same': len(fs),
               'precision_of_SAME': round((n_js - len(fs)) / n_js, 4) if n_js else 0.0},
           'judged_diff_stratum': {
               'n': n_jd, 'human_agreed': n_jd - len(fd),
               'false_different': len(fd),
               'precision_of_DIFFERENT': round((n_jd - len(fd)) / n_jd, 4) if n_jd else 0.0},
           'disagreements': fs + fd}
    with open(OUT, 'w', encoding='utf-8') as f:
        json.dump(res, f, ensure_ascii=False, indent=2)

    print(f"{'='*70}\n  ISSUE-EQUIVALENCE JUDGE vs HUMAN (blind, stratified)\n{'='*70}")
    print(f"  scored {n} rows ({skipped} blank, {unmatched} unmatched)")
    print(f"  agreement      {agree}/{n} = {agree/n:.1%}   "
          f"95% CI [{lo:.1%}, {hi:.1%}] (Wilson)")
    print(f"  Cohen's kappa  {k}")
    print(f"\n  judge said SAME      ({n_js:>2} rows): human agreed "
          f"{n_js - len(fs):>2}  -> {len(fs)} false SAME (inflates recovery)")
    print(f"  judge said DIFFERENT ({n_jd:>2} rows): human agreed "
          f"{n_jd - len(fd):>2}  -> {len(fd)} false DIFFERENT (understates it)")

    if fs:
        print(f"\n  false SAME examples (judge=same, human=different):")
        for x in fs[:5]:
            print(f"    gold: {x['gold'][:40]}\n    pred: {x['pred'][:40]}\n")
    if fd:
        print(f"  false DIFFERENT examples (judge=different, human=same):")
        for x in fd[:5]:
            print(f"    gold: {x['gold'][:40]}\n    pred: {x['pred'][:40]}\n")
    print(f"  -> {OUT}")


if __name__ == '__main__':
    main()

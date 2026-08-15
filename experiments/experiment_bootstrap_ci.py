"""
Cluster-bootstrap confidence intervals
======================================
All headline numbers are point estimates over 22 documents. This script
attaches 95% CIs by resampling *documents* with replacement (a cluster
bootstrap, since sections/bullets within a document are not independent),
and reports paired differences for the comparisons the paper makes claims
about -- in particular whether routing's 18.7% -> 17.8% contamination change
is distinguishable from zero, which the paper asserts it is not.

No API calls; operates on saved result files.

Usage:
  python experiments/experiment_bootstrap_ci.py
"""

import sys, os, json, random

if sys.platform == 'win32' and hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXP = os.path.join(ROOT, 'experiments')
OUT = os.path.join(EXP, 'results_bootstrap_ci.json')

N_BOOT = 10000
SEED = 20260914
random.seed(SEED)


def ci(vals, lo=2.5, hi=97.5):
    s = sorted(vals)
    n = len(s)
    return (s[int(lo / 100 * n)], s[int(hi / 100 * n)])


def boot_ratio(doc_pairs, n_boot=N_BOOT):
    """doc_pairs: list per document of (numerator, denominator).
    Returns (point, lo, hi) for the micro-averaged ratio."""
    num = sum(a for a, _ in doc_pairs)
    den = sum(b for _, b in doc_pairs)
    point = num / den if den else 0.0
    n = len(doc_pairs)
    samples = []
    for _ in range(n_boot):
        pick = [doc_pairs[random.randrange(n)] for _ in range(n)]
        a = sum(x for x, _ in pick)
        b = sum(y for _, y in pick)
        samples.append(a / b if b else 0.0)
    lo, hi = ci(samples)
    return point, lo, hi, samples


def boot_diff(pairs_a, pairs_b, n_boot=N_BOOT):
    """Paired cluster bootstrap of (rate_a - rate_b) over the same documents."""
    n = len(pairs_a)
    assert n == len(pairs_b)
    samples = []
    for _ in range(n_boot):
        idx = [random.randrange(n) for _ in range(n)]
        na = sum(pairs_a[i][0] for i in idx); da = sum(pairs_a[i][1] for i in idx)
        nb = sum(pairs_b[i][0] for i in idx); db = sum(pairs_b[i][1] for i in idx)
        ra = na / da if da else 0.0
        rb = nb / db if db else 0.0
        samples.append(ra - rb)
    pa = sum(x for x, _ in pairs_a) / max(sum(y for _, y in pairs_a), 1)
    pb = sum(x for x, _ in pairs_b) / max(sum(y for _, y in pairs_b), 1)
    lo, hi = ci(samples)
    crosses_zero = lo <= 0 <= hi
    return pa - pb, lo, hi, crosses_zero


results = {}

# ── 1. Contamination (CCR) ────────────────────────────────────────
cpath = os.path.join(EXP, 'results_contamination.json')
if os.path.exists(cpath):
    c = json.load(open(cpath, encoding='utf-8'))
    docs = c['documents']
    arms = {}
    for arm in ('b1', 'full', 'scoped'):
        arms[arm] = [(sum(r['n_foreign'] for r in d.get(arm, [])),
                      sum(r['n_judged'] for r in d.get(arm, [])))
                     for d in docs]
    print(f"\n{'='*70}\n  Cross-project contamination (CCR), n={len(docs)} documents\n{'='*70}")
    results['ccr'] = {}
    for arm, label in (('b1', 'B1 no routing'), ('full', 'Deployed'),
                       ('scoped', 'Deployed+scope')):
        p, lo, hi, _ = boot_ratio(arms[arm])
        results['ccr'][arm] = {'point': round(p, 4), 'ci95': [round(lo, 4), round(hi, 4)]}
        print(f"  {label:<18} {p:6.1%}   95% CI [{lo:5.1%}, {hi:5.1%}]")

    print(f"\n  Paired differences:")
    results['ccr_diff'] = {}
    for a, b, label in (('b1', 'full', 'B1 - Deployed (routing effect)'),
                        ('full', 'scoped', 'Deployed - Scoped (scoping effect)')):
        d, lo, hi, cz = boot_diff(arms[a], arms[b])
        results['ccr_diff'][f'{a}_minus_{b}'] = {
            'diff': round(d, 4), 'ci95': [round(lo, 4), round(hi, 4)],
            'crosses_zero': cz}
        verdict = "n.s. (CI includes 0)" if cz else "significant"
        print(f"  {label:<34} {d:+6.1%}  CI [{lo:+5.1%}, {hi:+5.1%}]  {verdict}")

# ── 2. PSR (per-document parse success) ───────────────────────────
print(f"\n{'='*70}\n  JSON parse success rate (normal conditions)\n{'='*70}")
results['psr'] = {}
for tag, label in (('gpt_4o_mini_2024_07_18', 'gpt-4o-mini'),
                   ('gpt_41_mini', 'gpt-4.1-mini'),
                   ('gpt_52', 'gpt-5.2')):
    p = os.path.join(EXP, f'results_psr_{tag}.json')
    if not os.path.exists(p):
        continue
    d = json.load(open(p, encoding='utf-8'))
    per = d['per_doc']
    b3 = [(1 if r.get('b3_success') else 0, 1) for r in per]
    ours = [(1 if r.get('full_success') else 0, 1) for r in per]
    pb, lob, hib, _ = boot_ratio(b3)
    po, loo, hio, _ = boot_ratio(ours)
    diff, dlo, dhi, cz = boot_diff(ours, b3)
    results['psr'][label] = {
        'b3': {'point': round(pb, 4), 'ci95': [round(lob, 4), round(hib, 4)]},
        'ours': {'point': round(po, 4), 'ci95': [round(loo, 4), round(hio, 4)]},
        'diff': {'point': round(diff, 4), 'ci95': [round(dlo, 4), round(dhi, 4)],
                 'crosses_zero': cz}}
    verdict = "n.s." if cz else "significant"
    print(f"  {label:<14} B3 {pb:5.1%} CI [{lob:5.1%},{hib:5.1%}]  "
          f"ours {po:6.1%}  diff {diff:+5.1%} CI [{dlo:+5.1%},{dhi:+5.1%}] {verdict}")

# ── 3. IRR (memory strategies) ────────────────────────────────────
print(f"\n{'='*70}\n  Information retention rate (deployed backbone)\n{'='*70}")
ipath = os.path.join(EXP, 'results_irr_tci_gpt_4o_mini_2024_07_18.json')
if os.path.exists(ipath):
    d = json.load(open(ipath, encoding='utf-8'))
    per = d['per_doc']
    bydoc = {}
    for r in per:
        bydoc.setdefault(r['doc'], []).append(r)
    docs = list(bydoc)
    results['irr'] = {}
    for strat, label in (('full_regen', 'B4 full regen'), ('sliding_2', 'B6 window k=2'),
                         ('sliding_4', 'B6 window k=4'), ('smart_merge', 'C3 smart merge'),
                         ('append_only', 'B7 append-only')):
        pairs = []
        for doc in docs:
            rows = [r[strat] for r in bydoc[doc] if strat in r]
            pairs.append((sum(x['irr'] for x in rows), len(rows)))
        p, lo, hi, _ = boot_ratio(pairs)
        results['irr'][strat] = {'point': round(p, 4), 'ci95': [round(lo, 4), round(hi, 4)]}
        print(f"  {label:<18} {p:6.1%}   95% CI [{lo:5.1%}, {hi:5.1%}]")

with open(OUT, 'w', encoding='utf-8') as f:
    json.dump({'n_boot': N_BOOT, 'seed': SEED, **results}, f,
              ensure_ascii=False, indent=2)
print(f"\n  -> {OUT}\n")

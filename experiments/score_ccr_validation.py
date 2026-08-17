"""
Score the completed CCR blind validation sheet
================================================
Reads ccr_validation_sheet.xlsx (filled in by the domain expert) against
ccr_validation_key.json and reports:

  * raw agreement between human and judge on the sample
  * Cohen's kappa
  * corpus-reweighted agreement (foreign bullets were oversampled in the
    sheet relative to their true rate, so the raw sample agreement is not
    the corpus-level agreement)
  * per-stratum agreement (foreign vs own-project), since these answer
    different questions: agreement on "own" bullets bounds false-positive
    contamination flags, agreement on "foreign" bullets bounds false
    negatives
  * a confusion listing of every disagreement

Usage:
  python experiments/score_ccr_validation.py
"""
import sys, os, json, random, collections

if sys.platform == 'win32' and hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXP = os.path.join(ROOT, 'experiments')
SHEET = os.path.join(EXP, 'ccr_validation_sheet.xlsx')
KEY = os.path.join(EXP, 'ccr_validation_key.json')
BULLETS = os.path.join(EXP, 'results_ccr_bullets.json')
OUT = os.path.join(EXP, 'results_ccr_validation.json')

N_BOOT = 10000
random.seed(20260914)

import openpyxl


def norm_proj(s):
    if s is None:
        return None
    s = str(s).strip()
    if not s:
        return None
    if s.upper() in ('불명확', 'UNCLEAR'):
        return 'UNCLEAR'
    return '[' + s.strip('[]') + ']'


def kappa(pairs):
    if not pairs:
        return None
    n = len(pairs)
    po = sum(1 for a, b in pairs if a == b) / n
    ca = collections.Counter(a for a, _ in pairs)
    cb = collections.Counter(b for _, b in pairs)
    labels = set(ca) | set(cb)
    pe = sum((ca[l] / n) * (cb[l] / n) for l in labels)
    return (po - pe) / (1 - pe) if pe != 1 else None


def wilson_ci(x, n, z=1.96):
    """Wilson score interval for a binomial proportion x/n -- the
    appropriate closed-form CI for a single agreement rate, rather than
    a percentile bootstrap over the same binary flags."""
    if not n:
        return (None, None)
    phat = x / n
    denom = 1 + z**2 / n
    center = (phat + z**2 / (2 * n)) / denom
    half = (z * ((phat * (1 - phat) / n + z**2 / (4 * n**2)) ** 0.5)) / denom
    return (center - half, center + half)


def boot_ci(flags, n_boot=N_BOOT):
    if not flags:
        return (None, None)
    n = len(flags)
    s = []
    for _ in range(n_boot):
        s.append(sum(flags[random.randrange(n)] for _ in range(n)) / n)
    s.sort()
    return (s[int(0.025 * n_boot)], s[int(0.975 * n_boot)])


def main():
    if not os.path.exists(SHEET):
        print(f"[ERROR] {SHEET} not found"); sys.exit(1)
    key = json.load(open(KEY, encoding='utf-8'))
    kmap = {r['row']: r for r in key['rows']}
    wb = openpyxl.load_workbook(SHEET, data_only=True)
    ws = wb['CCR_attribution']

    pairs, strata, disagreements, skipped = [], collections.defaultdict(list), [], 0
    # For each row: was the bullet judged foreign (source_project != judge_project)?
    # Now check: does the HUMAN's label agree with the judge's label, and
    # separately, does the human's label agree that it's foreign/own at all
    # (human_project == source_project vs judge said foreign/own).
    human_confirms_foreign = []  # for judge-flagged-foreign rows: does human also say foreign?
    human_confirms_own = []      # for judge-flagged-own rows: does human also say own?

    for row in range(2, ws.max_row + 1):
        idx = ws.cell(row=row, column=1).value
        human = norm_proj(ws.cell(row=row, column=4).value)  # col D
        if idx is None:
            continue
        rec = kmap.get(idx)
        if not rec:
            continue
        if human is None:
            skipped += 1
            continue

        judge = norm_proj(rec['judge_project'])
        source = norm_proj(rec['source_project'])
        stratum = 'foreign' if rec['is_foreign'] else 'own'

        pairs.append((judge, human))
        agree = (judge == human)
        strata[stratum].append(1 if agree else 0)
        if not agree:
            disagreements.append({'row': idx, 'doc': rec['doc'], 'stratum': stratum,
                                  'bullet': rec['bullet'][:150],
                                  'judge': judge, 'human': human, 'true_source': source})

        if stratum == 'foreign':
            human_confirms_foreign.append(1 if human != source and human != 'UNCLEAR' else 0)
        else:
            human_confirms_own.append(1 if human == source else 0)

    flags = [1 if a == b else 0 for a, b in pairs]
    agree = sum(flags) / len(flags) if flags else None
    lo, hi = wilson_ci(sum(flags), len(flags))

    pool = key['pool_totals']
    wsum = pool['foreign'] + pool['own']
    reweighted = None
    if strata.get('foreign') and strata.get('own'):
        reweighted = (
            (pool['foreign'] / wsum) * (sum(strata['foreign']) / len(strata['foreign'])) +
            (pool['own'] / wsum) * (sum(strata['own']) / len(strata['own']))
        )

    out = {
        'n_scored': len(pairs), 'n_blank': skipped,
        'agreement_sample': round(agree, 4) if agree is not None else None,
        'ci95': [round(lo, 4), round(hi, 4)] if lo is not None else None,
        'agreement_corpus_reweighted': round(reweighted, 4) if reweighted else None,
        'cohens_kappa': round(kappa(pairs), 4) if kappa(pairs) is not None else None,
        'per_stratum_label_agreement': {
            k: {'n': len(v), 'agreement': round(sum(v) / len(v), 4)}
            for k, v in strata.items() if v
        },
        'human_confirms_judge_foreign_rate': (
            round(sum(human_confirms_foreign) / len(human_confirms_foreign), 4)
            if human_confirms_foreign else None),
        'human_confirms_judge_own_rate': (
            round(sum(human_confirms_own) / len(human_confirms_own), 4)
            if human_confirms_own else None),
        'disagreements': disagreements,
    }
    json.dump(out, open(OUT, 'w', encoding='utf-8'), ensure_ascii=False, indent=2)

    print(f"\n{'='*66}\n  CCR JUDGE VALIDATION (blind re-attribution)\n{'='*66}")
    print(f"\n  n={out['n_scored']} ({out['n_blank']} blank)")
    if out['agreement_sample'] is not None:
        print(f"    exact-label agreement (sample) : {out['agreement_sample']:.1%}  "
              f"95% CI [{out['ci95'][0]:.1%}, {out['ci95'][1]:.1%}]")
        if out['agreement_corpus_reweighted']:
            print(f"    exact-label agreement (corpus) : "
                  f"{out['agreement_corpus_reweighted']:.1%}  <- report this one")
        print(f"    Cohen's kappa                  : {out['cohens_kappa']}")
    print(f"    per stratum                    : {out['per_stratum_label_agreement']}")
    if out['human_confirms_judge_foreign_rate'] is not None:
        print(f"    human confirms 'foreign' verdict : "
              f"{out['human_confirms_judge_foreign_rate']:.1%} of judge-flagged-foreign bullets")
    if out['human_confirms_judge_own_rate'] is not None:
        print(f"    human confirms 'own' verdict     : "
              f"{out['human_confirms_judge_own_rate']:.1%} of judge-flagged-own bullets")
    print(f"\n  {len(out['disagreements'])} disagreements recorded for error analysis")
    print(f"  -> {OUT}\n")


if __name__ == '__main__':
    main()

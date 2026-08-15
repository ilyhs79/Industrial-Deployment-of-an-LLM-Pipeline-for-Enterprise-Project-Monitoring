"""
Score the completed blind validation sheet
==========================================
Reads gold_validation_sheet.xlsx (filled in by the domain expert) against
gold_validation_key.json and reports, for both annotation tasks:

  * raw agreement on the sample
  * Cohen's kappa (chance-corrected -- raw agreement alone overstates
    quality when one label dominates, as WARNING does here)
  * a bootstrap CI on agreement
  * for Task 2, a corpus-reweighted agreement, because BLOCKED was
    deliberately oversampled in the sheet and the sample rate is therefore
    not the corpus rate
  * a confusion listing of every disagreement, for error analysis

Blank rows are skipped, not scored as disagreement.

Usage:
  python experiments/score_gold_validation.py
"""

import sys, os, json, random, collections

if sys.platform == 'win32' and hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXP = os.path.join(ROOT, 'experiments')
SHEET = os.path.join(EXP, 'gold_validation_sheet.xlsx')
KEY = os.path.join(EXP, 'gold_validation_key.json')
OUT = os.path.join(EXP, 'results_gold_validation.json')

N_BOOT = 10000
random.seed(20260914)

import openpyxl


def norm_proj(s):
    if s is None:
        return None
    s = str(s).strip()
    if not s:
        return None
    return '[' + s.strip('[]') + ']'


def kappa(pairs):
    """Cohen's kappa over (a, b) label pairs."""
    if not pairs:
        return None
    n = len(pairs)
    po = sum(1 for a, b in pairs if a == b) / n
    ca = collections.Counter(a for a, _ in pairs)
    cb = collections.Counter(b for _, b in pairs)
    labels = set(ca) | set(cb)
    pe = sum((ca[l] / n) * (cb[l] / n) for l in labels)
    return (po - pe) / (1 - pe) if pe != 1 else None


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
    wb = openpyxl.load_workbook(SHEET, data_only=True)

    out = {}

    # ── Task 1 ───────────────────────────────────────────────────
    ws = wb['Task1_project']
    k1 = {r['row']: r for r in key['task1']}
    pairs, disagreements, skipped = [], [], 0
    for row in range(2, ws.max_row + 1):
        idx = ws.cell(row=row, column=1).value
        human = norm_proj(ws.cell(row=row, column=7).value)   # col G
        if idx is None or human is None:
            skipped += 1 if idx is not None else 0
            continue
        rec = k1.get(idx)
        if not rec:
            continue
        model = norm_proj(rec['model_label'])
        pairs.append((model, human))
        if model != human:
            disagreements.append({'row': idx, 'doc': rec['doc'],
                                  'summary': rec['summary'],
                                  'model': model, 'human': human})
    flags = [1 if a == b else 0 for a, b in pairs]
    agree = sum(flags) / len(flags) if flags else None
    lo, hi = boot_ci(flags)
    out['task1'] = {'n_scored': len(pairs), 'n_blank': skipped,
                    'agreement': round(agree, 4) if agree is not None else None,
                    'ci95': [round(lo, 4), round(hi, 4)] if lo is not None else None,
                    'cohens_kappa': round(kappa(pairs), 4) if kappa(pairs) is not None else None,
                    'disagreements': disagreements}

    # ── Task 2 ───────────────────────────────────────────────────
    ws = wb['Task2_severity']
    k2 = {r['row']: r for r in key['task2']}
    sev_pairs, isissue_flags, sev_dis = [], [], []
    strata = collections.defaultdict(list)   # model_severity -> agreement flags
    skipped2 = 0
    for row in range(2, ws.max_row + 1):
        idx = ws.cell(row=row, column=1).value
        is_issue = ws.cell(row=row, column=7).value    # col G
        human_sev = ws.cell(row=row, column=8).value   # col H
        if idx is None:
            continue
        rec = k2.get(idx)
        if not rec:
            continue
        if is_issue is not None and str(is_issue).strip():
            isissue_flags.append(1 if str(is_issue).strip().upper().startswith('Y') else 0)
        if human_sev is None or not str(human_sev).strip():
            skipped2 += 1
            continue
        model = rec['model_severity'].upper()
        human = str(human_sev).strip().upper()
        sev_pairs.append((model, human))
        strata[model].append(1 if model == human else 0)
        if model != human:
            sev_dis.append({'row': idx, 'doc': rec['doc'],
                            'summary': rec['summary'],
                            'model': model, 'human': human})
    sflags = [1 if a == b else 0 for a, b in sev_pairs]
    sagree = sum(sflags) / len(sflags) if sflags else None
    slo, shi = boot_ci(sflags)

    # corpus-reweighted agreement (BLOCKED was oversampled in the sheet)
    tot = key['corpus_totals']
    w = {'BLOCKED': tot['task2_blocked'], 'WARNING': tot['task2_warning']}
    wsum = sum(w.values())
    reweighted = None
    if all(strata.get(k) for k in w):
        reweighted = sum((w[k] / wsum) * (sum(strata[k]) / len(strata[k])) for k in w)

    out['task2'] = {
        'n_scored': len(sev_pairs), 'n_blank': skipped2,
        'severity_agreement_sample': round(sagree, 4) if sagree is not None else None,
        'ci95': [round(slo, 4), round(shi, 4)] if slo is not None else None,
        'severity_agreement_corpus_reweighted': round(reweighted, 4) if reweighted else None,
        'cohens_kappa': round(kappa(sev_pairs), 4) if kappa(sev_pairs) is not None else None,
        'per_stratum': {k: {'n': len(v), 'agreement': round(sum(v) / len(v), 4)}
                        for k, v in strata.items() if v},
        'is_issue_rate': round(sum(isissue_flags) / len(isissue_flags), 4) if isissue_flags else None,
        'disagreements': sev_dis,
    }

    json.dump(out, open(OUT, 'w', encoding='utf-8'), ensure_ascii=False, indent=2)

    # ── report ───────────────────────────────────────────────────
    print(f"\n{'='*66}\n  GOLD STANDARD VALIDATION (blind re-annotation)\n{'='*66}")
    t = out['task1']
    print(f"\n  Task 1 -- project mapping   (n={t['n_scored']}, {t['n_blank']} blank)")
    if t['agreement'] is not None:
        print(f"    agreement      : {t['agreement']:.1%}  95% CI "
              f"[{t['ci95'][0]:.1%}, {t['ci95'][1]:.1%}]")
        print(f"    Cohen's kappa  : {t['cohens_kappa']}")
    t = out['task2']
    print(f"\n  Task 2 -- issue severity    (n={t['n_scored']}, {t['n_blank']} blank)")
    if t['severity_agreement_sample'] is not None:
        print(f"    agreement (sample)   : {t['severity_agreement_sample']:.1%}  95% CI "
              f"[{t['ci95'][0]:.1%}, {t['ci95'][1]:.1%}]")
        if t['severity_agreement_corpus_reweighted']:
            print(f"    agreement (corpus)   : {t['severity_agreement_corpus_reweighted']:.1%}"
                  f"   <- report this one; BLOCKED was oversampled")
        print(f"    Cohen's kappa        : {t['cohens_kappa']}")
        print(f"    per stratum          : {t['per_stratum']}")
    if t['is_issue_rate'] is not None:
        print(f"    judged a real issue  : {t['is_issue_rate']:.1%}")

    nd = len(out['task1']['disagreements']) + len(out['task2']['disagreements'])
    print(f"\n  {nd} disagreements recorded for error analysis")
    print(f"  -> {OUT}\n")


if __name__ == '__main__':
    main()

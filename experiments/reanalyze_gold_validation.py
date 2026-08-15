"""
Deeper re-analysis of the blind gold validation
===============================================
The first pass reported raw agreement and Cohen's kappa. Three things it
did not do, each of which changes the reading:

1. Disagreement != gold error. The annotator was given the taxonomy file;
   where its label is the one the taxonomy prescribes and the expert's is
   not, the gold followed its instructions and the divergence is between
   the expert and the written taxonomy. We separate those.

2. Kappa on n=25 with skewed marginals is unstable, so we bootstrap it
   rather than reporting a bare point estimate.

3. Task 2's sample deliberately over-represents BLOCKED, so both the
   confusion matrix and kappa need reweighting to corpus proportions
   before they describe the corpus rather than the sheet.

Usage:
  python experiments/reanalyze_gold_validation.py
"""

import sys, os, json, re, random, collections

if sys.platform == 'win32' and hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXP = os.path.join(ROOT, 'experiments')
SHEET = os.path.join(EXP, 'gold_validation_sheet.xlsx')
KEY = os.path.join(EXP, 'gold_validation_key.json')
EVID = os.path.join(EXP, 'gold_evidence.json')
TAX = os.path.join(ROOT, 'project_hierarchy.md')
OUT = os.path.join(EXP, 'results_gold_validation_deep.json')

random.seed(20260914)
N_BOOT = 10000

import openpyxl


# ── taxonomy: sub-task term -> top-level category ─────────────────
def load_taxonomy():
    mapping = {}
    current = None
    for line in open(TAX, encoding='utf-8'):
        m = re.search(r'\[(.*?)\]', line)
        if m and ('├─' in line or '└─' in line) and '(A-' not in line:
            current = f"[{m.group(1)}]"
            continue
        if current:
            t = line.replace('├─', '').replace('└─', '').replace('│', '').strip()
            t = re.sub(r'^\(.*?\)\s*', '', t).strip()
            t = t.strip('│ ')
            if len(t) >= 2 and not t.startswith('['):
                mapping.setdefault(t, current)
    return mapping


def taxonomy_says(text, mapping):
    """Top-level categories whose sub-task terms appear in the text."""
    hits = set()
    flat = re.sub(r'\s+', '', text or '')
    for term, top in mapping.items():
        ft = re.sub(r'\s+', '', term)
        if len(ft) >= 2 and ft in flat:
            hits.add(top)
    return hits


def kappa_from_pairs(pairs):
    if not pairs:
        return None
    n = len(pairs)
    po = sum(1 for a, b in pairs if a == b) / n
    ca = collections.Counter(a for a, _ in pairs)
    cb = collections.Counter(b for _, b in pairs)
    labels = set(ca) | set(cb)
    pe = sum((ca[l] / n) * (cb[l] / n) for l in labels)
    return (po - pe) / (1 - pe) if pe != 1 else None


def boot_kappa(pairs, n_boot=N_BOOT):
    n = len(pairs)
    vals = []
    for _ in range(n_boot):
        s = [pairs[random.randrange(n)] for _ in range(n)]
        k = kappa_from_pairs(s)
        if k is not None:
            vals.append(k)
    if not vals:
        return None, None
    vals.sort()
    return vals[int(0.025 * len(vals))], vals[int(0.975 * len(vals))]


def main():
    key = json.load(open(KEY, encoding='utf-8'))
    k1 = {r['row']: r for r in key['task1']}
    k2 = {r['row']: r for r in key['task2']}
    ev = json.load(open(EVID, encoding='utf-8')) if os.path.exists(EVID) else {}
    ev1 = {r['row']: r for r in ev.get('task1', [])}
    tax = load_taxonomy()

    wb = openpyxl.load_workbook(SHEET, data_only=True)
    out = {}

    # ── Task 1: classify disagreements ───────────────────────────
    ws = wb['Task1_project']
    pairs, rows = [], []
    for r in range(2, ws.max_row + 1):
        i = ws.cell(row=r, column=1).value
        h = ws.cell(row=r, column=7).value
        if i is None or not h:
            continue
        human = '[' + str(h).strip().strip('[]') + ']'
        rec = k1[i]
        model = rec['model_label']
        pairs.append((model, human))
        if model == human:
            continue
        text = (rec['summary'] or '') + ' ' + ((ev1.get(i) or {}).get('evidence') or '')
        says = taxonomy_says(text, tax)
        if model in says and human not in says:
            kind = 'taxonomy backs MODEL'
        elif human in says and model not in says:
            kind = 'taxonomy backs EXPERT'
        elif says:
            kind = 'taxonomy ambiguous (both/multiple)'
        else:
            kind = 'no taxonomy term found'
        rows.append({'row': i, 'summary': rec['summary'], 'model': model,
                     'human': human, 'verdict': kind})

    kap = kappa_from_pairs(pairs)
    klo, khi = boot_kappa(pairs)
    counts = collections.Counter(r['verdict'] for r in rows)
    agree = sum(1 for a, b in pairs if a == b)
    # gold errors = disagreements NOT backed by taxonomy for the model
    backed = counts['taxonomy backs MODEL']
    adj = (agree + backed) / len(pairs)

    out['task1'] = {
        'n': len(pairs), 'agreement': round(agree / len(pairs), 4),
        'kappa': round(kap, 4), 'kappa_ci95': [round(klo, 4), round(khi, 4)],
        'disagreement_breakdown': dict(counts),
        'agreement_taxonomy_adjusted': round(adj, 4),
        'disagreements': rows,
    }

    print(f"\n{'='*70}\n  TASK 1 -- project mapping (n={len(pairs)})\n{'='*70}")
    print(f"  raw agreement           : {agree/len(pairs):.1%}")
    print(f"  Cohen's kappa           : {kap:.3f}  95% CI [{klo:.3f}, {khi:.3f}]")
    print(f"\n  {len(rows)} disagreements, classified against the taxonomy file:")
    for k, v in counts.most_common():
        print(f"    {k:<36} {v}")
    print(f"\n  agreement counting taxonomy-backed model labels as correct:"
          f" {adj:.1%}")

    # ── Task 2 ───────────────────────────────────────────────────
    ws = wb['Task2_severity']
    sev_pairs, notissue, strata = [], collections.Counter(), collections.defaultdict(list)
    for r in range(2, ws.max_row + 1):
        i = ws.cell(row=r, column=1).value
        yn = str(ws.cell(row=r, column=7).value or '').strip().upper()
        hs = str(ws.cell(row=r, column=8).value or '').strip().upper()
        if i is None:
            continue
        m = k2[i]['model_severity']
        if yn.startswith('N'):
            notissue[m] += 1
            continue
        if not hs:
            continue
        sev_pairs.append((m, hs))
        strata[m].append(1 if m == hs else 0)

    tot = key['corpus_totals']
    w = {'BLOCKED': tot['task2_blocked'], 'WARNING': tot['task2_warning']}
    wsum = sum(w.values())

    kap2 = kappa_from_pairs(sev_pairs)
    k2lo, k2hi = boot_kappa(sev_pairs)

    # corpus-reweighted confusion matrix
    cm = collections.Counter(sev_pairs)
    reweighted = {}
    for m in ('BLOCKED', 'WARNING'):
        n_m = sum(cm[(m, h)] for h in ('BLOCKED', 'WARNING'))
        if not n_m:
            continue
        for h in ('BLOCKED', 'WARNING'):
            reweighted[(m, h)] = (w[m] / wsum) * (cm[(m, h)] / n_m)
    po_w = sum(v for (a, b), v in reweighted.items() if a == b)
    pa = {l: sum(v for (a, _), v in reweighted.items() if a == l) for l in ('BLOCKED', 'WARNING')}
    pb = {l: sum(v for (_, b), v in reweighted.items() if b == l) for l in ('BLOCKED', 'WARNING')}
    pe_w = sum(pa[l] * pb[l] for l in ('BLOCKED', 'WARNING'))
    kap_w = (po_w - pe_w) / (1 - pe_w) if pe_w != 1 else None

    out['task2'] = {
        'n_severity_scored': len(sev_pairs),
        'not_an_issue': dict(notissue),
        'not_an_issue_rate': round(sum(notissue.values()) / 40, 4),
        'kappa_sample': round(kap2, 4),
        'kappa_ci95': [round(k2lo, 4), round(k2hi, 4)],
        'agreement_corpus_reweighted': round(po_w, 4),
        'kappa_corpus_reweighted': round(kap_w, 4) if kap_w is not None else None,
        'per_stratum': {k: {'n': len(v), 'agreement': round(sum(v)/len(v), 4)}
                        for k, v in strata.items()},
    }

    print(f"\n{'='*70}\n  TASK 2 -- issue severity\n{'='*70}")
    print(f"  model called it an issue, expert disagreed : "
          f"{sum(notissue.values())}/40 = {sum(notissue.values())/40:.1%}  {dict(notissue)}")
    print(f"  severity scored (real issues only)        : n={len(sev_pairs)}")
    print(f"  kappa (sample)          : {kap2:.3f}  95% CI [{k2lo:.3f}, {k2hi:.3f}]")
    print(f"  agreement (reweighted)  : {po_w:.1%}")
    print(f"  kappa (reweighted)      : {kap_w:.3f}")
    print(f"  per stratum             : "
          f"{ {k: f'{sum(v)}/{len(v)}' for k, v in strata.items()} }")

    json.dump(out, open(OUT, 'w', encoding='utf-8'), ensure_ascii=False,
              indent=2, default=str)
    print(f"\n  -> {OUT}\n")


if __name__ == '__main__':
    main()

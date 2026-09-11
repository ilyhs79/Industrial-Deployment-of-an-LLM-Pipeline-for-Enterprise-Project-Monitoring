"""
Estimate gold recall from the adjudicated candidate sample.
============================================================
Gold's precision has been validated (items it contains, checked one by
one). This estimates the other half: issues a document contains that gold
never recorded, which no metric computed against gold can see.

The estimator is

    recall = G / (G + f * N)

with G the gold issue count, N the candidates gold did not already cover,
and f the fraction of those candidates that are genuine omissions -- both
a real issue and actually supported by the document. f is what the sheet
measures, on a two-stage sample (documents, then candidates within them).

f is estimated as a ratio weighted by each document's candidate pool,
not as a pooled count, because documents contributed pools of 56 to 134
while each was sampled 20 times -- an unweighted rate would let the
lightly-sampled documents speak for more of the corpus than they should.
(Here the two agree, 24.3% against 24.6%, so the weighting changes
nothing; it is used because that agreement was not knowable in advance.)

The interval is a cluster bootstrap over documents, not a Wilson interval
over candidates. Per-document acceptance ranges from 6% to 40%, so the 118
adjudicated candidates are nowhere near 118 independent draws, and a
binomial interval on them would be too narrow -- [31.3%, 46.0%] against
the [31.5%, 50.9%] resampling documents gives.

Two things this cannot capture, both stated with the result:
  - issues no generating configuration proposed remain invisible, so the
    true omission count is at least this and the reported recall is an
    upper bound;
  - sampling is over documents that produced candidates, so documents
    where generation failed contribute nothing.

Usage:
  python experiments/score_gold_recall.py
"""

import sys, os, json, math, random, statistics, collections

if sys.platform == 'win32' and hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SHEET = os.path.join(ROOT, 'experiments', 'gold_recall_sheet.xlsx')
CAND = os.path.join(ROOT, 'experiments', 'results_gold_recall_candidates.json')
GOLD = os.path.join(ROOT, 'experiments', 'annotation_results.json')
OUT = os.path.join(ROOT, 'experiments', 'results_gold_recall.json')


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def norm(v):
    s = str(v).strip().upper() if v is not None else ''
    if s in ('Y', 'YES', 'TRUE'):
        return 'Y'
    if s in ('N', 'NO', 'FALSE'):
        return 'N'
    return ''


def main():
    from openpyxl import load_workbook
    ws = load_workbook(SHEET)['candidates']

    rows, blank = [], 0
    for r in range(2, ws.max_row + 1):
        doc = ws.cell(row=r, column=1).value
        real = norm(ws.cell(row=r, column=5).value)
        ind = norm(ws.cell(row=r, column=6).value)
        if not real or not ind:
            blank += 1
            continue
        rows.append({'doc': doc, 'real': real, 'in_doc': ind,
                     'omission': real == 'Y' and ind == 'Y'})

    n = len(rows)
    k = sum(1 for x in rows if x['omission'])
    f_pooled = k / n
    f_lo_w, f_hi_w = wilson(k, n)

    cand = json.load(open(CAND, encoding='utf-8'))
    gold = json.load(open(GOLD, encoding='utf-8'))
    docs_with_cand = [d for d in cand['documents'] if d['new_candidates']]
    N = sum(len(d['new_candidates']) for d in docs_with_cand)
    G = sum(len(d.get('task2', [])) for d in gold['documents'])
    # gold on the documents the candidate pool actually covers
    covered = {d['doc'] for d in docs_with_cand}
    G_cov = sum(len(d.get('task2', [])) for d in gold['documents']
                if d['doc'] in covered)

    def recall(fv, g):
        return g / (g + fv * N) if (g + fv * N) else 0.0

    pool = {d['doc']: len(d['new_candidates']) for d in docs_with_cand}
    by_doc = collections.defaultdict(list)
    for x in rows:
        by_doc[x['doc']].append(1 if x['omission'] else 0)
    sampled = list(by_doc)

    def weighted_f(doclist):
        num = sum(pool.get(d, 0) * statistics.mean(by_doc[d]) for d in doclist)
        den = sum(pool.get(d, 0) for d in doclist)
        return num / den if den else 0.0

    f = weighted_f(sampled)
    est = recall(f, G_cov)

    rng = random.Random(20260911)
    boot = sorted(recall(weighted_f([sampled[rng.randrange(len(sampled))]
                                     for _ in sampled]), G_cov)
                  for _ in range(10000))
    r_lo, r_hi = boot[250], boot[9750]
    f_lo, f_hi = f_lo_w, f_hi_w      # kept for reference only

    # the two error modes, reported separately
    not_real = sum(1 for x in rows if x['real'] == 'N')
    not_in_doc = sum(1 for x in rows if x['in_doc'] == 'N')
    hallucinated = sum(1 for x in rows if x['real'] == 'Y' and x['in_doc'] == 'N')

    per_doc = collections.Counter()
    per_doc_n = collections.Counter()
    for x in rows:
        per_doc_n[x['doc']] += 1
        if x['omission']:
            per_doc[x['doc']] += 1

    res = {
        'n_adjudicated': n, 'n_blank': blank,
        'omissions_in_sample': k,
        'acceptance_rate_pool_weighted': round(f, 4),
        'acceptance_rate_pooled': round(f_pooled, 4),
        'acceptance_ci95_wilson_unclustered': [round(f_lo_w, 4), round(f_hi_w, 4)],
        'per_document_acceptance': {d: round(statistics.mean(v), 4)
                                    for d, v in by_doc.items()},
        'candidate_pool': N,
        'gold_issues_total': G,
        'gold_issues_on_covered_docs': G_cov,
        'n_docs_with_candidates': len(docs_with_cand),
        'estimated_missed_issues': round(f * N, 1),
        'gold_recall': round(est, 4),
        'gold_recall_ci95_cluster_bootstrap': [round(r_lo, 4), round(r_hi, 4)],
        'n_docs_sampled': len(sampled),
        'rejected_not_an_issue': not_real,
        'rejected_not_in_document': not_in_doc,
        'real_but_unsupported': hallucinated,
        'per_document': {d: f"{per_doc[d]}/{per_doc_n[d]}" for d in per_doc_n},
    }
    with open(OUT, 'w', encoding='utf-8') as f_:
        json.dump(res, f_, ensure_ascii=False, indent=2)

    print(f"{'='*70}\n  GOLD RECALL\n{'='*70}")
    print(f"  adjudicated            {n} candidates ({blank} blank, excluded)")
    print(f"  genuine omissions      {k}  -> acceptance {f:.1%} "
          f"(pool-weighted; pooled {f_pooled:.1%})")
    print(f"  candidate pool         {N} across "
          f"{len(docs_with_cand)} documents")
    print(f"  gold issues (those docs) {G_cov}   (corpus total {G})")
    print()
    print(f"  estimated missed       {f*N:.0f} issues")
    print(f"  GOLD RECALL            {est:.1%}  "
          f"95% CI [{r_lo:.1%}, {r_hi:.1%}]  "
          f"(cluster bootstrap over {len(sampled)} documents)")
    print(f"    unclustered Wilson would give "
          f"[{recall(f_hi_w, G_cov):.1%}, {recall(f_lo_w, G_cov):.1%}] "
          f"-- too narrow, per-document acceptance spans "
          f"{min(statistics.mean(v) for v in by_doc.values()):.0%}"
          f"-{max(statistics.mean(v) for v in by_doc.values()):.0%}")
    print()
    print(f"  why candidates were rejected")
    print(f"    not a real issue       {not_real}")
    print(f"    not supported by doc   {not_in_doc}  "
          f"(of which real-but-unsupported: {hallucinated})")
    print()
    print(f"  per document (omissions/adjudicated)")
    for d, v in res['per_document'].items():
        print(f"    {d[:46]:<48} {v}")
    print(f"\n  Upper bound: issues no configuration proposed are not counted.")
    print(f"\n  -> {OUT}")


if __name__ == '__main__':
    main()

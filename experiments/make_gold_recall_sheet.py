"""
Blind sheet for estimating gold recall from over-generated candidates.
=======================================================================
generate_gold_recall_candidates.py yields roughly 50 candidates per
document that gold does not already cover -- about 1,100 across the
corpus. Adjudicating all of them would take most of a day, and it is not
necessary: what we need is the fraction that are real issues, which is a
proportion and can be estimated from a sample with an interval.

Sampling is two-stage, and grouped rather than scattered, because the
annotator has to read the source document to decide whether a candidate is
really in it. Scattering 120 candidates across 22 documents would mean 22
readings; sampling documents first and then candidates within them means a
handful. Rows stay grouped by document in the sheet for the same reason.

Nothing in the sheet says which configuration produced a candidate, and
gold items are not shown, so the annotator is not implicitly asked to
agree with a model.

Two columns are collected rather than one:
  real_issue  is this a genuine issue a PMO should attend to?
  in_doc      is it actually supported by this document?
Separating them distinguishes a candidate that is a hallucination from one
that is real but too trivial to track -- different problems with different
implications for what gold missed.

Usage:
  python experiments/make_gold_recall_sheet.py [n_docs] [n_per_doc]
"""

import sys, os, json, random

if sys.platform == 'win32' and hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CAND = os.path.join(ROOT, 'experiments', 'results_gold_recall_candidates.json')
OUT = os.path.join(ROOT, 'experiments', 'gold_recall_sheet.xlsx')
PLAN = os.path.join(ROOT, 'experiments', 'gold_recall_sample_plan.json')

SEED = 20260910
N_DOCS = int(sys.argv[1]) if len(sys.argv) > 1 else 6
N_PER_DOC = int(sys.argv[2]) if len(sys.argv) > 2 else 20


def main():
    with open(CAND, encoding='utf-8') as f:
        data = json.load(f)
    docs = [d for d in data['documents'] if d['new_candidates']]
    if not docs:
        print('[ERROR] no candidates yet')
        return
    print(f"[INFO] {len(docs)} documents with candidates, "
          f"{sum(len(d['new_candidates']) for d in docs)} new candidates")

    rng = random.Random(SEED)
    # sample documents with probability proportional to nothing in
    # particular -- uniform, so every document is equally likely to
    # inform the estimate regardless of how many candidates it produced
    chosen = rng.sample(docs, min(N_DOCS, len(docs)))
    chosen.sort(key=lambda d: d['doc'])

    rows, plan = [], []
    for d in chosen:
        cands = d['new_candidates']
        take = rng.sample(cands, min(N_PER_DOC, len(cands)))
        plan.append({'doc': d['doc'], 'n_new_total': len(cands),
                     'n_sampled': len(take)})
        for c in take:
            rows.append((d['doc'], c))

    try:
        from openpyxl import Workbook
        from openpyxl.styles import Font, Alignment, PatternFill
    except ImportError:
        print('[ERROR] openpyxl not installed: pip install openpyxl')
        return

    wb = Workbook()
    ws = wb.active
    ws.title = 'candidates'
    headers = ['document', 'project', 'severity', 'candidate issue',
               'real_issue (Y/N)', 'in_doc (Y/N)', 'note']
    ws.append(headers)
    for c in range(1, len(headers) + 1):
        cell = ws.cell(row=1, column=c)
        cell.font = Font(bold=True)
        cell.fill = PatternFill('solid', fgColor='DDDDDD')

    shade = False
    last = None
    for doc, c in rows:
        if doc != last:
            shade = not shade
            last = doc
        ws.append([doc, c.get('project', ''), c.get('severity', ''),
                   c.get('summary', ''), '', '', ''])
        if shade:
            for col in range(1, len(headers) + 1):
                ws.cell(row=ws.max_row, column=col).fill = PatternFill(
                    'solid', fgColor='F2F7FB')

    widths = {'A': 40, 'B': 18, 'C': 10, 'D': 46, 'E': 15, 'F': 13, 'G': 26}
    for col, w in widths.items():
        ws.column_dimensions[col].width = w
    for r in range(2, ws.max_row + 1):
        ws.cell(row=r, column=4).alignment = Alignment(wrap_text=True,
                                                        vertical='top')

    inst = wb.create_sheet('instructions')
    for line in [
        ['These are candidate issues that the gold standard does NOT contain.'],
        ['The question is how many of them gold should have contained.'],
        [''],
        ['Rows are grouped by document. Open one document, judge its rows,'],
        ['then move on -- the grouping exists so you read each document once.'],
        [''],
        ['real_issue  Y if a PMO should attend to this: a delay, blocker,'],
        ['            risk, unresolved decision, defect, or resourcing problem.'],
        ['            N if it is completed work, routine progress, or too'],
        ['            trivial to track.'],
        ['in_doc      Y if the document actually supports it. N if it is not'],
        ['            there (the generator invented or over-read it).'],
        [''],
        ['A candidate counts as a gold omission only when BOTH are Y.'],
        ['Leave a row blank if genuinely undecidable; blanks are excluded.'],
        [''],
        ['Candidates were deliberately over-generated, so a low Y rate is'],
        ['expected and is not a problem -- it is the quantity being measured.'],
        ['Nothing here shows which model produced a candidate.'],
    ]:
        inst.append(line)
    inst.column_dimensions['A'].width = 74

    wb.save(OUT)
    with open(PLAN, 'w', encoding='utf-8') as f:
        json.dump({'seed': SEED, 'n_docs': len(chosen),
                   'n_per_doc': N_PER_DOC,
                   'corpus_new_candidates': sum(len(d['new_candidates'])
                                                for d in data['documents']),
                   'sampled': plan}, f, ensure_ascii=False, indent=1)

    print(f"[OK] {len(rows)} rows from {len(chosen)} documents")
    for p in plan:
        print(f"   {p['doc'][:46]:<48} {p['n_sampled']}/{p['n_new_total']}")
    print(f"  -> {OUT}\n  -> {PLAN}")


if __name__ == '__main__':
    main()

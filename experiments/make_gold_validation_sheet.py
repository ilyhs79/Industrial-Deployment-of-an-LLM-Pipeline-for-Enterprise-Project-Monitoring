"""
Build a blind human-validation sheet for the LLM-generated gold standard
=======================================================================
Samples ~100 items and writes a review workbook that does NOT show the
model's label. The expert re-annotates from scratch; agreement is computed
afterwards by score_gold_validation.py against a separate answer key.

Showing the model's answer and asking "do you agree?" invites acquiescence
bias and inflates agreement, so we do not.

Sampling
--------
Task 1 (project mapping): 60 items, allocated across the 7 categories
  proportionally to their frequency but with a floor so rare categories --
  including the residual "and other" bucket implicated in the PMA gap --
  are actually represented.
Task 2 (issue severity): 40 items, deliberately oversampling BLOCKED
  (36 in the corpus vs 281 WARNING) because it is the high-stakes label.
  Oversampling is corrected for at scoring time.

Outputs
-------
  gold_validation_sheet.xlsx  -> give this to the reviewer
  gold_validation_key.json    -> keep; do not show the reviewer
"""

import sys, os, json, random, collections

if sys.platform == 'win32' and hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXP = os.path.join(ROOT, 'experiments')
GOLD = os.path.join(EXP, 'annotation_results.json')
SHEET = os.path.join(EXP, 'gold_validation_sheet.xlsx')
KEY = os.path.join(EXP, 'gold_validation_key.json')

SEED = 20260914
random.seed(SEED)

N_TASK1 = 60
N_TASK2 = 40
N_BLOCKED = 15          # of N_TASK2; rest WARNING
FLOOR_PER_CATEGORY = 5  # minimum Task-1 items per project category

PROJECTS = [
    '[Consumer]', '[Telephony]', '[Enterprise]', '[Automotive]',
    '[Platform]', '[Commerce]', '[Sunset]'
]

import openpyxl
from openpyxl.styles import Font, Alignment, PatternFill
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.datavalidation import DataValidation


def allocate(counts, total, floor):
    """Proportional allocation with a floor, capped by availability."""
    cats = [c for c in counts if counts[c] > 0]
    alloc = {c: min(floor, counts[c]) for c in cats}
    remaining = total - sum(alloc.values())
    if remaining > 0:
        pool = sum(counts[c] for c in cats)
        for c in cats:
            extra = int(round(remaining * counts[c] / pool)) if pool else 0
            alloc[c] = min(counts[c], alloc[c] + extra)
    # trim if we overshot
    while sum(alloc.values()) > total:
        c = max(alloc, key=lambda k: alloc[k])
        alloc[c] -= 1
    return alloc


def main():
    data = json.load(open(GOLD, encoding='utf-8'))
    docs = data['documents']

    # ── collect ──────────────────────────────────────────────────
    t1 = [{'doc': d['doc'], 'item_num': it.get('item_num'),
           'summary': it.get('summary', ''), 'model_label': it.get('project', '')}
          for d in docs for it in d.get('task1', [])
          if it.get('project') in PROJECTS and str(it.get('summary', '')).strip()]
    t2 = [{'doc': d['doc'], 'issue_num': it.get('issue_num'),
           'summary': it.get('summary', ''),
           'model_project': it.get('project', ''),
           'model_severity': str(it.get('severity', '')).upper()}
          for d in docs for it in d.get('task2', [])
          if str(it.get('summary', '')).strip()]

    # ── sample Task 1, stratified by category ────────────────────
    by_cat = collections.defaultdict(list)
    for r in t1:
        by_cat[r['model_label']].append(r)
    counts = {c: len(by_cat[c]) for c in PROJECTS}
    alloc = allocate(counts, N_TASK1, FLOOR_PER_CATEGORY)
    s1 = []
    for c, k in alloc.items():
        s1 += random.sample(by_cat[c], k)

    # ── sample Task 2, oversampling BLOCKED ──────────────────────
    blocked = [r for r in t2 if r['model_severity'] == 'BLOCKED']
    warning = [r for r in t2 if r['model_severity'] == 'WARNING']
    nb = min(N_BLOCKED, len(blocked))
    nw = min(N_TASK2 - nb, len(warning))
    s2 = random.sample(blocked, nb) + random.sample(warning, nw)

    random.shuffle(s1)
    random.shuffle(s2)

    # ── workbook ─────────────────────────────────────────────────
    wb = openpyxl.Workbook()
    hdr = Font(bold=True, color='FFFFFF')
    fill = PatternFill('solid', fgColor='1F497D')
    wrap = Alignment(vertical='top', wrap_text=True)

    # Instructions
    ws = wb.active
    ws.title = 'Instructions'
    lines = [
        ('Gold standard validation — blind re-annotation', True),
        ('', False),
        ('You will re-label items yourself. The model\'s label is deliberately', False),
        ('not shown: seeing it would bias agreement upward.', False),
        ('', False),
        ('The "source evidence" column is recovered by text search, NOT by the', False),
        ('model, and it can be wrong. Treat it as a pointer, not as truth:', False),
        ('  high   — snippet almost certainly contains the item', False),
        ('  medium — probably right; skim the surrounding text', False),
        ('  low / anchored — verify before trusting', False),
        ('"char pos" is the approximate character offset in raw/<document>, so', False),
        ('you can jump there in an editor to read the full context.', False),
        ('', False),
        ('Task 1 tab — assign each item to ONE top-level project category.', False),
        ('  Use the dropdown. Choose [불명확] if it genuinely cannot be placed.', False),
        ('', False),
        ('Task 2 tab — for each issue, judge two things:', False),
        ('  is_issue : is this actually a PMO issue at all? (Y/N)', False),
        ('  severity : BLOCKED (PMO must intervene / externally blocked / fully', False),
        ('             stalled) vs WARNING (team-resolvable delay or latent risk).', False),
        ('', False),
        ('Note: BLOCKED cases are intentionally over-represented here relative to', False),
        ('the corpus; this is corrected for when agreement is computed.', False),
        ('', False),
        (f'Items: {len(s1)} (Task 1) + {len(s2)} (Task 2). Estimated 2-3 hours.', False),
        ('Leave a row blank if you cannot judge it; blanks are excluded, not', False),
        ('counted as disagreement.', False),
    ]
    for i, (text, bold) in enumerate(lines, start=1):
        c = ws.cell(row=i, column=1, value=text)
        if bold:
            c.font = Font(bold=True, size=13)
    ws.column_dimensions['A'].width = 95

    # Evidence recovered by locate_gold_evidence.py, keyed by sheet row
    ev_path = os.path.join(EXP, 'gold_evidence.json')
    ev1, ev2 = {}, {}
    if os.path.exists(ev_path):
        ev = json.load(open(ev_path, encoding='utf-8'))
        ev1 = {r['row']: r for r in ev.get('task1', [])}
        ev2 = {r['row']: r for r in ev.get('task2', [])}

    def confidence(rec):
        if not rec or not rec.get('evidence'):
            return 'NOT FOUND - search source manually'
        m = rec.get('method') or ''
        if m.startswith('anchor'):
            return f"low (anchored on '{m.split(':', 1)[1]}')"
        s = rec.get('score', 0)
        return ('high' if s >= 0.75 else 'medium' if s >= 0.6 else 'low') + f" ({s:.2f})"

    # Task 1
    w1 = wb.create_sheet('Task1_project')
    cols1 = ['#', 'document', 'char pos', 'item summary',
             'source evidence (verify!)', 'match confidence',
             'YOUR project label', 'notes']
    for j, h in enumerate(cols1, 1):
        c = w1.cell(row=1, column=j, value=h)
        c.font, c.fill = hdr, fill
    for i, r in enumerate(s1, start=2):
        rec = ev1.get(i - 1)
        w1.cell(row=i, column=1, value=i - 1)
        w1.cell(row=i, column=2, value=r['doc']).alignment = wrap
        w1.cell(row=i, column=3, value=(rec or {}).get('char_pos'))
        w1.cell(row=i, column=4, value=r['summary']).alignment = wrap
        w1.cell(row=i, column=5, value=(rec or {}).get('evidence')).alignment = wrap
        w1.cell(row=i, column=6, value=confidence(rec)).alignment = wrap
    opts = '"' + ','.join([p.strip('[]') for p in PROJECTS] + ['불명확']) + '"'
    dv = DataValidation(type='list', formula1=opts, allow_blank=True)
    w1.add_data_validation(dv)
    dv.add(f'G2:G{len(s1)+1}')
    for col, wdt in zip('ABCDEFGH', [5, 34, 9, 20, 78, 22, 24, 26]):
        w1.column_dimensions[col].width = wdt
    w1.freeze_panes = 'E2'

    # Task 2
    w2 = wb.create_sheet('Task2_severity')
    cols2 = ['#', 'document', 'char pos', 'issue summary',
             'source evidence (verify!)', 'match confidence',
             'YOUR is_issue (Y/N)', 'YOUR severity', 'notes']
    for j, h in enumerate(cols2, 1):
        c = w2.cell(row=1, column=j, value=h)
        c.font, c.fill = hdr, fill
    for i, r in enumerate(s2, start=2):
        rec = ev2.get(i - 1)
        w2.cell(row=i, column=1, value=i - 1)
        w2.cell(row=i, column=2, value=r['doc']).alignment = wrap
        w2.cell(row=i, column=3, value=(rec or {}).get('char_pos'))
        w2.cell(row=i, column=4, value=r['summary']).alignment = wrap
        w2.cell(row=i, column=5, value=(rec or {}).get('evidence')).alignment = wrap
        w2.cell(row=i, column=6, value=confidence(rec)).alignment = wrap
    dv_yn = DataValidation(type='list', formula1='"Y,N"', allow_blank=True)
    dv_sev = DataValidation(type='list', formula1='"BLOCKED,WARNING"', allow_blank=True)
    w2.add_data_validation(dv_yn); dv_yn.add(f'G2:G{len(s2)+1}')
    w2.add_data_validation(dv_sev); dv_sev.add(f'H2:H{len(s2)+1}')
    for col, wdt in zip('ABCDEFGHI', [5, 34, 9, 34, 78, 22, 18, 16, 26]):
        w2.column_dimensions[col].width = wdt
    w2.freeze_panes = 'E2'

    wb.save(SHEET)

    # ── answer key (not for the reviewer) ────────────────────────
    key = {
        'seed': SEED,
        'corpus_totals': {
            'task1_items': len(t1), 'task2_issues': len(t2),
            'task2_blocked': len(blocked), 'task2_warning': len(warning),
        },
        'sampling': {'task1_alloc': alloc, 'task2_blocked': nb, 'task2_warning': nw},
        'task1': [{'row': i + 1, **r} for i, r in enumerate(s1)],
        'task2': [{'row': i + 1, **r} for i, r in enumerate(s2)],
    }
    json.dump(key, open(KEY, 'w', encoding='utf-8'), ensure_ascii=False, indent=2)

    print(f"  Task 1 sampled : {len(s1)}  allocation {alloc}")
    print(f"  Task 2 sampled : {len(s2)}  ({nb} BLOCKED / {nw} WARNING"
          f" from corpus {len(blocked)}/{len(warning)})")
    print(f"\n  reviewer sheet -> {SHEET}")
    print(f"  answer key     -> {KEY}   (do not show the reviewer)")


if __name__ == '__main__':
    main()

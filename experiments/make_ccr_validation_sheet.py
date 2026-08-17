"""
Build a blind human-validation sheet for the CCR judge
========================================================
Samples bullets from results_ccr_bullets.json (built by
experiment_ccr_bullets_full.py) and writes a review workbook that shows
ONLY the bullet's own text and the taxonomy -- exactly what the blind
judge (gpt-5.2) was given, nothing more. The reviewer assigns a project
from scratch; neither the bullet's true source section nor the judge's
attribution is shown, avoiding acquiescence bias just as
make_gold_validation_sheet.py does for Task 1/2.

Sampling oversamples judge-flagged FOREIGN (contaminated) bullets, since
those are the high-stakes claim behind the paper's CCR numbers, the same
way Task 2 oversampled BLOCKED severity. OWN-project bullets are also
sampled so the check covers false negatives (judge says own-project when
it should say foreign) as well as false positives.

Outputs
-------
  ccr_validation_sheet.xlsx  -> give this to the reviewer
  ccr_validation_key.json    -> keep; do not show the reviewer

Usage:
  python experiments/make_ccr_validation_sheet.py
"""
import sys, os, json, random, collections

if sys.platform == 'win32' and hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXP = os.path.join(ROOT, 'experiments')
BULLETS = os.path.join(EXP, 'results_ccr_bullets.json')
SHEET = os.path.join(EXP, 'ccr_validation_sheet.xlsx')
KEY = os.path.join(EXP, 'ccr_validation_key.json')

SEED = 20260914
random.seed(SEED)

N_FOREIGN = 40
N_OWN = 40

PROJECTS = [
    '[Line A]', '[Line B]', '[Line C]', '[Line D]',
    '[Line E]', '[Shared and Other]', '[Discontinued]'
]

import openpyxl
from openpyxl.styles import Font, Alignment, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation


def main():
    if not os.path.exists(BULLETS):
        print(f"[ERROR] {BULLETS} not found -- run "
              f"experiment_ccr_bullets_full.py first")
        sys.exit(1)
    data = json.load(open(BULLETS, encoding='utf-8'))
    rows = data['rows']

    foreign = [r for r in rows if r['is_foreign']]
    own = [r for r in rows if not r['is_foreign'] and not r['is_unclear']]

    nf = min(N_FOREIGN, len(foreign))
    no = min(N_OWN, len(own))
    sample = random.sample(foreign, nf) + random.sample(own, no)
    random.shuffle(sample)

    print(f"  Pool: {len(foreign)} foreign, {len(own)} own-project bullets")
    print(f"  Sampled: {nf} foreign + {no} own-project = {nf + no} total")

    # ── workbook ─────────────────────────────────────────────────
    wb = openpyxl.Workbook()
    hdr = Font(bold=True, color='FFFFFF')
    fill = PatternFill('solid', fgColor='1F497D')
    wrap = Alignment(vertical='top', wrap_text=True)

    ws = wb.active
    ws.title = 'Instructions'
    lines = [
        ('CCR judge validation — blind re-attribution', True),
        ('', False),
        ('Each row is one content bullet, already extracted from a', False),
        ('generated project section. You are NOT told which section it', False),
        ('came from, and the judge model\'s attribution is not shown --', False),
        ('this is deliberate, exactly matching what the automated judge', False),
        ('itself saw when it made its call, so your answer and its answer', False),
        ('are directly comparable.', False),
        ('', False),
        ('For each bullet, decide which ONE top-level project category it', False),
        ('belongs to, based only on the bullet\'s own content. Use the', False),
        ('dropdown. Choose 불명확 (UNCLEAR) if it genuinely cannot be placed', False),
        ('(e.g. generic organisational notes with no project-specific', False),
        ('content).', False),
        ('', False),
        (f'Items: {nf + no} ({nf} flagged foreign by the judge, {no} flagged', False),
        ('own-project by the judge -- you are not told which is which).', False),
        ('Foreign items are oversampled because they are the high-stakes', False),
        ('case; this is corrected for when agreement is computed.', False),
        ('', False),
        ('Estimated 1-1.5 hours. Leave a row blank if you cannot judge it;', False),
        ('blanks are excluded, not counted as disagreement.', False),
    ]
    for i, (text, bold) in enumerate(lines, start=1):
        c = ws.cell(row=i, column=1, value=text)
        if bold:
            c.font = Font(bold=True, size=13)
    ws.column_dimensions['A'].width = 95

    w1 = wb.create_sheet('CCR_attribution')
    cols = ['#', 'document', 'bullet content', 'YOUR project label', 'notes']
    for j, h in enumerate(cols, 1):
        c = w1.cell(row=1, column=j, value=h)
        c.font, c.fill = hdr, fill
    for i, r in enumerate(sample, start=2):
        w1.cell(row=i, column=1, value=i - 1)
        w1.cell(row=i, column=2, value=r['doc']).alignment = wrap
        w1.cell(row=i, column=3, value=r['bullet']).alignment = wrap
    opts = '"' + ','.join([p.strip('[]') for p in PROJECTS] + ['불명확']) + '"'
    dv = DataValidation(type='list', formula1=opts, allow_blank=True)
    w1.add_data_validation(dv)
    dv.add(f'D2:D{len(sample)+1}')
    for col, wdt in zip('ABCDE', [5, 34, 80, 24, 26]):
        w1.column_dimensions[col].width = wdt
    w1.freeze_panes = 'C2'

    wb.save(SHEET)

    key = {
        'seed': SEED,
        'pool_totals': {'foreign': len(foreign), 'own': len(own)},
        'sampling': {'n_foreign': nf, 'n_own': no},
        'rows': [{'row': i + 1, **r} for i, r in enumerate(sample)],
    }
    json.dump(key, open(KEY, 'w', encoding='utf-8'), ensure_ascii=False, indent=2)

    print(f"\n  reviewer sheet -> {SHEET}")
    print(f"  answer key     -> {KEY}   (do not show the reviewer)")


if __name__ == '__main__':
    main()

"""
Blind human-validation sheet for the issue-equivalence judge.
==============================================================
Same design as the CCR judge sheet that returned kappa = 0.90: the sheet
withholds the judge's verdict, so the annotator forms an independent
opinion rather than agreeing or disagreeing with a label.

Sampling is stratified by the judge's own verdict -- half the rows are
pairs it called SAME, half DIFFERENT -- because the two error directions
have different consequences. A false SAME inflates issue recovery (the
risk the smoke test flagged, where a vague prediction like "direction
unclear" was matched to a specific gold issue); a false DIFFERENT
understates it. An unstratified sample would be dominated by whichever
verdict is more common and would measure the majority class only.

Row order is shuffled so the strata are not visually separable, and the
pair id is a hash, so nothing in the sheet reveals the verdict.

Fill in the `same` column with Y or N (leave blank if genuinely
undecidable -- blanks are excluded, not counted as disagreement), then run
score_ie_judge_validation.py.

Usage:
  python experiments/make_ie_judge_sheet.py [n_per_stratum]
"""

import sys, os, random

if sys.platform == 'win32' and hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, 'experiments', 'ie_judge_validation_sheet.xlsx')

import ie_judge as J

SEED = 20260909
N_PER_STRATUM = int(sys.argv[1]) if len(sys.argv) > 1 else 40


def main():
    cache = J.load_cache()
    if not cache:
        print("[ERROR] judge cache empty -- run score_ie_judged.py first")
        return

    same = [(k, v) for k, v in cache.items() if v.get('same')]
    diff = [(k, v) for k, v in cache.items() if not v.get('same')]
    print(f"[INFO] cache: {len(cache)} pairs "
          f"({len(same)} SAME, {len(diff)} DIFFERENT)")

    rng = random.Random(SEED)
    n = min(N_PER_STRATUM, len(same), len(diff))
    if n < N_PER_STRATUM:
        print(f"[WARN] only {n} per stratum available")
    rows = rng.sample(same, n) + rng.sample(diff, n)
    rng.shuffle(rows)

    try:
        from openpyxl import Workbook
        from openpyxl.styles import Font, Alignment, PatternFill
    except ImportError:
        print("[ERROR] openpyxl not installed: pip install openpyxl")
        return

    wb = Workbook()
    ws = wb.active
    ws.title = 'issue_equivalence'
    headers = ['pair_id', 'description A', 'description B', 'same (Y/N)', 'note']
    ws.append(headers)
    for c in range(1, len(headers) + 1):
        cell = ws.cell(row=1, column=c)
        cell.font = Font(bold=True)
        cell.fill = PatternFill('solid', fgColor='DDDDDD')

    for k, v in rows:
        # A/B order randomised per row so gold is not always on one side
        a, b = (v['gold'], v['pred']) if rng.random() < 0.5 else (v['pred'], v['gold'])
        ws.append([k[:10], a, b, '', ''])

    ws.column_dimensions['A'].width = 12
    ws.column_dimensions['B'].width = 52
    ws.column_dimensions['C'].width = 52
    ws.column_dimensions['D'].width = 12
    ws.column_dimensions['E'].width = 30
    for r in range(2, ws.max_row + 1):
        for c in (2, 3):
            ws.cell(row=r, column=c).alignment = Alignment(wrap_text=True,
                                                           vertical='top')

    inst = wb.create_sheet('instructions')
    for line in [
        ['Task: do the two descriptions refer to the SAME underlying issue?'],
        [''],
        ['Put Y or N in the "same (Y/N)" column for every row.'],
        ['Leave blank only if the pair is genuinely undecidable; blanks are'],
        ['excluded from scoring rather than counted as disagreement.'],
        [''],
        ['SAME     the same problem, blocker or risk about the same thing.'],
        ['         Different wording or level of detail still counts as SAME.'],
        ['DIFFERENT distinct problems, even for related systems, the same team,'],
        ['         or the same period. A general statement and a specific problem'],
        ['         are DIFFERENT unless the general one is clearly about that'],
        ['         specific problem.'],
        [''],
        ['The rows are in random order and the model\'s own verdict is not shown.'],
        ['Please decide each row on its own before moving on.'],
    ]:
        inst.append(line)
    inst.column_dimensions['A'].width = 78

    wb.save(OUT)
    print(f"[OK] {len(rows)} rows ({n} judged-SAME, {n} judged-DIFFERENT), "
          f"verdicts withheld")
    print(f"  -> {OUT}")


if __name__ == '__main__':
    main()

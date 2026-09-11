"""
Blind sheet for auditing what context scoping removes.
=======================================================
Scoping cuts CCR from 17.8% to 3.6% and halves section density, 9.1
bullets to 4.4. IE-F1 detects no difference, but that is a null measured
against a reference we estimate holds 38% of the corpus's issues, so it
cannot settle whether the removed half was contamination or content. The
paper currently says as much and stops there.

The question does not need a new gold standard, only someone reading the
difference. This builds that: for each (document, project) section, the
bullets the full arm produced that the scoped arm did not, put to an
expert who judges whether each was worth keeping.

Two design points decide whether the answer means anything.

  Removal is judged, not string-matched. A bullet rewritten in different
  words is not a removal, and exact matching would call it one. The
  equivalence judge (Appendix B, 96.2% agreement) decides.

  The sheet withholds the CCR judge's foreign/own-project label. That
  label is the analysis, not the input: if the removed bullets the expert
  calls important are mostly own-project ones, scoping is cutting content;
  if the bullets it calls unimportant are mostly foreign, scoping is doing
  what it was meant to. Showing the label would let it drive the answer.

Fill in `worth_keeping` with Y or N, then run score_scoping_audit.py.

Usage:
  python experiments/make_scoping_audit_sheet.py [n_rows]
"""

import sys, os, json, re, random, collections

if sys.platform == 'win32' and hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
BULLETS = os.path.join(ROOT, 'experiments', 'results_ccr_bullets.json')
OUT = os.path.join(ROOT, 'experiments', 'scoping_audit_sheet.xlsx')
KEY = os.path.join(ROOT, 'experiments', 'scoping_audit_key.json')

import ie_judge as J

SEED = 20260911
N_ROWS = int(sys.argv[1]) if len(sys.argv) > 1 else 100


def clean(b):
    """Strip the leading project tag the generator prefixes to each bullet."""
    return re.sub(r'^\s*\[[^\]]*\]\s*-\s*', '', b or '').strip()


def main():
    with open(BULLETS, encoding='utf-8') as f:
        rows = json.load(f)['rows']

    by_section = collections.defaultdict(lambda: {'full': [], 'scoped': []})
    for r in rows:
        arm = r.get('arm')
        if arm in ('full', 'scoped'):
            by_section[(r['doc'], r['source_project'])][arm].append(r)

    cache = J.load_cache()
    removed = []
    kept_equivalent = 0
    for (doc, proj), arms in sorted(by_section.items()):
        scoped_txt = [clean(x['bullet']) for x in arms['scoped']]
        scoped_set = set(scoped_txt)
        for fr in arms['full']:
            ft = clean(fr['bullet'])
            if ft in scoped_set:
                kept_equivalent += 1
                continue
            if scoped_txt:
                v = J.judge_pairs([(ft, st) for st in scoped_txt],
                                  cache=cache, verbose=False)
                if any(v):
                    kept_equivalent += 1
                    continue
            removed.append({'doc': doc, 'project': proj, 'bullet': ft,
                            'is_foreign': bool(fr.get('is_foreign')),
                            'is_unclear': bool(fr.get('is_unclear'))})
    J.save_cache(cache)

    n_full = sum(len(a['full']) for a in by_section.values())
    n_foreign = sum(1 for r in removed if r['is_foreign'])
    print(f"[INFO] full-arm bullets {n_full}, kept under scoping "
          f"{kept_equivalent}, removed {len(removed)}")
    print(f"[INFO] of the removed, {n_foreign} were CCR-judged foreign "
          f"({n_foreign/len(removed):.0%}) -- withheld from the sheet")

    rng = random.Random(SEED)
    sample = rng.sample(removed, min(N_ROWS, len(removed)))
    sample.sort(key=lambda r: (r['doc'], r['project']))

    try:
        from openpyxl import Workbook
        from openpyxl.styles import Font, Alignment, PatternFill
    except ImportError:
        print('[ERROR] openpyxl not installed')
        return

    wb = Workbook()
    ws = wb.active
    ws.title = 'removed_bullets'
    headers = ['row_id', 'document', 'section (project)', 'removed bullet',
               'worth_keeping (Y/N)', 'note']
    ws.append(headers)
    for c in range(1, len(headers) + 1):
        cell = ws.cell(row=1, column=c)
        cell.font = Font(bold=True)
        cell.fill = PatternFill('solid', fgColor='DDDDDD')

    key, shade, last = {}, False, None
    for i, r in enumerate(sample, 1):
        rid = f'R{i:03d}'
        key[rid] = r
        if r['doc'] != last:
            shade, last = not shade, r['doc']
        ws.append([rid, r['doc'], r['project'], r['bullet'], '', ''])
        if shade:
            for c in range(1, len(headers) + 1):
                ws.cell(row=ws.max_row, column=c).fill = PatternFill(
                    'solid', fgColor='F2F7FB')

    for col, w in {'A': 9, 'B': 40, 'C': 20, 'D': 54, 'E': 17, 'F': 26}.items():
        ws.column_dimensions[col].width = w
    for r_ in range(2, ws.max_row + 1):
        ws.cell(row=r_, column=4).alignment = Alignment(wrap_text=True,
                                                         vertical='top')

    inst = wb.create_sheet('instructions')
    for line in [
        ['Each row is a bullet the full pipeline wrote into a project section'],
        ['that the scoped pipeline did not produce for that same section.'],
        [''],
        ['Question: was this bullet worth keeping in THIS project section?'],
        [''],
        ['Y  it belongs here and a PMO reading this section would want it:'],
        ['   a real update, decision, risk or issue for this project.'],
        ['N  it does not belong here: it is about a different project, or it'],
        ['   is filler, duplication, or too trivial to record.'],
        [''],
        ['Judge each bullet on the section it was filed under, shown in the'],
        ['"section (project)" column. Open the source document only if you'],
        ['need context; most rows should be decidable from the text.'],
        [''],
        ['Leave a row blank if genuinely undecidable; blanks are excluded.'],
        [''],
        ['Nothing here shows whether the contamination judge considered a'],
        ['bullet misattributed. That comparison is the point of the exercise,'],
        ['so please decide each row on its own.'],
    ]:
        inst.append(line)
    inst.column_dimensions['A'].width = 72

    wb.save(OUT)
    with open(KEY, 'w', encoding='utf-8') as f:
        json.dump({'seed': SEED, 'n_removed_total': len(removed),
                   'n_full_bullets': n_full,
                   'n_kept_equivalent': kept_equivalent,
                   'rows': key}, f, ensure_ascii=False, indent=1)
    print(f"[OK] {len(sample)} rows -> {OUT}\n     key -> {KEY}")


if __name__ == '__main__':
    main()

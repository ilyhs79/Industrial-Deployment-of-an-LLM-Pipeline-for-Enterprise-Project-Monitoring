"""
Agreement of the independent human reference (annotators A and B).
====================================================================
Reads human_reference/returned/labels.json (extracted from the returned
workbooks) and doc_key.json, and the gpt-5.2 reference from
annotation_results.json (task2).

For each pair of label sets (A-B, A-gold, B-gold) and each document, items
are matched one-to-one with the same equivalence judge used for IE-F1
(ie_judge.judge_pairs, gpt-5.2, cached). As in IE-F1, only items with the
same top-level project are candidates. Severity is not required for a
match and is compared separately on matched pairs (Cohen's kappa).

Reported per pair of label sets:
  matched, n_x, n_y, agreement = 2*matched / (n_x + n_y)  (Dice / F1),
  share of x matched, share of y matched, severity agreement and kappa,
  and a document-level cluster-bootstrap interval for the F1 agreement.
Output: human_reference/results_human_agreement.json and
human_reference/adjudication.xlsx (one sheet per document: matched pairs,
A-only, B-only, with gpt-5.2 match flags).

Usage: python experiments/score_human_reference.py
"""
import sys, os, json, random
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
if sys.platform == 'win32' and hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
import ie_judge as J
from scipy.optimize import linear_sum_assignment

HR = os.path.join(HERE, 'human_reference')
labels = json.load(open(os.path.join(HR, 'returned', 'labels.json'), encoding='utf8'))
key = json.load(open(os.path.join(HR, 'doc_key.json'), encoding='utf8'))
ann = json.load(open(os.path.join(HERE, 'annotation_results.json'), encoding='utf8'))
gold_by_file = {d['doc']: d.get('task2', []) for d in ann['documents']}
DOCS = sorted(labels['A'])


def norm_items(items, src):
    out = []
    for it in items:
        if src == 'gold':
            out.append({'project': it.get('project'), 'summary': it.get('summary'),
                        'severity': it.get('severity')})
        else:
            out.append({'project': it['proj'], 'summary': it['summary'],
                        'severity': it['sev'], 'evidence': it.get('evidence'),
                        'memo': it.get('memo')})
    return out


def sets_for(doc):
    f = key[doc]['file']
    return {'A': norm_items(labels['A'][doc], 'h'),
            'B': norm_items(labels['B'][doc], 'h'),
            'gold': norm_items(gold_by_file.get(f, []), 'gold')}


def match(x, y, cache):
    cand = [(i, j) for i, a in enumerate(x) for j, b in enumerate(y)
            if J._norm(a['project']) == J._norm(b['project'])]
    if not cand:
        return []
    v = J.judge_pairs([(x[i]['summary'], y[j]['summary']) for i, j in cand],
                      cache=cache, verbose=False)
    L = 1e6
    cost = [[L] * len(y) for _ in x]
    for (i, j), s in zip(cand, v):
        if s:
            cost[i][j] = 0.0
    r, c = linear_sum_assignment(cost)
    return [(int(i), int(j)) for i, j in zip(r, c) if cost[i][j] < L]


def kappa(pairs):
    n = len(pairs)
    if not n:
        return None
    po = sum(a == b for a, b in pairs) / n
    cats = ('BLOCKED', 'WARNING')
    pe = sum((sum(a == k for a, _ in pairs) / n) * (sum(b == k for _, b in pairs) / n)
             for k in cats)
    return round((po - pe) / (1 - pe), 3) if pe < 1 else None


def main():
    cache = J.load_cache()
    per = {}
    matches = {}
    for d in DOCS:
        S = sets_for(d)
        per[d] = {k: len(v) for k, v in S.items()}
        for a, b in (('A', 'B'), ('A', 'gold'), ('B', 'gold')):
            m = match(S[a], S[b], cache)
            matches[(d, a, b)] = m
            per[d][f'{a}-{b}'] = len(m)
        J.save_cache(cache)
        print(d, per[d])

    res = {'per_document': per, 'pairs': {}}
    rng = random.Random(0)
    for a, b in (('A', 'B'), ('A', 'gold'), ('B', 'gold')):
        def f1(ds):
            m = sum(per[d][f'{a}-{b}'] for d in ds)
            n = sum(per[d][a] + per[d][b] for d in ds)
            return 2 * m / n if n else 0.0
        bs = sorted(f1([rng.choice(DOCS) for _ in DOCS]) for _ in range(10000))
        sev = []
        for d in DOCS:
            S = sets_for(d)
            sev += [(S[a][i]['severity'], S[b][j]['severity'])
                    for i, j in matches[(d, a, b)]]
        m = sum(per[d][f'{a}-{b}'] for d in DOCS)
        na = sum(per[d][a] for d in DOCS)
        nb = sum(per[d][b] for d in DOCS)
        res['pairs'][f'{a}-{b}'] = {
            'matched': m, f'n_{a}': na, f'n_{b}': nb,
            'agreement_f1': round(f1(DOCS), 3),
            'ci95_doc_bootstrap': [round(bs[249], 3), round(bs[9749], 3)],
            f'share_{a}_matched': round(m / na, 3) if na else None,
            f'share_{b}_matched': round(m / nb, 3) if nb else None,
            'severity_agree': round(sum(x == y for x, y in sev) / len(sev), 3) if sev else None,
            'severity_kappa': kappa(sev)}
    json.dump(res, open(os.path.join(HR, 'results_human_agreement.json'), 'w',
                        encoding='utf8'), ensure_ascii=False, indent=1)
    print(json.dumps(res['pairs'], ensure_ascii=False, indent=1))
    write_sheet(matches)


def write_sheet(matches):
    import openpyxl
    from openpyxl.styles import Alignment, Font
    wb = openpyxl.Workbook()
    ws0 = wb.active
    ws0.title = '안내'
    for r, line in enumerate([
        '조정 시트: 두 평가자의 항목을 판정 모델로 짝지은 결과입니다.',
        '구분 = 일치(두 사람 모두 적음) / A만 / B만.',
        '"최종 포함" 칸에 Y 또는 N, 심각도가 다르면 "최종 심각도"를 적어 주세요.',
        'gpt-5.2 참조 일치 여부는 참고용입니다. 결정할 때는 보지 않는 편이 좋습니다(오른쪽 열 숨김 가능).',
    ], 1):
        ws0.cell(r, 1, line)
    hdr = ['구분', '과제(A)', '요약(A)', '심각도(A)', '근거(A)', '과제(B)', '요약(B)',
           '심각도(B)', '근거(B)', '최종 포함(Y/N)', '최종 심각도', '조정 메모', 'gpt-5.2 참조와 일치']
    for d in DOCS:
        S = sets_for(d)
        ws = wb.create_sheet(d)
        ws.append(hdr)
        for c in ws[1]:
            c.font = Font(bold=True)
        mAB = matches[(d, 'A', 'B')]
        gA = {i for i, _ in matches[(d, 'A', 'gold')]}
        gB = {i for i, _ in matches[(d, 'B', 'gold')]}
        usedA = {i for i, _ in mAB}
        usedB = {j for _, j in mAB}

        def cols(it):
            return [it['project'], it['summary'], it['severity'], it.get('evidence')] if it else [None] * 4
        for i, j in mAB:
            ws.append(['일치'] + cols(S['A'][i]) + cols(S['B'][j]) + [None, None, None,
                      'Y' if (i in gA or j in gB) else 'N'])
        for i, it in enumerate(S['A']):
            if i not in usedA:
                ws.append(['A만'] + cols(it) + cols(None) + [None, None, None,
                          'Y' if i in gA else 'N'])
        for j, it in enumerate(S['B']):
            if j not in usedB:
                ws.append(['B만'] + cols(None) + cols(it) + [None, None, None,
                          'Y' if j in gB else 'N'])
        for col, w in zip('ABCDEFGHIJKLM', (8, 16, 34, 10, 40, 16, 34, 10, 40, 12, 12, 24, 14)):
            ws.column_dimensions[col].width = w
        for row in ws.iter_rows(min_row=2):
            for c in row:
                c.alignment = Alignment(wrap_text=True, vertical='top')
    wb.save(os.path.join(HR, 'adjudication.xlsx'))
    print('wrote adjudication.xlsx')


if __name__ == '__main__':
    main()

"""
Locate source evidence for sampled gold items (deterministic, no LLM)
====================================================================
Gold items carry only a <=10-character summary and a sequential item_num
that encodes no position, so a human reviewer cannot find the underlying
text. This script recovers a source snippet for each sampled item by
character-bigram search, with no model in the loop, so every snippet is
auditable and reproducible.

Method
------
Summaries are terse Korean/Latin abbreviations ("RLC예약검토", "A2A접근"),
so exact substring search mostly fails. Instead:
  1. reduce the summary to its character bigrams
  2. index every bigram position in the source document
  3. slide a window over candidate positions and pick the one covering the
     most distinct summary bigrams
  4. score = covered bigrams / total bigrams  (a containment score)
  5. expand the winning window to line boundaries for readability

Items scoring below MIN_SCORE are reported as not located, so they can be
handled separately rather than silently given a wrong snippet.

Usage:
  python experiments/locate_gold_evidence.py
"""

import sys, os, json, re, collections

if sys.platform == 'win32' and hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXP = os.path.join(ROOT, 'experiments')
RAW = os.path.join(ROOT, 'backend', 'raw')
KEY = os.path.join(EXP, 'gold_validation_key.json')
OUT = os.path.join(EXP, 'gold_evidence.json')

WINDOW = 260        # chars; candidate span width
SNIPPET_PAD = 120   # chars of context to show either side of the hit
MIN_SCORE = 0.45    # containment below this counts as not located


def bigrams(s):
    s = re.sub(r'\s+', '', s)
    return [s[i:i + 2] for i in range(len(s) - 1)] or ([s] if s else [])


def build_index(text):
    idx = collections.defaultdict(list)
    compact = re.sub(r'\s+', ' ', text)
    for i in range(len(compact) - 1):
        idx[compact[i:i + 2]].append(i)
    return compact, idx


def locate(summary, compact, idx):
    """Return (score, start, end) of the best-covering window."""
    bg = set(bigrams(summary))
    if not bg:
        return 0.0, None, None
    hits = []
    for b in bg:
        for p in idx.get(b, []):
            hits.append((p, b))
    if not hits:
        return 0.0, None, None
    hits.sort()
    best = (0, None, None)
    left = 0
    seen = collections.Counter()
    distinct = 0
    for right in range(len(hits)):
        p, b = hits[right]
        if seen[b] == 0:
            distinct += 1
        seen[b] += 1
        while hits[right][0] - hits[left][0] > WINDOW:
            pb = hits[left][1]
            seen[pb] -= 1
            if seen[pb] == 0:
                distinct -= 1
            left += 1
        if distinct > best[0]:
            best = (distinct, hits[left][0], hits[right][0])
    score = best[0] / len(bg)
    return score, best[1], best[2]


def rare_token_fallback(summary, compact):
    """When bigram coverage fails, anchor on the summary's most distinctive
    token -- the one occurring least often in the document. Numbers and
    Latin acronyms ('247억', 'EOS', 'TiDC') are highly discriminative."""
    toks = re.findall(r'[A-Za-z]{2,}|\d[\d,.]*\s*[가-힣]?|[가-힣]{2,}', summary)
    cands = []
    for t in toks:
        t = t.strip()
        if len(t) < 2:
            continue
        c = compact.count(t)
        if c:
            cands.append((c, -len(t), t))
    if not cands:
        return None, None
    cands.sort()
    _, _, tok = cands[0]
    pos = compact.find(tok)
    return tok, pos


def snippet(compact, start, end):
    a = max(0, start - SNIPPET_PAD)
    b = min(len(compact), end + SNIPPET_PAD)
    s = compact[a:b].strip()
    return ('...' if a > 0 else '') + s + ('...' if b < len(compact) else '')


def main():
    key = json.load(open(KEY, encoding='utf-8'))
    docs = {}
    results = {'task1': [], 'task2': []}
    scores = []

    for task in ('task1', 'task2'):
        for r in key[task]:
            dn = r['doc']
            if dn not in docs:
                p = os.path.join(RAW, dn)
                if not os.path.exists(p):
                    docs[dn] = (None, None)
                else:
                    with open(p, encoding='utf-8') as f:
                        docs[dn] = build_index(f.read())
            compact, idx = docs[dn]
            if compact is None:
                results[task].append({**r, 'score': 0.0, 'evidence': None,
                                      'char_pos': None})
                continue
            sc, st, en = locate(r['summary'], compact, idx)
            scores.append(sc)
            ev = snippet(compact, st, en) if st is not None and sc >= MIN_SCORE else None
            method = 'bigram' if ev else None
            pos = st if ev else None
            if ev is None:
                tok, tpos = rare_token_fallback(r['summary'], compact)
                if tok is not None:
                    ev = snippet(compact, tpos, tpos + len(tok))
                    method, pos = f'anchor:{tok}', tpos
            results[task].append({**r, 'score': round(sc, 3),
                                  'evidence': ev, 'method': method,
                                  'char_pos': pos})

    json.dump(results, open(OUT, 'w', encoding='utf-8'), ensure_ascii=False, indent=2)

    n = len(scores)
    located = sum(1 for s in scores if s >= MIN_SCORE)
    print(f"\n{'='*66}\n  Deterministic evidence location\n{'='*66}")
    print(f"  items            : {n}")
    print(f"  located (>= {MIN_SCORE}) : {located}  ({located/n:.1%})")
    for th in (0.9, 0.75, 0.6, 0.45, 0.3):
        c = sum(1 for s in scores if s >= th)
        print(f"    score >= {th:<5} : {c:>3}  ({c/n:5.1%})")

    print(f"\n  Examples:")
    shown = 0
    for r in results['task1']:
        if r['evidence'] and shown < 3:
            print(f"    [{r['score']:.2f}] {r['summary']!r}")
            print(f"          -> {r['evidence'][:150]}")
            shown += 1
    miss = [r for r in results['task1'] + results['task2'] if not r['evidence']]
    if miss:
        print(f"\n  Not located ({len(miss)}), e.g.: "
              f"{[m['summary'] for m in miss[:8]]}")
    print(f"\n  -> {OUT}\n")


if __name__ == '__main__':
    main()

"""
Memory strategies compared over the same chronological replay.
================================================================
IRR compares the memory strategies over ONE re-ingestion cycle, and two of
its baselines are policies whose retention is fixed by construction (B4
drops all history, B6 truncates it). Only C3 was replayed over all 22
documents. A reviewer asked for the strategies to be compared over the
same chronological replay, with a credible history-aware regeneration
baseline, and for duplication and cost to be reported next to retention.

Strategies, all fed the SAME Stage-2 extraction and routing per document:
  C3   smart merge (production): the call sees the target week's existing
       content and returns that week, other weeks are kept unchanged.
  B4h  history-aware full rewrite: the call sees the WHOLE archive plus the
       new source and returns the whole updated archive. This is the usual
       "rewrite the memory" design, and its retention is not fixed by
       construction.
  B7   append-only: the call sees no history and returns a section for the
       new source, which is appended to the archive.

After the replay, for every weekly section ever written, we check whether
the bullets it had when first written are still in the final archive
under that week (literal match, then the equivalence judge for the rest).
We also report duplicated bullets, duplicated week headers, archive size,
calls whose output could not be used, and total tokens.

Not measured: whether updates are correct (new facts absorbed, resolved
issues closed, contradictions removed). That needs a person.

Usage:
  python experiments/experiment_memory_replay.py [--runs 3] [--limit N]
"""
import sys, os, json, re, time, argparse, statistics

if sys.platform == 'win32' and hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import experiment_multicycle_accumulation as MC   # loads .env, backend path
import ie_judge as J
import _graph_guard as G       # see _graph_guard.py (production defect)
from wiki_manager import manage_wiki, robust_parse_json, get_korean_week_label
from llm_client import generate_text

OUT_PATH = os.path.join(HERE, 'results_memory_replay.json')
STRATS = ('C3', 'B4h', 'B7')
BULLET = re.compile(r'^\s*[-*+]\s+(.*\S)\s*$', re.M)
HDR = re.compile(r'^\s*#+\s*\*?\*?\s*(20\d{2}년\s+\d{1,2}월\s+\d{1,2}주차)')

with open(os.path.join(MC.ROOT, 'project_hierarchy.md'), encoding='utf-8') as f:
    HIERARCHY = f.read()


def bullets(md):
    return [b.strip() for b in BULLET.findall(md or '') if b.strip()]


def blocks(md):
    """List of (week_header, content), keeping duplicate headers."""
    out, cur, buf = [], None, []
    for line in (md or '').split('\n'):
        m = HDR.match(line)
        if m:
            if cur:
                out.append((cur, '\n'.join(buf).strip()))
            cur, buf = '#### ' + m.group(1), []
        elif cur is not None:
            buf.append(line)
    if cur:
        out.append((cur, '\n'.join(buf).strip()))
    return out


def week_bullets(md):
    d = {}
    for h, c in blocks(md):
        d.setdefault(h, []).extend(bullets(c))
    return d


def doc_date(fname):
    """YYYY-MM-DD from the file name, as run_bulk_ingest.js derives
    lastModified in production."""
    m = re.search(r'(20\d{2})(\d{2})(\d{2})', fname)
    return f'{m.group(1)}-{m.group(2)}-{m.group(3)}' if m else None


def src(fname, text):
    return [{'title': fname, 'text': text, 'lastModified': doc_date(fname)}]


# ── strategies ──────────────────────────────────────────────────────
def call_c3(fname, text, proj, ctx, archive):
    path = f"wiki/{proj}/{proj}_history.md"
    r = manage_wiki(new_sources=src(fname, text),
                    wiki_state={path: archive}, target_project=proj,
                    generate_history_only=True, extracted_context=ctx)
    if isinstance(r, str) and r.lstrip().startswith('Error'):
        raise RuntimeError(f'C3 call failed: {r[:150]}')
    p = json.loads(r)
    toks = sum((u.get('total_tokens') or 0) for u in p.get('_usage', []))
    new = p.get('files_to_update', [{}])[0].get('content', '')
    return (new if new.strip() else archive), toks, False


def call_b7(fname, text, proj, ctx, archive):
    path = f"wiki/{proj}/{proj}_history.md"
    r = manage_wiki(new_sources=src(fname, text),
                    wiki_state={path: ''}, target_project=proj,
                    generate_history_only=True, extracted_context=ctx)
    if isinstance(r, str) and r.lstrip().startswith('Error'):
        raise RuntimeError(f'B7 call failed: {r[:150]}')
    p = json.loads(r)
    toks = sum((u.get('total_tokens') or 0) for u in p.get('_usage', []))
    fresh = p.get('files_to_update', [{}])[0].get('content', '')
    if not fresh.strip():
        return archive, toks, False
    return (archive + '\n\n' + fresh).strip(), toks, False


B4H_SYSTEM = (
    "당신은 IT 서비스 회사의 PMO 지식 아카이브 및 이력 작성자입니다.\n"
    "분류명 '{proj}'의 주간 진행 이력 아카이브 전체를 관리하는 것이 당신의 임무입니다.\n\n"
    "### 규칙 (CRITICAL)\n"
    "- [기존 이력 아카이브] 전체와 [신규 소스] 1개가 주어집니다.\n"
    "- 신규 소스의 내용 중 '{proj}'에 해당하는 내용만 추출하여, 매핑 대상 주차 헤더 "
    "`#### YYYY년 M월 W주차` 아래에 작성하십시오. 해당 주차가 이미 있으면 기존 내용과 "
    "중복되지 않게 자연스럽게 병합하십시오.\n"
    "- 기존 아카이브의 다른 주차 내용은 정보 손실 없이 모두 유지하십시오. 신규 소스가 "
    "다른 주차의 사실을 갱신하는 경우에만 해당 부분을 수정하십시오.\n"
    "- 각 하위 영역명을 볼드체 불릿으로 쓰고, 그 아래 핵심 내용만 1~3개의 간결한 불릿으로 "
    "요약하십시오. 수치, 일정, 주요 의사결정은 남기십시오.\n"
    "- '{proj}'와 무관한 타 과제 내용은 배제하십시오. 새로운 미래 주차 헤더를 만들지 마십시오.\n"
    "- 주차는 최신 주차가 위에 오도록 정렬하십시오.\n\n"
    "### 결과 형식 (STRICT JSON)\n"
    "{{\"content\": \"갱신된 아카이브 전체 마크다운 (모든 주차 포함)\"}}"
)


def call_b4h(fname, text, proj, ctx, archive):
    if len(text) > 40000:
        text = text[:40000] + "\n... [Content truncated due to length limits]"
    wk = get_korean_week_label(doc_date(fname))
    user = (f"### [Project Hierarchy]\n{HIERARCHY}\n\n"
            f"### [기존 이력 아카이브]\n{archive or '(없음)'}\n\n"
            f"### [신규 소스] {fname} (매핑 대상 주차: {wk})\n{text}\n\n"
            "결과는 반드시 다른 설명 없이 오직 JSON만 반환하세요.")
    raw, meta = generate_text(B4H_SYSTEM.format(proj=proj), user, temperature=0.1,
                              max_tokens=8192, return_meta=True)
    toks = meta.get('total_tokens') or 0
    if isinstance(raw, str) and raw.startswith('Error'):
        raise RuntimeError(f'B4h call failed: {raw[:150]}')
    try:
        new = robust_parse_json(raw).get('content', '')
    except Exception:
        new = ''
    truncated = (meta.get('completion_tokens') or 0) >= 8100
    if not str(new).strip():
        # unusable output: keep the previous archive, as production would
        return archive, toks, True
    return new, toks, truncated


CALLS = {'C3': call_c3, 'B4h': call_b4h, 'B7': call_b7}


# ── one replay ──────────────────────────────────────────────────────
def replay(docs, log):
    arch = {s: {p: '' for p in MC.PROJECTS} for s in STRATS}
    first = {s: {p: {} for p in MC.PROJECTS} for s in STRATS}
    toks = {s: 0 for s in STRATS}
    fails = {s: 0 for s in STRATS}
    calls = {s: 0 for s in STRATS}
    for i, fname in enumerate(docs, 1):
        path = os.path.join(MC.RAW_DIR, fname)
        if not os.path.exists(path):
            continue
        with open(path, encoding='utf-8') as f:
            text = f.read()
        ex = manage_wiki(new_sources=src(fname, text),
                         wiki_state={}, extract_info_only=True)
        if isinstance(ex, str) and ex.lstrip().startswith('Error'):
            raise RuntimeError(f'extraction failed on {fname}: {ex[:150]}')
        try:
            extracted = json.loads(ex).get('extracted_data', {})
        except Exception:
            log(f'  [WARN] {fname[:40]}: extraction unparseable')
            continue
        for proj, ctx in extracted.items():
            if proj not in MC.PROJECTS:
                continue
            for s in STRATS:
                before = week_bullets(arch[s][proj])
                new, t, bad = CALLS[s](fname, text, proj, ctx, arch[s][proj])
                calls[s] += 1
                toks[s] += t
                fails[s] += int(bad)
                after_blocks = blocks(new)
                seen = set(before)
                for h, c in after_blocks:
                    if h not in seen and h not in first[s][proj]:
                        first[s][proj][h] = bullets(c)
                arch[s][proj] = new
        log(f'  [{i:02d}/{len(docs)}] {fname[:44]}  tokens ' +
            ' '.join(f'{s}={toks[s]:,}' for s in STRATS))
    return arch, first, toks, fails, calls


def score(arch, first, cache):
    wk_total = b_total = b_lit = b_jud = 0
    dup_b = all_b = dup_h = chars = 0
    for proj, weeks in first.items():
        fin = week_bullets(arch[proj])
        chars += len(arch[proj])
        hs = [h for h, _ in blocks(arch[proj])]
        dup_h += len(hs) - len(set(hs))
        allb = [b for v in fin.values() for b in v]
        all_b += len(allb)
        dup_b += len(allb) - len(set(allb))
        for wk, orig in weeks.items():
            wk_total += 1
            cur = fin.get(wk, [])
            cur_set = set(cur)
            b_total += len(orig)
            unmatched = []
            for ob in orig:
                if ob in cur_set:
                    b_lit += 1
                    b_jud += 1
                else:
                    unmatched.append(ob)
            if unmatched and cur:
                prs = [(ob, cb) for ob in unmatched for cb in cur]
                v = J.judge_pairs(prs, cache=cache, verbose=False)
                k = 0
                for ob in unmatched:
                    if any(v[k + j] for j in range(len(cur))):
                        b_jud += 1
                    k += len(cur)
    r = lambda a, b: round(a / b, 4) if b else 0.0
    return {'weeks_written': wk_total, 'bullets_first_written': b_total,
            'bullet_literal': r(b_lit, b_total), 'bullet_judged': r(b_jud, b_total),
            'final_bullets': all_b, 'duplicate_bullet_share': r(dup_b, all_b),
            'duplicate_week_headers': dup_h, 'archive_chars': chars}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', type=int, default=3)
    ap.add_argument('--limit', type=int, default=None)
    ap.add_argument('--out', default=OUT_PATH)
    a = ap.parse_args()
    os.environ['LLM_MODEL_NAME'] = MC.MODEL
    docs = MC.load_docs_chronological()
    if a.limit:
        docs = docs[:a.limit]

    state = {'meta': {'model': MC.MODEL, 'judge': J.JUDGE_MODEL,
                      'n_docs': len(docs), 'strategies': STRATS}, 'runs': []}
    if os.path.exists(a.out):
        with open(a.out, encoding='utf-8') as f:
            state = json.load(f)
    cache = J.load_cache()
    t0 = time.time()
    log = lambda m: print(f'{m}  ({(time.time()-t0)/60:.1f}m)', flush=True)

    while len(state['runs']) < a.runs:
        log(f'=== replay {len(state["runs"])+1}/{a.runs}')
        arch, first, toks, fails, calls = replay(docs, log)
        run = {}
        for s in STRATS:
            sc = score(arch[s], first[s], cache)
            sc.update({'total_tokens': toks[s], 'calls': calls[s],
                       'unusable_or_truncated': fails[s]})
            run[s] = sc
        J.save_cache(cache)
        state['runs'].append(run)
        with open(a.out, 'w', encoding='utf-8') as f:
            json.dump(state, f, ensure_ascii=False, indent=1)
        print(json.dumps(run, ensure_ascii=False, indent=1), flush=True)

    agg = {}
    for s in STRATS:
        agg[s] = {}
        for k in ('bullet_literal', 'bullet_judged', 'duplicate_bullet_share',
                  'duplicate_week_headers', 'archive_chars', 'total_tokens',
                  'unusable_or_truncated'):
            v = [r[s][k] for r in state['runs']]
            agg[s][k] = {'mean': round(statistics.mean(v), 4),
                         'sd': round(statistics.stdev(v), 4) if len(v) > 1 else 0.0,
                         'per_run': v}
    state['aggregate'] = agg
    state['graph_guard'] = dict(G.STATS)
    with open(a.out, 'w', encoding='utf-8') as f:
        json.dump(state, f, ensure_ascii=False, indent=1)
    print(json.dumps(agg, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()

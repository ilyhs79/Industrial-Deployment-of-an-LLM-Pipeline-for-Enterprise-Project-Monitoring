"""
Regenerate CCR data with full per-bullet records (for human validation).
============================================================================
experiment_contamination.py's score_sections() only persists aggregate
counts plus up to 3 truncated "foreign_examples" per section -- enough for
the headline CCR numbers, not enough to sample a proper blind human
validation set (needs full bullet text, the true source project, and the
judge's attribution for EVERY bullet, including non-contaminated ones).

This re-runs generation (full + scoped arms only -- b1 is not the arm
Table 1 reports) and judging exactly as experiment_contamination.py does,
but records one row per bullet instead of aggregating it away.

Usage:
  python experiments/experiment_ccr_bullets_full.py
"""
import sys, os, json

if sys.platform == 'win32' and hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
BACKEND = os.path.join(ROOT, 'backend')
RAW_DIR = os.path.join(BACKEND, 'raw')
EVAL_LIST = os.path.join(ROOT, 'experiments', 'eval_doc_list.txt')
OUT_PATH = os.path.join(ROOT, 'experiments', 'results_ccr_bullets.json')
sys.path.insert(0, BACKEND)

from dotenv import load_dotenv
load_dotenv(os.path.join(BACKEND, '.env'))

import experiment_contamination as C


def score_with_full_records(sections, doc, arm):
    """Like C.score_sections but keeps every bullet, not just aggregates."""
    rows = []
    for proj, md in sections.items():
        bullets = C.extract_bullets(md)
        if not bullets:
            continue
        attributed = C.judge_bullets(bullets)
        if not attributed:
            continue
        for bullet, judge_label in zip(bullets, attributed):
            rows.append({
                'doc': doc,
                'arm': arm,
                'source_project': proj,
                'bullet': bullet,
                'judge_project': judge_label,
                'is_unclear': C.norm(judge_label) == C.norm('UNCLEAR'),
                'is_foreign': (C.norm(judge_label) != C.norm('UNCLEAR')
                               and C.norm(judge_label) != C.norm(proj)),
            })
    return rows


def main():
    os.environ['LLM_MODEL_NAME'] = C.GEN_MODEL
    with open(EVAL_LIST, encoding='utf-8') as f:
        names = [l.strip() for l in f if l.strip()]

    if os.path.exists(OUT_PATH):
        with open(OUT_PATH, encoding='utf-8') as f:
            state = json.load(f)
        print(f"[RESUME] {len(state['rows'])} bullet rows already recorded, "
              f"{len(state.get('done_docs', []))} docs done")
    else:
        state = {'meta': {'gen_model': C.GEN_MODEL, 'judge_model': C.JUDGE_MODEL},
                 'rows': [], 'done_docs': []}
    done = set(state.get('done_docs', []))

    print(f"  Generation backbone : {C.GEN_MODEL}")
    print(f"  Blind judge         : {C.JUDGE_MODEL}")
    print(f"  Documents           : {len(names)} (full + scoped arms)\n")

    for i, fname in enumerate(names, 1):
        if fname in done:
            print(f"  [{i:02d}/{len(names)}] SKIP {fname[:46]}")
            continue
        path = os.path.join(RAW_DIR, fname)
        if not os.path.exists(path):
            continue
        with open(path, encoding='utf-8') as f:
            text = f.read()

        print(f"  [{i:02d}/{len(names)}] {fname[:46]}")
        try:
            rows_full = score_with_full_records(C.gen_full(fname, text), fname, 'full')
            rows_scoped = score_with_full_records(C.gen_full_scoped(fname, text), fname, 'scoped')
        except Exception as e:
            print(f"        [ERROR] {e}")
            continue

        state['rows'].extend(rows_full)
        state['rows'].extend(rows_scoped)
        state['done_docs'].append(fname)
        n_foreign = sum(1 for r in rows_full + rows_scoped if r['is_foreign'])
        print(f"        {len(rows_full)} full-arm bullets, {len(rows_scoped)} "
              f"scoped-arm bullets, {n_foreign} foreign this doc")

        with open(OUT_PATH, 'w', encoding='utf-8') as f:
            json.dump(state, f, ensure_ascii=False, indent=2)

    n_foreign_total = sum(1 for r in state['rows'] if r['is_foreign'])
    n_own_total = sum(1 for r in state['rows']
                      if not r['is_foreign'] and not r['is_unclear'])
    print(f"\n[DONE] {len(state['rows'])} total bullet rows "
          f"({n_foreign_total} foreign, {n_own_total} own-project, "
          f"{len(state['rows']) - n_foreign_total - n_own_total} unclear)")
    print(f"  -> {OUT_PATH}")


if __name__ == '__main__':
    main()

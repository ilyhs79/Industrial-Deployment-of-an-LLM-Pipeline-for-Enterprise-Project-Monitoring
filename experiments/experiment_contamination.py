"""
Cross-Project Contamination Rate (CCR)
======================================
Directly measures what C4 (two-stage decomposition) claims to prevent:
content belonging to project Q appearing inside the section generated for
project P.

Protocol
--------
1. For each evaluation document, generate per-project history under two systems:
     Full : Stage 2 global extraction -> Stage 3 receives only E[P_i]  (C4 on)
     B1   : Stage 3 receives the full raw document                     (C4 off)
2. Split each generated section into bullets.
3. A judge model attributes each bullet to a top-level taxonomy project
   **blind** -- it is never told which section the bullet came from, so it
   cannot anchor on the section label.
4. CCR = (# bullets attributed to a project other than the section's own)
         / (# bullets the judge could attribute at all)

Bullets the judge marks UNCLEAR are excluded from the denominator and
reported separately, so CCR is not inflated by unattributable filler.

Generation backbone: the deployed model (gpt-4o-mini).
Judge: gpt-5.2 (stronger than the generation backbone, and never the same
call that produced the text).

Usage:
  python experiments/experiment_contamination.py
"""

import sys, os, json, re, time

if sys.platform == 'win32' and hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')

ROOT    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BACKEND = os.path.join(ROOT, 'backend')
RAW_DIR = os.path.join(BACKEND, 'raw')
EVAL_LIST = os.path.join(ROOT, 'experiments', 'eval_doc_list.txt')
OUT_PATH  = os.path.join(ROOT, 'experiments', 'results_contamination.json')
sys.path.insert(0, BACKEND)

from dotenv import load_dotenv
load_dotenv(os.path.join(BACKEND, '.env'))

from wiki_manager import manage_wiki, robust_parse_json
from llm_client import generate_text

with open(os.path.join(ROOT, 'project_hierarchy.md'), encoding='utf-8') as f:
    HIERARCHY = f.read()

PROJECTS = [
    '[Consumer]', '[Telephony]', '[Enterprise]', '[Automotive]',
    '[Platform]', '[Commerce]', '[Sunset]'
]

GEN_MODEL   = os.environ.get('CCR_GEN_MODEL', 'gpt-4o-mini-2024-07-18')
JUDGE_MODEL = os.environ.get('CCR_JUDGE_MODEL', 'gpt-5.2')

MIN_BULLET_LEN = 15


# ── Generation ────────────────────────────────────────────────────
def gen_full(doc_title, doc_text):
    """Full system: Stage 2 extraction, then Stage 3 per detected project
    receiving only that project's compressed context."""
    res = manage_wiki(new_sources=[{'title': doc_title, 'text': doc_text}],
                      wiki_state={}, extract_info_only=True)
    try:
        extracted = json.loads(res).get('extracted_data', {})
    except Exception:
        return {}

    out = {}
    for proj, ctx in extracted.items():
        if proj not in PROJECTS:
            continue
        r = manage_wiki(new_sources=[{'title': doc_title, 'text': doc_text}],
                        wiki_state={}, target_project=proj,
                        generate_history_only=True, extracted_context=ctx)
        try:
            content = json.loads(r).get('files_to_update', [{}])[0].get('content', '')
        except Exception:
            content = ''
        if content.strip():
            out[proj] = content
    return out


def gen_full_scoped(doc_title, doc_text):
    """Full system + genuine context scoping: Stage 3 receives ONLY E[P_i].

    This is what the paper's C4 description assumed. In the deployed code the
    extracted_context parameter is passed by the orchestration layer but
    ignored by the history stage, so Stage 3 has always seen the whole
    document; `scope_to_extracted` opts into the intended behaviour.
    """
    res = manage_wiki(new_sources=[{'title': doc_title, 'text': doc_text}],
                      wiki_state={}, extract_info_only=True)
    try:
        extracted = json.loads(res).get('extracted_data', {})
    except Exception:
        return {}

    out = {}
    for proj, ctx in extracted.items():
        if proj not in PROJECTS or not str(ctx).strip():
            continue
        r = manage_wiki(new_sources=[{'title': doc_title, 'text': doc_text}],
                        wiki_state={}, target_project=proj,
                        generate_history_only=True, extracted_context=ctx,
                        scope_to_extracted=True)
        try:
            content = json.loads(r).get('files_to_update', [{}])[0].get('content', '')
        except Exception:
            content = ''
        if content.strip():
            out[proj] = content
    return out


def gen_b1(doc_title, doc_text):
    """B1: no routing -- every project gets a call, each seeing the full document."""
    out = {}
    for proj in PROJECTS:
        r = manage_wiki(new_sources=[{'title': doc_title, 'text': doc_text}],
                        wiki_state={}, target_project=proj,
                        generate_history_only=True)
        try:
            content = json.loads(r).get('files_to_update', [{}])[0].get('content', '')
        except Exception:
            content = ''
        if content.strip():
            out[proj] = content
    return out


# ── Bullet extraction ─────────────────────────────────────────────
def extract_bullets(md):
    bullets = []
    for line in md.split('\n'):
        s = line.strip()
        if s.startswith('-') or s.startswith('*') or s.startswith('•'):
            clean = re.sub(r'^[-*•]\s*', '', s).strip()
            clean = re.sub(r'\*\*', '', clean).strip()
            if len(clean) >= MIN_BULLET_LEN:
                bullets.append(clean)
    return bullets


# ── Blind judge ───────────────────────────────────────────────────
JUDGE_SYSTEM = """You are a PMO analyst. You will be shown numbered content items
extracted from weekly project status reports, and a project taxonomy.

For EACH item, decide which single top-level project category it belongs to,
based only on the item's own content.

Use exactly one of the bracketed top-level names from the taxonomy, or the
string "UNCLEAR" if the item genuinely cannot be attributed to any single
category (e.g. generic organisational notes).

### Output Format (STRICT JSON)
{"attributions": [{"n": 1, "project": "[...]"}, {"n": 2, "project": "UNCLEAR"}]}"""


def judge_bullets(bullets):
    """Attribute bullets to projects WITHOUT revealing their source section."""
    if not bullets:
        return []
    listing = "\n".join(f"{i+1}. {b}" for i, b in enumerate(bullets))
    user = (f"### [Project Hierarchy]\n{HIERARCHY}\n\n"
            f"### [Items]\n{listing}\n\n"
            f"Attribute all {len(bullets)} items. Return ONLY JSON.")
    raw = generate_text(JUDGE_SYSTEM, user, temperature=0.0,
                        max_tokens=4000, model=JUDGE_MODEL)
    try:
        parsed = robust_parse_json(raw)
        attrs = parsed.get('attributions', [])
    except Exception:
        return []
    out = {}
    for a in attrs:
        try:
            out[int(a['n'])] = str(a.get('project', 'UNCLEAR')).strip()
        except Exception:
            continue
    return [out.get(i + 1, 'UNCLEAR') for i in range(len(bullets))]


def norm(s):
    return re.sub(r'\s+', '', s.replace('_', ' ').strip('[]').lower())


def score_sections(sections):
    """sections: {project: markdown}. Returns per-section contamination stats."""
    rows = []
    for proj, md in sections.items():
        bullets = extract_bullets(md)
        if not bullets:
            continue
        attributed = judge_bullets(bullets)
        if not attributed:
            continue
        n_unclear = sum(1 for a in attributed if norm(a) == norm('UNCLEAR'))
        judged = [(b, a) for b, a in zip(bullets, attributed)
                  if norm(a) != norm('UNCLEAR')]
        n_judged = len(judged)
        n_foreign = sum(1 for _, a in judged if norm(a) != norm(proj))
        rows.append({
            'project': proj,
            'n_bullets': len(bullets),
            'n_judged': n_judged,
            'n_unclear': n_unclear,
            'n_foreign': n_foreign,
            'ccr': round(n_foreign / n_judged, 4) if n_judged else None,
            'foreign_examples': [
                {'bullet': b[:120], 'attributed_to': a}
                for b, a in judged if norm(a) != norm(proj)
            ][:3],
        })
    return rows


# ── Main ──────────────────────────────────────────────────────────
def main():
    os.environ['LLM_MODEL_NAME'] = GEN_MODEL

    with open(EVAL_LIST, encoding='utf-8') as f:
        names = [l.strip() for l in f if l.strip()]

    if os.path.exists(OUT_PATH):
        with open(OUT_PATH, encoding='utf-8') as f:
            state = json.load(f)
        print(f"[RESUME] {len(state['documents'])} documents already scored")
    else:
        state = {'meta': {'gen_model': GEN_MODEL, 'judge_model': JUDGE_MODEL},
                 'documents': []}
    done = {d['doc'] for d in state['documents']}

    print(f"  Generation backbone : {GEN_MODEL}")
    print(f"  Blind judge         : {JUDGE_MODEL}")
    print(f"  Documents           : {len(names)}\n")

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
            entry = {
                'doc': fname,
                'full':   score_sections(gen_full(fname, text)),
                'scoped': score_sections(gen_full_scoped(fname, text)),
                'b1':     score_sections(gen_b1(fname, text)),
            }
        except Exception as e:
            print(f"        [ERROR] {e}")
            continue

        def agg(rows):
            j = sum(r['n_judged'] for r in rows)
            fo = sum(r['n_foreign'] for r in rows)
            return fo, j, (fo / j if j else 0.0)

        for arm, label in (('full', 'Full  '), ('scoped', 'Scoped'), ('b1', 'B1    ')):
            fo, j, rate = agg(entry[arm])
            print(f"        {label}: {len(entry[arm])} sections, "
                  f"CCR {rate:.1%} ({fo}/{j})")

        state['documents'].append(entry)
        with open(OUT_PATH, 'w', encoding='utf-8') as f:
            json.dump(state, f, ensure_ascii=False, indent=2)
        time.sleep(0.3)

    # ── Corpus-level aggregate (micro-average over bullets) ────────
    summary = {}
    for sysname in ('full', 'scoped', 'b1'):
        tot_f = tot_j = tot_u = tot_b = 0
        n_sections = 0
        for d in state['documents']:
            for r in d.get(sysname, []):
                tot_f += r['n_foreign']
                tot_j += r['n_judged']
                tot_u += r['n_unclear']
                tot_b += r['n_bullets']
                n_sections += 1
        summary[sysname] = {
            'sections': n_sections,
            'bullets': tot_b,
            'judged': tot_j,
            'unclear': tot_u,
            'foreign': tot_f,
            'ccr_micro': round(tot_f / tot_j, 4) if tot_j else None,
            'bullets_per_section': round(tot_b / n_sections, 2) if n_sections else None,
        }

    state['summary'] = summary
    with open(OUT_PATH, 'w', encoding='utf-8') as f:
        json.dump(state, f, ensure_ascii=False, indent=2)

    print(f"\n{'='*64}\n  CROSS-PROJECT CONTAMINATION RATE\n{'='*64}")
    print(f"  {'System':<16}{'sections':>9}{'bullets':>9}{'judged':>8}"
          f"{'foreign':>9}{'CCR':>9}")
    print('  ' + '-' * 60)
    for k, label in (('b1', 'B1 no routing'), ('full', 'Deployed'),
                     ('scoped', 'Deployed+scope')):
        s = summary[k]
        ccr = f"{s['ccr_micro']:.1%}" if s['ccr_micro'] is not None else 'n/a'
        print(f"  {label:<16}{s['sections']:>9}{s['bullets']:>9}"
              f"{s['judged']:>8}{s['foreign']:>9}{ccr:>9}")

    b1r, fr_, sc = (summary['b1']['ccr_micro'], summary['full']['ccr_micro'],
                    summary['scoped']['ccr_micro'])
    if b1r and fr_:
        print(f"\n  routing alone      : {b1r:.1%} -> {fr_:.1%} "
              f"({b1r/fr_:.2f}x reduction)")
    if fr_ and sc:
        print(f"  + context scoping  : {fr_:.1%} -> {sc:.1%} "
              f"({fr_/sc:.2f}x further)" if sc else "")
    print(f"\n  -> {OUT_PATH}")


if __name__ == '__main__':
    main()

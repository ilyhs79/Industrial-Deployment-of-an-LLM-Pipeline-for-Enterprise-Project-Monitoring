"""
Over-generate issue candidates to estimate what gold missed.
=============================================================
Gold was produced by one pass of gpt-5.2 (reasoning_effort=high) and has
been validated item-by-item: of the items it contains, which are real.
That measures gold's precision. It says nothing about gold's *recall* --
issues present in a document that the annotator never wrote down are
invisible to every metric computed against it, and to every validation of
the items it does contain.

Reading 22 documents from scratch is the direct way to measure that and
costs many hours of expert time. This is the cheap tier: over-generate
candidates from several configurations, subtract everything gold already
covers, and put only the residue in front of a human. The human then
adjudicates a few hundred short items instead of re-reading the corpus.

Configurations deliberately differ from the one that produced gold, since
a rerun of the same configuration would mostly reproduce it:
  - two model families available on the gateway
  - a recall-oriented prompt (list everything arguably an issue, accept
    false positives -- the human filters them)
  - repeated sampling

Subtraction uses the validated equivalence judge (96.2% agreement,
kappa = 0.923), the same one used for IE-F1, so "already in gold" means
the same thing in both places. Candidates are also deduplicated against
each other so the human never judges the same issue twice.

What this can and cannot show: it finds issues gold missed that some
configuration here surfaces. Issues no configuration surfaces stay
invisible, which is why the from-scratch tier still matters as a bound on
this one. That limit is a property of the method and must be reported with
the number.

Usage:
  python experiments/generate_gold_recall_candidates.py
"""

import sys, os, json, time, collections

if sys.platform == 'win32' and hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'backend'))
OUT = os.path.join(ROOT, 'experiments', 'results_gold_recall_candidates.json')

import experiment_pma_f1 as P
import ie_judge as J
from llm_client import generate_text
from wiki_manager import robust_parse_json

HIER_PATH = os.path.join(ROOT, 'project_hierarchy.md')

# (model, n_samples) -- two families, repeated, none matching gold's config
CONFIGS = [('gpt-5.2', 2), ('gpt-4.1-mini', 2)]

RECALL_PROMPT = """You are a PMO expert for an IT service organisation.

List EVERY issue in the weekly report below that a PMO might need to attend
to. Be deliberately exhaustive: a later human pass removes what does not
belong, so a borderline item is worth listing and a missed item is not
recoverable.

Include, among others:
- delays, blockers, and stalled decisions
- risks and dependencies that could become blockers
- unresolved questions, pending approvals, and awaited responses
- complaints, defects, and quality problems
- resourcing and staffing difficulties

Do NOT include completed work or progress that is simply on track.

Map each issue to one of the 7 top-level categories in [Project Hierarchy],
using the bracketed name exactly. If an item names only a sub-task, map it
up to its top-level parent.

### Output Format (STRICT JSON)
{"issues": [{"project": "[...]", "summary": "issue in under 30 characters",
"severity": "BLOCKED or WARNING"}]}"""


def gen_candidates(doc_text, doc_title, hierarchy, model):
    text = doc_text[:40000]
    user = (f"### [Project Hierarchy]\n{hierarchy}\n\n"
            f"### [Weekly Report: {doc_title}]\n{text}\n\n"
            "Return ONLY JSON.")
    raw = generate_text(RECALL_PROMPT, user, temperature=0.6,
                        max_tokens=8192, model=model)
    # An outage returns an error string here rather than raising, and the
    # parse below then yields [] -- indistinguishable from "this document
    # has no issues". That is how a credit exhaustion once produced two
    # documents with zero candidates and no warning in the log.
    if isinstance(raw, str) and raw.lstrip().startswith('Error'):
        raise RuntimeError(f'{model} call failed: {raw[:200]}')
    try:
        return robust_parse_json(raw).get('issues', []) or []
    except Exception as e:
        print(f"      [warn] {model} unparseable output: {e}",
              file=sys.stderr, flush=True)
        return []


def main():
    with open(HIER_PATH, encoding='utf-8') as f:
        hierarchy = f.read()
    gold = P.load_gold()
    docs = gold.get('documents', [])
    cache = J.load_cache()

    # Resume: documents already written stay as they are. Candidate
    # generation is the expensive half and its judge verdicts are cached
    # anyway, but re-running a document would also re-sample from the
    # generators and quietly change its candidate set.
    out, stats = [], collections.Counter()
    done = set()
    if os.path.exists(OUT):
        with open(OUT, encoding='utf-8') as f:
            prev = json.load(f)
        out = prev.get('documents', [])
        stats.update(prev.get('stats', {}))
        done = {x['doc'] for x in out}
        print(f"[INFO] resuming: {len(done)} documents already complete")

    print(f"[INFO] {len(docs)} documents, configs={CONFIGS}\n")
    t0 = time.time()

    for di, d in enumerate(docs, 1):
        name = d['doc']
        if name in done:
            continue
        fp = os.path.join(P.RAW_DIR, name)
        if not os.path.exists(fp):
            continue
        with open(fp, encoding='utf-8') as f:
            text = f.read()
        gold_issues = d.get('task2', [])

        raw_cands = []
        for model, n in CONFIGS:
            for _ in range(n):
                for c in gen_candidates(text, name, hierarchy, model):
                    if c.get('summary') and c.get('project'):
                        c['source_model'] = model
                        raw_cands.append(c)

        # Drop anything gold already covers, then dedupe among candidates.
        #
        # Both steps ask the same question of many pairs, so they are asked
        # in bulk: judge_pairs batches 20 comparisons per call, and calling
        # it once per pair (as this script first did) instead re-sends the
        # system prompt for every comparison -- 14k calls where 700 do,
        # about 5x the cost and 9x the wall time.
        #
        # Gold comparison is resolved for all candidates at once. Candidate
        # deduplication cannot be, since whether a candidate is a duplicate
        # depends on which earlier ones were kept, so it is batched per
        # candidate against the kept set instead.
        gold_pairs, gold_index = [], []
        for ci, c in enumerate(raw_cands):
            for g in gold_issues:
                if g.get('project') == c.get('project'):
                    gold_pairs.append((g.get('summary'), c['summary']))
                    gold_index.append(ci)
        gold_verdicts = J.judge_pairs(gold_pairs, cache=cache, verbose=False) \
            if gold_pairs else []
        in_gold = set()
        for ci, same in zip(gold_index, gold_verdicts):
            if same:
                in_gold.add(ci)

        kept = []
        for ci, c in enumerate(raw_cands):
            if ci in in_gold:
                stats['already_in_gold'] += 1
                continue
            same_proj = [k for k in kept if k.get('project') == c.get('project')]
            if same_proj:
                v = J.judge_pairs([(k['summary'], c['summary']) for k in same_proj],
                                  cache=cache, verbose=False)
                if any(v):
                    stats['dup_candidate'] += 1
                    continue
            kept.append(c)
        J.save_cache(cache)

        stats['raw'] += len(raw_cands)
        stats['new'] += len(kept)
        out.append({'doc': name, 'n_gold': len(gold_issues),
                    'n_raw_candidates': len(raw_cands),
                    'new_candidates': kept})
        print(f"  [{di}/{len(docs)}] {name[:40]:<42} gold={len(gold_issues):>3} "
              f"raw={len(raw_cands):>3} new={len(kept):>3} "
              f"({(time.time()-t0)/60:.0f}m)", flush=True)

        with open(OUT, 'w', encoding='utf-8') as f:
            json.dump({'configs': CONFIGS, 'stats': dict(stats),
                       'documents': out}, f, ensure_ascii=False, indent=1)

    print(f"\n{'='*66}\n  CANDIDATES BEYOND GOLD\n{'='*66}")
    print(f"  raw candidates generated : {stats['raw']}")
    print(f"  already covered by gold  : {stats['already_in_gold']}")
    print(f"  duplicate candidates     : {stats['dup_candidate']}")
    print(f"  NEW, for human review    : {stats['new']}")
    print(f"  gold issues total        : {sum(x['n_gold'] for x in out)}")
    print(f"\n  If the human accepts a fraction f of the new candidates,")
    print(f"  gold recall = {sum(x['n_gold'] for x in out)} / "
          f"({sum(x['n_gold'] for x in out)} + f x {stats['new']})")
    print(f"\n  -> {OUT}\n  next: make_gold_recall_sheet.py")


if __name__ == '__main__':
    main()

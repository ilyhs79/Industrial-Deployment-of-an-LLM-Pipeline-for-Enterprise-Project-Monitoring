"""
Issue-equivalence judging for IE-F1.
=====================================
The embedding-threshold variant in ie_metrics does not separate cleanly on
this corpus: genuinely equivalent summaries score 0.50-0.76 cosine while
unrelated ones score 0.25-0.43, so any threshold misclassifies a
substantial share. This replaces the threshold with an LLM judge, the same
device already validated for CCR attribution (kappa = 0.90).

A judged verdict is only usable once it is checked against a human, so
every verdict is cached to disk with a stable key; make_ie_judge_sheet.py
samples from that cache to build the blind human sheet, and
score_ie_judge_validation.py scores the returned sheet. Nothing here is
reported until that check has run.

Candidate pairs are restricted to gold/pred issues sharing a project --
the storage contract means a cross-project pair is not the same issue no
matter how similar its text. Severity is deliberately NOT required, and is
recorded separately, so "did we find the issue" can be separated from "did
we agree on its severity" (severity agrees with a human at kappa = 0.488).

Presentation order within a pair is randomised per pair so the judge
cannot infer which side is gold.

Usage as a module:
  from ie_judge import judge_pairs, load_cache, save_cache
"""

import sys, os, json, re, random, hashlib

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'backend'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from llm_client import generate_text
from wiki_manager import robust_parse_json

CACHE_PATH = os.path.join(ROOT, 'experiments', 'cache_ie_judge.json')
JUDGE_MODEL = 'gpt-5.2'
BATCH = 20

JUDGE_SYSTEM = """You are a PMO analyst comparing issue records from weekly project status reports.

For EACH numbered pair, decide whether the two descriptions refer to the SAME underlying issue.

SAME means: the same problem, blocker, or risk about the same thing. Different
wording, different level of detail, or a different phrasing of the same
situation still counts as SAME.

DIFFERENT means: distinct problems, even when they concern related systems,
the same team, or the same time period. A general statement and a specific
problem are DIFFERENT unless the general statement is clearly about that
specific problem.

### Output Format (STRICT JSON)
{"verdicts": [{"n": 1, "same": true}, {"n": 2, "same": false}]}"""


def pair_key(a, b):
    """Order-independent cache key, so a pair is judged at most once."""
    x, y = sorted([(a or '').strip(), (b or '').strip()])
    return hashlib.sha1(f"{x}||{y}".encode('utf-8')).hexdigest()


def load_cache():
    if os.path.exists(CACHE_PATH):
        with open(CACHE_PATH, encoding='utf-8') as f:
            return json.load(f)
    return {}


def save_cache(cache):
    """Write atomically: the cache is the expensive asset here.

    Opening the real path for writing truncates it first, so an
    interruption mid-dump leaves a half-written file that no longer parses
    -- which is how a concurrently-killed run once destroyed 107k verdicts.
    Writing a sibling file and renaming makes the swap atomic, so the cache
    is either the old contents or the new ones, never a prefix of the new.

    This does not make concurrent writers safe: two processes still race,
    the loser's additions being silently dropped. Run one at a time.
    """
    tmp = CACHE_PATH + '.tmp'
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(cache, f, ensure_ascii=False, indent=1)
    os.replace(tmp, CACHE_PATH)


def judge_pairs(pairs, cache=None, verbose=True):
    """pairs: list of (gold_summary, pred_summary). Returns list of bool.

    Only uncached pairs cost a call. The cache stores the two texts
    alongside the verdict so the human sheet can be built from it without
    re-deriving anything.
    """
    cache = load_cache() if cache is None else cache
    todo = [(i, g, p) for i, (g, p) in enumerate(pairs)
            if pair_key(g, p) not in cache]
    if verbose and todo:
        print(f"    judging {len(todo)} new pairs "
              f"({len(pairs) - len(todo)} cached)")

    rng = random.Random(20260909)
    for s in range(0, len(todo), BATCH):
        chunk = todo[s:s + BATCH]
        lines, order = [], []
        for n, (_i, g, p) in enumerate(chunk, 1):
            flip = rng.random() < 0.5          # hide which side is gold
            first, second = (p, g) if flip else (g, p)
            order.append(flip)
            lines.append(f"{n}.\n  A: {first}\n  B: {second}")
        user = ("### [Pairs]\n" + "\n".join(lines) +
                f"\n\nJudge all {len(chunk)} pairs. Return ONLY JSON.")
        raw = generate_text(JUDGE_SYSTEM, user, temperature=0.0,
                            max_tokens=2000, model=JUDGE_MODEL)
        # generate_text signals failure by returning an error string rather
        # than raising, so an outage previously reached the cache as a batch
        # of "not the same issue" verdicts -- indistinguishable from real
        # ones on read, and silently lowering every score computed from
        # them. Fail loudly instead: an unanswered pair must never be
        # cached.
        if isinstance(raw, str) and raw.lstrip().startswith('Error'):
            raise RuntimeError(f'judge call failed: {raw[:200]}')
        try:
            verdicts = robust_parse_json(raw).get('verdicts', [])
        except Exception:
            verdicts = []
        got = {}
        for v in verdicts:
            try:
                got[int(v['n'])] = bool(v.get('same'))
            except Exception:
                continue
        if not got:
            raise RuntimeError(f'judge returned no usable verdicts for '
                               f'{len(chunk)} pairs: {str(raw)[:200]}')
        for n, (_i, g, p) in enumerate(chunk, 1):
            if n not in got:
                continue          # unanswered: leave uncached, judge again
            cache[pair_key(g, p)] = {'gold': g, 'pred': p,
                                     'same': got[n], 'judged': True}
    save_cache(cache)
    missing = [(g, p) for g, p in pairs if pair_key(g, p) not in cache]
    if missing:
        raise RuntimeError(f'{len(missing)} of {len(pairs)} pairs went '
                           f'unanswered by the judge; refusing to guess')
    return [cache[pair_key(g, p)]['same'] for g, p in pairs]


def _norm(s):
    return re.sub(r'\s+', '', (s or '').lower().strip('[]'))


def score_judged(gold, pred, cache=None, require_severity=True):
    """Optimal one-to-one matching over judge-equivalent pairs."""
    if not gold or not pred:
        return 0.0, 0.0, 0.0, []
    from scipy.optimize import linear_sum_assignment

    cand = []
    for i, g in enumerate(gold):
        for j, p in enumerate(pred):
            if _norm(g.get('project')) == _norm(p.get('project', '')):
                cand.append((i, j))
    if not cand:
        return 0.0, 0.0, 0.0, []

    verdicts = judge_pairs([(gold[i].get('summary'), pred[j].get('summary'))
                            for i, j in cand], cache=cache, verbose=False)

    LARGE = 1e6
    cost = [[LARGE] * len(pred) for _ in range(len(gold))]
    for (i, j), same in zip(cand, verdicts):
        if not same:
            continue
        if require_severity and gold[i].get('severity') != pred[j].get('severity', ''):
            continue
        cost[i][j] = 0.0

    rows, cols = linear_sum_assignment(cost)
    pairs = [(int(i), int(j)) for i, j in zip(rows, cols) if cost[i][j] < LARGE]
    tp = len(pairs)
    pr = tp / len(pred)
    rc = tp / len(gold)
    f1 = 2 * pr * rc / (pr + rc) if (pr + rc) else 0.0
    return round(pr, 4), round(rc, 4), round(f1, 4), pairs

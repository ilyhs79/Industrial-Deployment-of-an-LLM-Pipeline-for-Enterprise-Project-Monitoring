"""
IE scoring: one-to-one matching, with and without issue content.
=================================================================
The original compute_ie_f1 (experiment_pma_f1.py) identifies an issue by
the pair (project, severity), ignores the issue text, and matches without
consuming gold items:

    tp = sum(1 for p in pred if p in gold)      # gold not consumed
    fn = len(gold) - tp                         # can go negative

so k duplicate predictions of one gold pair score k true positives, and
recall exceeds 1 whenever tp > len(gold). That is not hypothetical: saved
B5 runs reach recall 1.818.

This module replaces it with optimal one-to-one (bipartite) matching and
adds a content-aware variant, since gold issues carry a `summary` field
that the pair-only metric never looks at.

Variants
  legacy      the original formula, kept only to quantify the inflation.
  pairset     one-to-one on (project, severity). Fixes the duplicate bug
              but still cannot tell two issues in the same project at the
              same severity apart -- report it as what it is, a
              project-severity set metric, not issue recovery.
  content     one-to-one on (project, severity) AND summary similarity
              >= tau. This is issue recovery.
  content_nosev
              one-to-one on project AND summary similarity >= tau,
              severity ignored. Separates "did we find the issue" from
              "did we agree on its severity", which matters because
              severity agrees with a human at only kappa = 0.488.

Similarity is cosine over text-embedding-3-small, cached by exact string.
Matching is optimal (scipy linear_sum_assignment), not greedy, so scores
do not depend on issue order.
"""

import sys, os, math

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'backend'))

from llm_client import get_embedding

_EMB_CACHE = {}


def embed(text):
    t = (text or '').strip()
    if not t:
        return None
    if t not in _EMB_CACHE:
        try:
            _EMB_CACHE[t] = get_embedding(t)
        except Exception:
            _EMB_CACHE[t] = None
    return _EMB_CACHE[t]


def cosine(a, b):
    if not a or not b:
        return 0.0
    num = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return num / (na * nb) if na and nb else 0.0


def _norm(s):
    import re
    return re.sub(r'\s+', '', (s or '').lower().strip('[]'))


def prf(tp, n_pred, n_gold):
    pr = tp / n_pred if n_pred else 0.0
    rc = tp / n_gold if n_gold else 0.0
    f1 = 2 * pr * rc / (pr + rc) if (pr + rc) else 0.0
    return round(pr, 4), round(rc, 4), round(f1, 4)


def score_legacy(gold, pred):
    """The original formula, reproduced exactly, for comparison only."""
    if not gold or not pred:
        return 0.0, 0.0, 0.0
    g = [(_norm(x.get('project')), x.get('severity')) for x in gold]
    p = [(_norm(x.get('project', '')), x.get('severity', '')) for x in pred]
    tp = sum(1 for x in p if x in g)
    fp = len(p) - tp
    fn = len(g) - tp                      # may be negative -- the bug
    pr = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rc = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * pr * rc / (pr + rc) if (pr + rc) > 0 else 0.0
    return round(pr, 4), round(rc, 4), round(f1, 4)


def score_matched(gold, pred, use_severity=True, tau=None):
    """Optimal one-to-one matching.

    tau=None      -> pair-only match (no text comparison).
    tau=float     -> additionally require summary cosine >= tau.
    use_severity  -> severity must agree for a pair to be eligible.
    """
    if not gold or not pred:
        return 0.0, 0.0, 0.0, []
    from scipy.optimize import linear_sum_assignment

    n_g, n_p = len(gold), len(pred)
    LARGE = 1e6
    cost = [[LARGE] * n_p for _ in range(n_g)]
    sims = [[0.0] * n_p for _ in range(n_g)]

    for i, g in enumerate(gold):
        for j, p in enumerate(pred):
            if _norm(g.get('project')) != _norm(p.get('project', '')):
                continue
            if use_severity and g.get('severity') != p.get('severity', ''):
                continue
            if tau is None:
                cost[i][j] = 0.0            # any eligible pair is equal
                sims[i][j] = 1.0
            else:
                s = cosine(embed(g.get('summary')), embed(p.get('summary')))
                sims[i][j] = s
                if s >= tau:
                    cost[i][j] = 1.0 - s    # prefer the closest match

    rows, cols = linear_sum_assignment(cost)
    pairs = [(int(i), int(j), round(sims[i][j], 4))
             for i, j in zip(rows, cols) if cost[i][j] < LARGE]
    tp = len(pairs)
    return (*prf(tp, n_p, n_g), pairs)


def score_all(gold, pred, taus=(0.5, 0.6, 0.7, 0.8, 0.9)):
    """Every variant on one document, for the sweep."""
    out = {}
    lp, lr, lf = score_legacy(gold, pred)
    out['legacy'] = {'p': lp, 'r': lr, 'f1': lf}
    p, r, f, _ = score_matched(gold, pred, use_severity=True, tau=None)
    out['pairset'] = {'p': p, 'r': r, 'f1': f}
    for t in taus:
        p, r, f, _ = score_matched(gold, pred, use_severity=True, tau=t)
        out[f'content@{t}'] = {'p': p, 'r': r, 'f1': f}
        p, r, f, _ = score_matched(gold, pred, use_severity=False, tau=t)
        out[f'content_nosev@{t}'] = {'p': p, 'r': r, 'f1': f}
    out['n_gold'], out['n_pred'] = len(gold), len(pred)
    return out

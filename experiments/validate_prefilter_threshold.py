"""
Is an embedding prefilter safe in front of the judge?
======================================================
Judging every candidate/gold pair costs about $0.47 per document because
the pair count is a product: ~50 candidates times the gold issues sharing
their project. Most of those pairs are obviously unrelated, and skipping
them before the judge sees them would cut the bill several-fold.

Skipping is only safe if no pair the judge would call SAME falls below the
cut. That is measurable now: the cache holds thousands of pairs the judge
has already ruled on, so we can embed both sides and ask, for each
candidate threshold, what fraction of SAME pairs a prefilter would have
silently discarded.

A prefilter is a false-negative risk and nothing else -- it can only
remove pairs, so it never invents a match. The question is therefore
one-sided: how much recall of SAME verdicts survives, against how much
work is saved.

Reported per threshold:
  same_kept    fraction of judge-SAME pairs at or above the threshold
               (1.0 means the prefilter is lossless on this evidence)
  pairs_kept   fraction of all pairs surviving -- the inverse of the saving

Both classes are sampled, since each text costs its own embedding request:
1,500 SAME pairs pin the lost fraction to roughly a point, and DIFFERENT
pairs only feed the saving estimate. Embeddings are cached to disk.

Usage:
  python experiments/validate_prefilter_threshold.py [n_diff] [n_same]
"""

import sys, os, json, random, statistics

if sys.platform == 'win32' and hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
EMB_CACHE = os.path.join(ROOT, 'experiments', 'cache_embeddings.json')
OUT = os.path.join(ROOT, 'experiments', 'results_prefilter_threshold.json')

import ie_judge as J
import ie_metrics as M

TAUS = [0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60]
SEED = 20260911
N_DIFF = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
N_SAME = int(sys.argv[2]) if len(sys.argv) > 2 else 1500


def load_emb_cache():
    if os.path.exists(EMB_CACHE):
        with open(EMB_CACHE, encoding='utf-8') as f:
            return json.load(f)
    return {}


def main():
    cache = J.load_cache()
    same = [v for v in cache.values() if v.get('same')]
    diff = [v for v in cache.values() if not v.get('same')]
    print(f"[INFO] judge cache: {len(cache)} pairs "
          f"({len(same)} SAME, {len(diff)} DIFFERENT)")

    # Every text needs its own embedding request, so both classes are
    # capped: 1,500 SAME pairs already pin the lost-pair fraction to about
    # a point, and DIFFERENT pairs only feed the saving estimate.
    rng = random.Random(SEED)
    same_s = rng.sample(same, min(N_SAME, len(same)))
    diff_s = rng.sample(diff, min(N_DIFF, len(diff)))
    pairs = [(v['gold'], v['pred'], True) for v in same_s] + \
            [(v['gold'], v['pred'], False) for v in diff_s]
    print(f"[INFO] scoring {len(same_s)}/{len(same)} SAME + "
          f"{len(diff_s)}/{len(diff)} DIFFERENT")

    emb = load_emb_cache()
    texts = sorted({t for a, b, _ in pairs for t in (a, b) if t})
    todo = [t for t in texts if t not in emb]
    print(f"[INFO] {len(texts)} unique texts, {len(todo)} need embedding")
    for i, t in enumerate(todo, 1):
        e = M.embed(t)
        if e:
            emb[t] = e
        if i % 200 == 0:
            print(f"    {i}/{len(todo)}", flush=True)
            with open(EMB_CACHE, 'w', encoding='utf-8') as f:
                json.dump(emb, f)
    with open(EMB_CACHE, 'w', encoding='utf-8') as f:
        json.dump(emb, f)

    scored = []
    for a, b, is_same in pairs:
        if a in emb and b in emb:
            scored.append((M.cosine(emb[a], emb[b]), is_same))
    s_sims = [c for c, k in scored if k]
    d_sims = [c for c, k in scored if not k]
    if not s_sims:
        print('[ERROR] no SAME pairs embedded')
        return

    res = {'n_same': len(s_sims), 'n_diff_sampled': len(d_sims),
           'same_cosine': {
               'min': round(min(s_sims), 4),
               'p05': round(sorted(s_sims)[int(0.05 * len(s_sims))], 4),
               'median': round(statistics.median(s_sims), 4),
               'max': round(max(s_sims), 4)},
           'diff_cosine': {
               'median': round(statistics.median(d_sims), 4),
               'p95': round(sorted(d_sims)[int(0.95 * len(d_sims))], 4),
               'max': round(max(d_sims), 4)},
           'thresholds': {}}

    print(f"\n  SAME      min {res['same_cosine']['min']:.3f}  "
          f"p05 {res['same_cosine']['p05']:.3f}  "
          f"median {res['same_cosine']['median']:.3f}")
    print(f"  DIFFERENT median {res['diff_cosine']['median']:.3f}  "
          f"p95 {res['diff_cosine']['p95']:.3f}  "
          f"max {res['diff_cosine']['max']:.3f}")

    print(f"\n  {'tau':>6}{'same_kept':>12}{'lost':>7}{'pairs_kept':>13}"
          f"{'saving':>9}")
    print('  ' + '-' * 48)
    for t in TAUS:
        kept_same = sum(1 for c in s_sims if c >= t)
        kept_all = sum(1 for c, _ in scored if c >= t)
        r = {'same_kept': round(kept_same / len(s_sims), 4),
             'same_lost': len(s_sims) - kept_same,
             'pairs_kept': round(kept_all / len(scored), 4)}
        res['thresholds'][str(t)] = r
        print(f"  {t:>6.2f}{r['same_kept']:>12.3f}{r['same_lost']:>7}"
              f"{r['pairs_kept']:>13.3f}{1 - r['pairs_kept']:>8.0%}")

    with open(OUT, 'w', encoding='utf-8') as f:
        json.dump(res, f, ensure_ascii=False, indent=2)

    safe = [t for t in TAUS if res['thresholds'][str(t)]['same_lost'] == 0]
    print()
    if safe:
        best = max(safe)
        b = res['thresholds'][str(best)]
        print(f"  -> lossless up to tau={best:.2f} on this evidence "
              f"({1 - b['pairs_kept']:.0%} of judge calls avoided).")
        print(f"     Lossless here means zero SAME pairs lost among "
              f"{len(s_sims)}; it is not a guarantee for unseen pairs.")
    else:
        print(f"  -> every threshold tested drops SAME pairs; a prefilter "
              f"is not safe.")
    print(f"\n  -> {OUT}")


if __name__ == '__main__':
    main()

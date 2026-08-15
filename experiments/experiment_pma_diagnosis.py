"""
Diagnosing the PMA-F1 gap between backbones
===========================================
The deployed backbone reaches PMA-F1 44.6% while gpt-4.1-mini reaches 88.7%
on the identical pipeline. This script isolates why, testing three candidate
explanations:

  (a) key-format mismatch  -- predictions not in canonical taxonomy form,
                              so set matching fails for cosmetic reasons
  (b) under-detection      -- Stage 2 simply names fewer projects than the
                              document actually covers
  (c) input truncation     -- long documents are cut at 40k chars, so
                              projects discussed only late are unreachable

For each backbone it reports predicted vs gold project counts, which
categories are missed, and whether misses correlate with document length.

Usage:
  python experiments/experiment_pma_diagnosis.py
"""

import sys, os, json, re, collections

if sys.platform == 'win32' and hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'backend'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from dotenv import load_dotenv
load_dotenv(os.path.join(ROOT, 'backend', '.env'))

import experiment_pma_f1 as P

GOLD = os.path.join(ROOT, 'experiments', 'annotation_results.json')
OUT = os.path.join(ROOT, 'experiments', 'results_pma_diagnosis.json')
TRUNC_LIMIT = 40000

MODELS = ['gpt-4o-mini-2024-07-18', 'gpt-4.1-mini']


def canonical(k):
    """True if the key is already an exact taxonomy top-level name."""
    return k in P.PROJECTS


def main():
    gold = json.load(open(GOLD, encoding='utf-8'))
    gmap = {d['doc']: d for d in gold['documents']}
    docs = list(gmap)

    results = {}
    for model in MODELS:
        os.environ['LLM_MODEL_NAME'] = model
        print(f"\n{'='*72}\n  {model}\n{'='*72}")
        rows, noncanon = [], []
        missed_counter = collections.Counter()
        for dn in docs:
            path = os.path.join(P.RAW_DIR, dn)
            if not os.path.exists(path):
                continue
            text = open(path, encoding='utf-8').read()
            pred = P.run_full_extraction(text, dn)
            g = {i['project'] for i in gmap[dn].get('task1', [])
                 if i.get('project') in P.PROJECTS}
            missed = g - set(pred)
            spurious = set(pred) - g
            for m in missed:
                missed_counter[m] += 1
            noncanon += [k for k in pred if not canonical(k)]
            rows.append({
                'doc': dn, 'doc_chars': len(text),
                'truncated': len(text) > TRUNC_LIMIT,
                'n_gold': len(g), 'n_pred': len(pred),
                'n_missed': len(missed), 'n_spurious': len(spurious),
                'missed': sorted(missed),
            })
            print(f"  {dn[:38]:<38} gold={len(g)} pred={len(pred)} "
                  f"missed={len(missed)} {'[TRUNC]' if len(text) > TRUNC_LIMIT else ''}")

        n = len(rows)
        avg_gold = sum(r['n_gold'] for r in rows) / n
        avg_pred = sum(r['n_pred'] for r in rows) / n
        tot_missed = sum(r['n_missed'] for r in rows)
        tot_gold = sum(r['n_gold'] for r in rows)
        tr = [r for r in rows if r['truncated']]
        ntr = [r for r in rows if not r['truncated']]

        def missrate(rs):
            tg = sum(r['n_gold'] for r in rs)
            return (sum(r['n_missed'] for r in rs) / tg) if tg else 0.0

        results[model] = {
            'avg_gold_projects': round(avg_gold, 2),
            'avg_pred_projects': round(avg_pred, 2),
            'overall_miss_rate': round(tot_missed / tot_gold, 4),
            'noncanonical_keys': len(noncanon),
            'noncanonical_examples': sorted(set(noncanon))[:5],
            'miss_rate_truncated': round(missrate(tr), 4) if tr else None,
            'miss_rate_untruncated': round(missrate(ntr), 4),
            'n_truncated_docs': len(tr),
            'most_missed': missed_counter.most_common(7),
            'per_doc': rows,
        }
        r = results[model]
        print(f"\n  gold projects/doc      : {avg_gold:.2f}")
        print(f"  predicted projects/doc : {avg_pred:.2f}")
        print(f"  overall miss rate      : {r['overall_miss_rate']:.1%}")
        print(f"  (a) non-canonical keys : {r['noncanonical_keys']} "
              f"{r['noncanonical_examples']}")
        print(f"  (c) miss rate truncated={r['miss_rate_truncated']} "
              f"untruncated={r['miss_rate_untruncated']} "
              f"({len(tr)} truncated docs)")
        print(f"  most-missed categories : {r['most_missed'][:4]}")

    with open(OUT, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\n  -> {OUT}")


if __name__ == '__main__':
    main()

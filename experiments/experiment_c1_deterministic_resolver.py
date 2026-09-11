"""
Is C1's value the strategy, or just having a taxonomy contract at all?
=======================================================================
B2 (no normalisation) scores 0.0% because it answers with sub-task
identifiers -- (A-01), (G-01) -- where gold is keyed on top-level project
names. \\S{results} currently answers the obvious objection in the
subjunctive: "a resolver that climbed the hierarchy at read time would
recover some of this." That is testable, so test it.

The taxonomy file carries the relation structurally:

    e-Everything
    |- [Project A]                  <- top-level, what gold is keyed on
    |  |- (A-01) Project A business <- sub-task: id AND name on one line

wiki_manager._build_hierarchy_mapping indexes sub-task *names* (it strips
the "(A-01)" prefix with re.sub) and skips "(A-" lines when detecting
top levels, so a bare identifier is not a key in the map. That, not any
deeper failure, is why B2's keys resolve to nothing.

This arm changes exactly one thing: the resolver additionally indexes
sub-task identifiers, mapping each to the top-level ancestor it sits
under. Everything else -- the same B2 extraction call, the same prompt,
the same budget, the same gold, the same PMA-F1 -- is held fixed.

  recovers most of 73.7%  -> C1's contribution is the taxonomy contract,
                             not the matching strategy; the paper should
                             say so plainly.
  falls well short        -> the name-matching cascade does real work an
                             identifier lookup cannot replace.

Protocol matches Table 1's B2 row: deployed backbone, 22 documents,
5 runs.

Usage:
  python experiments/experiment_c1_deterministic_resolver.py
"""

import sys, os, re, json, statistics

if sys.platform == 'win32' and hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, 'experiments', 'results_c1_deterministic_resolver.json')

import experiment_pma_f1 as P

MODEL = 'gpt-4o-mini-2024-07-18'
N_RUNS = 5
HIER_PATH = os.path.join(ROOT, 'project_hierarchy.md')


def build_id_map(hierarchy_content):
    """sub-task identifier -> top-level project, straight from the file.

    Walks the tree top-down: a line carrying a bracketed name at the
    top level sets the current ancestor; any "(X-nn)" identifier seen
    under it maps to that ancestor. Deliberately dumber than
    _build_hierarchy_mapping -- no substring fallback, no hand-written
    special cases -- so what it recovers is attributable to the taxonomy
    contract alone.
    """
    id_map, current_top = {}, None
    for line in hierarchy_content.split('\n'):
        m = re.search(r'\[(.*?)\]', line)
        if m and ('├─' in line or '└─' in line) and '(A-' not in line:
            current_top = f"[{m.group(1)}]"
            continue
        if current_top:
            for ident in re.findall(r'\(([A-Z]-\d+)\)', line):
                id_map[ident] = current_top
    return id_map


def resolve(keys, id_map):
    """Apply the identifier resolver to raw B2 keys."""
    out = set()
    for k in keys:
        clean = k.replace('[', '').replace(']', '').strip()
        found = re.findall(r'\(?([A-Z]-\d+)\)?', clean)
        hit = None
        for ident in found:
            if ident in id_map:
                hit = id_map[ident]
                break
        out.add(hit if hit else k)
    return out


def main():
    with open(HIER_PATH, encoding='utf-8') as f:
        hier = f.read()
    id_map = build_id_map(hier)
    print(f"[INFO] identifier map: {len(id_map)} sub-task ids -> "
          f"{len(set(id_map.values()))} top-level projects")
    for k in sorted(id_map)[:5]:
        print(f"         {k} -> {id_map[k]}")

    gold = P.load_gold()
    docs = gold.get('documents', [])
    os.environ['LLM_MODEL_NAME'] = MODEL
    print(f"\n[INFO] {MODEL}, {len(docs)} docs x {N_RUNS} runs\n")

    raw_runs, res_runs, cov = [], [], []
    for i in range(1, N_RUNS + 1):
        raw_t, res_t, n_keys, n_hit = [], [], 0, 0
        for d in docs:
            fp = os.path.join(P.RAW_DIR, d['doc'])
            if not os.path.exists(fp):
                continue
            with open(fp, encoding='utf-8') as f:
                text = f.read()
            g = set(x['project'] for x in d.get('task1', [])
                    if x.get('project') and x['project'] != '[ambiguous]')
            keys = P.run_b2_extraction(text, d['doc'])
            resolved = resolve(keys, id_map)
            n_keys += len(keys)
            n_hit += sum(1 for k in resolved if k in set(id_map.values()))
            raw_t.append(P.compute_pma_f1(g, keys))
            res_t.append(P.compute_pma_f1(g, resolved))

        def agg(t):
            return tuple(sum(x[j] for x in t) / len(t) for j in range(3))
        rp, rr, rf = agg(raw_t)
        sp, sr, sf = agg(res_t)
        raw_runs.append(rf)
        res_runs.append(sf)
        cov.append(n_hit / max(1, n_keys))
        print(f"  run {i}: B2 raw F1={rf:.1%}   +id-resolver F1={sf:.1%}   "
              f"(P={sp:.1%} R={sr:.1%}, {n_hit}/{n_keys} keys resolved)")

    res = {
        'model': MODEL, 'n_runs': N_RUNS, 'n_docs': len(docs),
        'id_map_size': len(id_map),
        'b2_raw': {'f1_mean': round(statistics.mean(raw_runs) * 100, 1),
                   'per_run': [round(x * 100, 1) for x in raw_runs]},
        'b2_plus_id_resolver': {
            'f1_mean': round(statistics.mean(res_runs) * 100, 1),
            'f1_sd': round(statistics.stdev(res_runs) * 100, 1),
            'per_run': [round(x * 100, 1) for x in res_runs]},
        'key_resolution_rate': round(statistics.mean(cov), 3),
        'reference_full_c1': 73.7,
    }
    with open(OUT, 'w', encoding='utf-8') as f:
        json.dump(res, f, ensure_ascii=False, indent=2)

    m = res['b2_plus_id_resolver']['f1_mean']
    print(f"\n{'='*70}\n  WHAT DOES A BARE IDENTIFIER RESOLVER RECOVER?\n{'='*70}")
    print(f"  B2, no normalisation      : {res['b2_raw']['f1_mean']:.1f}")
    print(f"  B2 + identifier resolver  : {m:.1f}  "
          f"(sd {res['b2_plus_id_resolver']['f1_sd']:.1f})")
    print(f"  full C1 normalisation     : 73.7")
    print(f"  keys resolved             : {res['key_resolution_rate']:.1%}")
    share = m / 73.7 if m else 0.0
    print(f"\n  -> recovers {share:.0%} of C1's F1. ", end='')
    if share > 0.85:
        print("The contribution is the taxonomy\n     contract, not the matching strategy.")
    elif share > 0.4:
        print("Much of C1 is the contract; the\n     cascade adds the rest.")
    else:
        print("The cascade does work an identifier\n     lookup cannot replace.")
    print(f"\n  -> {OUT}")


if __name__ == '__main__':
    main()

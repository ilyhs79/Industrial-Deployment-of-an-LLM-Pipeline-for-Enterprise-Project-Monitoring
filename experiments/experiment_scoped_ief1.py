"""
Does context scoping remove misattribution, or remove content?
===============================================================
CCR falls 17.8% -> 3.6% when Stage 3 is given only E[P_i] instead of the
whole document, but section density also halves (9.1 -> 4.4 bullets). CCR
alone cannot separate two explanations:

  (a) scoping removed misattributed bullets and kept the correct ones;
  (b) scoping removed content generally, misattributions among it.

CCR measures what survives being *wrong*. This measures what survives
being *right*: the scoped arm is scored with IE-F1 against the same gold
task2 issues the paper already uses for the full system, so the two arms
differ only in the `scope_to_extracted` flag on the Stage-3 call.

Both arms are generated inside the same run over the same documents, so
the comparison is paired per document; we report a document-level
bootstrap CI on the paired difference alongside the run-level means.

Protocol matches the paper's IE-F1: deployed backbone, 3 runs, full
22-document corpus.

Interpretation:
  scoped IE-F1 ~= full IE-F1  -> (a): the CCR gain is close to free.
  scoped IE-F1 <  full IE-F1  -> (b): scoping sheds real issues, and the
                                 decision not to move production onto it
                                 rests on evidence rather than caution.

Usage:
  python experiments/experiment_scoped_ief1.py
"""

import sys, os, json, random, statistics

if sys.platform == 'win32' and hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'backend'))
OUT = os.path.join(ROOT, 'experiments', 'results_scoped_ief1.json')

import experiment_pma_f1 as P
from wiki_manager import manage_wiki

N_RUNS = 3
MODEL = 'gpt-4o-mini-2024-07-18'   # the deployed backbone, as in Table 1
N_BOOT = 10000
SEED = 20260908


def run_dashboard(doc_text, doc_title, scoped):
    """P.run_full_dashboard, with the Stage-3 scoping flag exposed.

    Mirrors experiment_pma_f1.run_full_dashboard exactly; the only
    difference between arms is scope_to_extracted on the history call.
    Returns (issues, n_sections) -- the section count is what the 9.1 vs
    4.4 density figure counts, kept here so density and IE-F1 come from
    the same generation.
    """
    all_issues, n_sections = [], 0
    result_str = manage_wiki(
        new_sources=[{'title': doc_title, 'text': doc_text}],
        wiki_state={}, extract_info_only=True)
    try:
        extracted = json.loads(result_str).get('extracted_data', {})
    except Exception:
        return [], 0

    for proj, ctx in extracted.items():
        if proj not in P.PROJECTS:
            continue
        hist_kwargs = dict(
            new_sources=[{'title': doc_title, 'text': doc_text}],
            wiki_state={}, target_project=proj,
            generate_history_only=True, extracted_context=ctx)
        if scoped:
            hist_kwargs['scope_to_extracted'] = True
        hist_str = manage_wiki(**hist_kwargs)
        try:
            hist = json.loads(hist_str).get('files_to_update', [{}])[0].get('content', '')
        except Exception:
            hist = ''
        if not hist.strip():
            continue
        n_sections += 1

        dash_str = manage_wiki(
            new_sources=[], wiki_state={f"wiki/{proj}/{proj}_history.md": hist},
            target_project=proj, main_file_only=True,
            reference_date=P.reference_date_for(doc_title))
        try:
            dash = json.loads(dash_str).get('files_to_update', [{}])[0].get('content', '')
        except Exception:
            dash = hist
        all_issues.extend(P.extract_issues_from_dashboard(dash, proj))
    return all_issues, n_sections


def one_run(docs, gmap):
    """One paired pass: both arms on every document."""
    per_doc = []
    for d in docs:
        fpath = os.path.join(P.RAW_DIR, d['doc'])
        if not os.path.exists(fpath):
            continue
        with open(fpath, 'r', encoding='utf-8') as f:
            text = f.read()
        gold = gmap.get(d['doc'], {}).get('task2', [])

        rec = {'doc': d['doc'], 'gold_count': len(gold)}
        for arm, scoped in (('full', False), ('scoped', True)):
            issues, nsec = run_dashboard(text, d['doc'], scoped)
            pr, rc, f1 = P.compute_ie_f1(gold, issues)
            rec[arm] = {'precision': round(pr, 4), 'recall': round(rc, 4),
                        'f1': round(f1, 4), 'n_issues': len(issues),
                        'n_sections': nsec}
        rec['delta_f1'] = round(rec['scoped']['f1'] - rec['full']['f1'], 4)
        per_doc.append(rec)
        print(f"    {d['doc'][:42]:<42} gold={rec['gold_count']:<3}"
              f" full={rec['full']['f1']:.3f}({rec['full']['n_issues']:>2})"
              f" scoped={rec['scoped']['f1']:.3f}({rec['scoped']['n_issues']:>2})"
              f" d={rec['delta_f1']:+.3f}")
    return per_doc


def boot_ci(values, n_boot=N_BOOT, seed=SEED):
    """Percentile bootstrap over documents -- generalisation uncertainty
    across documents, not run-to-run variance."""
    if not values:
        return (0.0, 0.0)
    rng = random.Random(seed)
    n = len(values)
    means = []
    for _ in range(n_boot):
        means.append(sum(values[rng.randrange(n)] for _ in range(n)) / n)
    means.sort()
    return (round(means[int(0.025 * n_boot)], 4),
            round(means[int(0.975 * n_boot)], 4))


def main():
    gold = P.load_gold()
    docs = gold.get('documents', [])
    gmap = {d['doc']: d for d in docs}
    os.environ['LLM_MODEL_NAME'] = MODEL
    print(f"[INFO] scoped vs full IE-F1 | {MODEL} | {len(docs)} docs "
          f"x {N_RUNS} paired runs\n")

    runs = []
    for i in range(1, N_RUNS + 1):
        print(f"{'='*78}\n  run {i}/{N_RUNS}\n{'='*78}")
        per_doc = one_run(docs, gmap)
        agg = {}
        for arm in ('full', 'scoped'):
            agg[arm] = {
                'ie_f1': round(statistics.mean(r[arm]['f1'] for r in per_doc), 4),
                'precision': round(statistics.mean(r[arm]['precision'] for r in per_doc), 4),
                'recall': round(statistics.mean(r[arm]['recall'] for r in per_doc), 4),
                'issues_per_doc': round(statistics.mean(r[arm]['n_issues'] for r in per_doc), 2),
                'bullets_per_section': round(
                    sum(r[arm]['n_issues'] for r in per_doc)
                    / max(1, sum(r[arm]['n_sections'] for r in per_doc)), 2),
            }
        agg['per_doc'] = per_doc
        runs.append(agg)
        print(f"\n  run {i}: full IE-F1={agg['full']['ie_f1']:.4f}  "
              f"scoped IE-F1={agg['scoped']['ie_f1']:.4f}  "
              f"delta={agg['scoped']['ie_f1'] - agg['full']['ie_f1']:+.4f}\n")

    # run-level means
    summary = {}
    for arm in ('full', 'scoped'):
        vals = [r[arm]['ie_f1'] for r in runs]
        summary[arm] = {
            'ie_f1_per_run': vals,
            'ie_f1_mean': round(statistics.mean(vals), 4),
            'ie_f1_sd': round(statistics.stdev(vals), 4) if len(vals) > 1 else 0.0,
            'precision_mean': round(statistics.mean(r[arm]['precision'] for r in runs), 4),
            'recall_mean': round(statistics.mean(r[arm]['recall'] for r in runs), 4),
            'issues_per_doc_mean': round(statistics.mean(r[arm]['issues_per_doc'] for r in runs), 2),
            'bullets_per_section_mean': round(
                statistics.mean(r[arm]['bullets_per_section'] for r in runs), 2),
        }

    # paired per-document deltas, pooled across runs
    deltas = [r['delta_f1'] for run in runs for r in run['per_doc']]
    lo, hi = boot_ci(deltas)
    summary['paired_delta'] = {
        'mean': round(statistics.mean(deltas), 4),
        'ci95_bootstrap_documents': [lo, hi],
        'n_pairs': len(deltas),
        'n_docs_scoped_better': sum(1 for d in deltas if d > 0),
        'n_docs_full_better': sum(1 for d in deltas if d < 0),
        'n_ties': sum(1 for d in deltas if d == 0),
    }
    summary['config'] = {'model': MODEL, 'n_runs': N_RUNS,
                         'n_docs': len(docs), 'n_boot': N_BOOT, 'seed': SEED}
    summary['runs'] = runs

    with open(OUT, 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    d = summary['paired_delta']
    print(f"{'='*78}\n  SCOPED vs FULL (deployed backbone, {N_RUNS} paired runs)\n{'='*78}")
    print(f"  {'arm':<10}{'IE-F1':>9}{'sd':>8}{'P':>9}{'R':>9}"
          f"{'issues/doc':>12}{'bul/sect':>10}")
    print('  ' + '-' * 68)
    for arm in ('full', 'scoped'):
        s = summary[arm]
        print(f"  {arm:<10}{s['ie_f1_mean']:>9.4f}{s['ie_f1_sd']:>8.4f}"
              f"{s['precision_mean']:>9.4f}{s['recall_mean']:>9.4f}"
              f"{s['issues_per_doc_mean']:>12.2f}{s['bullets_per_section_mean']:>10.2f}")
    print(f"\n  paired delta (scoped - full): {d['mean']:+.4f}  "
          f"95% CI over documents [{d['ci95_bootstrap_documents'][0]:+.4f}, "
          f"{d['ci95_bootstrap_documents'][1]:+.4f}]  (n={d['n_pairs']})")
    print(f"  scoped better on {d['n_docs_scoped_better']}, "
          f"full better on {d['n_docs_full_better']}, ties {d['n_ties']}")
    crosses_zero = (d['ci95_bootstrap_documents'][0] <= 0
                    <= d['ci95_bootstrap_documents'][1])
    print(f"\n  -> CI {'includes' if crosses_zero else 'excludes'} zero: "
          f"{'no detectable issue loss from scoping' if crosses_zero else 'scoping changes issue recovery'}")
    print(f"\n  -> {OUT}")


if __name__ == '__main__':
    main()

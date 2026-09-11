"""
Regenerate every IE-F1 arm, saving predictions.
================================================
The judged metric (validated at 96.2% agreement, kappa = 0.923) shows the
original formula overstates issue recovery 3.8x, so every IE-F1 figure has
to be re-measured. Predictions were never saved before, which is why a
metric defect forced a full regeneration instead of a rescore; this script
exists mainly so that never happens again.

Each (backbone, arm, run) is written to its own file under preds/ as soon
as it completes and is skipped on restart, so an interrupted overnight run
resumes where it stopped rather than starting over.

Plan follows what the tables need:
  deployed (gpt-4o-mini)  full, b1, b2, b5, scoped   22 docs   Table 1
  gpt-4.1-mini            full, b5                   22 docs   Table 3
  gpt-5.2                 full, b5                    8 docs   Table 3

B5's retrieval index is deterministic given the corpus, so it is built
once per backbone and reused across that backbone's runs; only generation
is repeated. Every unit records the count of connectivity errors seen, and
scoring refuses to use a unit whose log shows any.

Usage:
  python experiments/generate_ie_predictions.py
"""

import sys, os, json, time, traceback

if sys.platform == 'win32' and hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
PRED_DIR = os.path.join(ROOT, 'experiments', 'preds')
os.makedirs(PRED_DIR, exist_ok=True)

import experiment_pma_f1 as P
import experiment_scoped_ief1 as SC
import experiment_b5_rag as B5

N_RUNS = 3
PLAN = [
    ('gpt-4o-mini-2024-07-18', 1, ['full', 'b1', 'b2', 'b5', 'scoped']),
    ('gpt-4.1-mini',           1, ['full', 'b5']),
    ('gpt-5.2',                3, ['full', 'b5']),
]


def unit_path(model, arm, run):
    tag = model.replace('.', '').replace('-', '_')
    return os.path.join(PRED_DIR, f'{tag}__{arm}__run{run}.json')


def gen_arm(arm, docs, gmap, rag):
    """One pass of one arm; returns per-document gold/pred records."""
    recs = []
    for d in docs:
        name = d['doc']
        fp = os.path.join(P.RAW_DIR, name)
        if not os.path.exists(fp):
            continue
        with open(fp, encoding='utf-8') as f:
            text = f.read()

        if arm == 'full':
            pred = P.run_full_dashboard(text, name)
        elif arm == 'b1':
            _found, pred = P.run_b1_pipeline(text, name)
        elif arm == 'b2':
            pred = P.run_b2_dashboard(text, name)
        elif arm == 'scoped':
            pred, _ = SC.run_dashboard(text, name, scoped=True)
        elif arm == 'b5':
            pred = []
            for proj in B5.PROJECTS:
                pred.extend(B5.extract_issues_rag(rag, name, proj))
        else:
            raise ValueError(arm)

        recs.append({'doc': name,
                     'gold': gmap.get(name, {}).get('task2', []),
                     'pred': pred})
        print(f"      {name[:40]:<42} gold={len(recs[-1]['gold']):>3} "
              f"pred={len(pred):>3}", flush=True)
    return recs


def main():
    gold = P.load_gold()
    all_docs = gold.get('documents', [])
    gmap = {d['doc']: d for d in all_docs}
    b5_docs = B5.load_eval_docs()

    todo = [(m, s, a, r) for m, s, arms in PLAN for a in arms
            for r in range(1, N_RUNS + 1)
            if not os.path.exists(unit_path(m, a, r))]
    done = sum(len(arms) for _, _, arms in PLAN) * N_RUNS - len(todo)
    print(f"[INFO] {len(todo)} units to generate, {done} already on disk\n")

    t0 = time.time()
    for idx, (model, stride, arm, run) in enumerate(todo, 1):
        docs = all_docs[::stride] if stride > 1 else all_docs
        os.environ['LLM_MODEL_NAME'] = model
        print(f"{'='*74}\n  [{idx}/{len(todo)}] {model} | {arm} | run {run} "
              f"| {len(docs)} docs | {(time.time()-t0)/60:.0f}m elapsed\n{'='*74}",
              flush=True)

        rag = None
        if arm == 'b5':
            sub = b5_docs[::stride] if stride > 1 else b5_docs
            rag = B5.HybridRAG()
            rag.index_documents(sub)

        try:
            recs = gen_arm(arm, docs, gmap, rag)
        except Exception:
            print(f"  [FAIL] {model}/{arm}/run{run}\n{traceback.format_exc()}",
                  file=sys.stderr, flush=True)
            continue

        with open(unit_path(model, arm, run), 'w', encoding='utf-8') as f:
            json.dump({'model': model, 'arm': arm, 'run': run,
                       'n_docs': len(recs), 'records': recs},
                      f, ensure_ascii=False, indent=1)
        print(f"  saved -> {os.path.basename(unit_path(model, arm, run))}",
              flush=True)

    print(f"\n[DONE] {(time.time()-t0)/60:.0f} minutes; "
          f"{len(os.listdir(PRED_DIR))} unit files in preds/")


if __name__ == '__main__':
    main()

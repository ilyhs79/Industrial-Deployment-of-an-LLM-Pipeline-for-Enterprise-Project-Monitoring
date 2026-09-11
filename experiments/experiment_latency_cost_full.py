"""
Operational metrics: full end-to-end pipeline latency and USD cost.
=====================================================================
experiment_latency_cost.py measures only the dominant Stage-2 call.
Limitations flagged that Stage-3 (one call per routed project) and Stage-4
are not included, so "cost, not accuracy, decides" rested on a partial
measurement. wiki_manager.py's shared LLM call site (used by both Stage-2
extract_info_only and Stage-4 main_file_only) now returns per-call _usage,
the same instrumentation already added for Stage-3's generate_history_only
earlier in this project, so this script sums real wall-clock latency and
token cost across every call the production ingestion sequence
(processIngestion() in wikiService.js: Stage-2 extract -> per-project
Stage-3 history -> per-project Stage-4 dashboard) actually issues for one
document. Stage-1 is not invoked (see main.tex Figure 1 / System section:
its detection function is realised as Stage-2's own output keys, not a
separate call), so "full pipeline" here means three call TYPES, not four.

Reference date is pinned the same way as the IE-F1 experiments
(reference_date_for), not left at the real wall-clock date: cost should
characterise steady-state production (a report processed within days of
being written, so Stage-4 has real content to summarise), not the
artifact of replaying a Jan-May 2026 corpus months later against today's
date, which would starve Stage-4's completion length via the recency gate
and understate typical cost.

Usage:
  python experiments/experiment_latency_cost_full.py
"""

import sys, os, json, statistics

if sys.platform == 'win32' and hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
BACKEND = os.path.join(ROOT, 'backend')
RAW_DIR = os.path.join(BACKEND, 'raw')
EVAL_LIST = os.path.join(ROOT, 'experiments', 'eval_doc_list.txt')
sys.path.insert(0, BACKEND)

from dotenv import load_dotenv
load_dotenv(os.path.join(BACKEND, '.env'))

from wiki_manager import manage_wiki
import experiment_pma_f1 as P  # PROJECTS, reference_date_for

# USD per 1M tokens (input, output) at list prices -- same table as
# experiment_latency_cost.py, kept in sync manually.
PRICING = {
    'gpt-4o-mini-2024-07-18': (0.15, 0.60),
    'gpt-4.1-mini':           (0.40, 1.60),
    'gpt-5.2':                (1.25, 10.00),
}

MODELS = list(PRICING.keys())
# Documents per backbone. Three was enough to establish the order-of-
# magnitude cost gap but left per-document variance uncharacterised, and
# this corpus ranges from 602 to over 30,000 words -- exactly the axis a
# three-document sample cannot speak to. The two cheaper backbones now
# cover the full corpus; gpt-5.2 keeps the cost-bounded 8-document subset
# its accuracy figures use, so cost and accuracy are measured on the same
# documents.
DOC_PLAN = {
    'gpt-4o-mini-2024-07-18': None,   # None = full corpus
    'gpt-4.1-mini':           None,
    'gpt-5.2':                3,      # stride: every third document
}


def load_docs(stride=None):
    with open(EVAL_LIST, encoding='utf-8') as f:
        names = [l.strip() for l in f if l.strip()]
    picked = names[::stride] if stride else names
    docs = []
    for fname in picked:
        p = os.path.join(RAW_DIR, fname)
        if os.path.exists(p):
            with open(p, encoding='utf-8') as f:
                docs.append((fname, f.read()))
    return docs


def usd_cost(model, meta):
    pin, pout = PRICING[model]
    return (meta.get('prompt_tokens') or 0) / 1e6 * pin + \
           (meta.get('completion_tokens') or 0) / 1e6 * pout


def run_doc_pipeline(doc_title, doc_text, ref_date):
    """Mirrors wikiService.js processIngestion(): Stage2 -> per-project
    (Stage3 -> Stage4). Returns the list of per-call usage/latency dicts
    for every real LLM call issued while ingesting this one document."""
    calls = []

    result_str = manage_wiki(
        new_sources=[{'title': doc_title, 'text': doc_text}],
        wiki_state={},
        extract_info_only=True
    )
    try:
        parsed = json.loads(result_str)
    except Exception:
        return calls
    calls.extend(parsed.get('_usage', []))
    extracted = parsed.get('extracted_data', {})

    for proj, ctx in extracted.items():
        if proj not in P.PROJECTS:
            continue
        hist_str = manage_wiki(
            new_sources=[{'title': doc_title, 'text': doc_text}],
            wiki_state={},
            target_project=proj,
            generate_history_only=True,
            extracted_context=ctx
        )
        try:
            hist_parsed = json.loads(hist_str)
        except Exception:
            continue
        calls.extend(hist_parsed.get('_usage', []))
        hist_content = hist_parsed.get('files_to_update', [{}])[0].get('content', '')
        if not hist_content.strip():
            continue

        dash_str = manage_wiki(
            new_sources=[],
            wiki_state={f"wiki/{proj}/{proj}_history.md": hist_content},
            target_project=proj,
            main_file_only=True,
            reference_date=ref_date
        )
        try:
            dash_parsed = json.loads(dash_str)
        except Exception:
            continue
        calls.extend(dash_parsed.get('_usage', []))

    return calls


def main():
    print("[INFO] full-pipeline latency/cost benchmark\n")

    results = {}
    for model in MODELS:
        docs = load_docs(DOC_PLAN.get(model))
        print(f"[INFO] {model}: {len(docs)} documents")
        os.environ['LLM_MODEL_NAME'] = model
        print(f"{'='*64}\n  {model}\n{'='*64}")
        rows = []
        for fname, text in docs:
            ref_date = P.reference_date_for(fname)
            calls = run_doc_pipeline(fname, text, ref_date)
            ok_calls = [c for c in calls if c and not c.get('error')]
            n_projects = max(0, (len(ok_calls) - 1) // 2) if ok_calls else 0

            total_latency = sum(c['latency_s'] for c in ok_calls if c.get('latency_s') is not None)
            total_prompt = sum(c.get('prompt_tokens') or 0 for c in ok_calls)
            total_completion = sum(c.get('completion_tokens') or 0 for c in ok_calls)
            total_reasoning = sum(c.get('reasoning_tokens') or 0 for c in ok_calls)
            total_cost = sum(usd_cost(model, c) for c in ok_calls)

            rows.append({
                'doc': fname,
                'n_calls': len(ok_calls),
                'n_projects_routed': n_projects,
                'total_latency_s': round(total_latency, 2),
                'total_prompt_tokens': total_prompt,
                'total_completion_tokens': total_completion,
                'total_reasoning_tokens': total_reasoning,
                'total_usd_cost': round(total_cost, 6),
            })
            print(f"  {fname[:40]:<40} {len(ok_calls)} calls "
                  f"({n_projects} projects)  {total_latency:>7.2f}s  "
                  f"tok(in={total_prompt},out={total_completion})  "
                  f"${total_cost:.5f}")

        if rows:
            lat = [r['total_latency_s'] for r in rows]
            costs = [r['total_usd_cost'] for r in rows]
            calls_n = [r['n_calls'] for r in rows]
            words = [len(t.split()) for _, t in docs]
            summary = {
                'n': len(rows),
                'latency_mean_s': round(statistics.mean(lat), 2),
                'latency_median_s': round(statistics.median(lat), 2),
                'latency_sd_s': round(statistics.stdev(lat), 2) if len(lat) > 1 else 0.0,
                'latency_min_s': round(min(lat), 2),
                'latency_max_s': round(max(lat), 2),
                'usd_per_doc_mean': round(statistics.mean(costs), 6),
                'usd_per_doc_sd': round(statistics.stdev(costs), 6) if len(costs) > 1 else 0.0,
                'usd_per_doc_min': round(min(costs), 6),
                'usd_per_doc_max': round(max(costs), 6),
                'mean_calls_per_doc': round(statistics.mean(calls_n), 1),
                'usd_per_1k_words': round(sum(costs) / max(1, sum(words)) * 1000, 6),
            }
            print(f"\n  mean full-pipeline latency {summary['latency_mean_s']}s | "
                  f"${summary['usd_per_doc_mean']:.5f}/doc | "
                  f"{summary['mean_calls_per_doc']} LLM calls/doc\n")
        else:
            summary = {'n': 0}

        results[model] = {'summary': summary, 'per_doc': rows}

    out = os.path.join(ROOT, 'experiments', 'results_latency_cost_full.json')
    with open(out, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"[DONE] -> experiments/results_latency_cost_full.json")

    print(f"\n{'Backbone':<28}{'mean lat':>10}{'$/doc':>11}{'calls/doc':>11}")
    print('-' * 62)
    for m in MODELS:
        s = results[m]['summary']
        if s.get('n'):
            print(f"{m:<28}{s['latency_mean_s']:>9.2f}s"
                  f"{s['usd_per_doc_mean']:>11.5f}{s['mean_calls_per_doc']:>11.1f}")


if __name__ == '__main__':
    main()

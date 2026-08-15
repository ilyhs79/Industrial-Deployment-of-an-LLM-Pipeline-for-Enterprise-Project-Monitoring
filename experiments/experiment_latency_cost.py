"""
Operational metrics: per-call latency and USD cost across backbones.
====================================================================
The IRR/TCI harness persists token counts but not wall-clock latency,
so this script measures latency directly on the dominant call type
(Stage-2 structured extraction over a full real document).

Reports, per backbone: latency (mean/median), prompt/completion/reasoning
tokens, and USD cost per document at list API prices.

Usage:
  python experiments/experiment_latency_cost.py
"""

import sys, os, json, re, statistics

if sys.platform == 'win32' and hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')

ROOT    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BACKEND = os.path.join(ROOT, 'backend')
RAW_DIR = os.path.join(BACKEND, 'raw')
EVAL_LIST = os.path.join(ROOT, 'experiments', 'eval_doc_list.txt')
sys.path.insert(0, BACKEND)

from dotenv import load_dotenv
load_dotenv(os.path.join(BACKEND, '.env'))

from llm_client import generate_text

with open(os.path.join(ROOT, 'project_hierarchy.md'), encoding='utf-8') as f:
    HIERARCHY = f.read()

# USD per 1M tokens (input, output) at list prices.
PRICING = {
    'gpt-4o-mini-2024-07-18': (0.15, 0.60),
    'gpt-4.1-mini':           (0.40, 1.60),
    'gpt-5.2':                (1.25, 10.00),
}

MODELS = list(PRICING.keys())
N_DOCS = 3   # documents sampled per backbone

SYSTEM_PROMPT = (
    "You are a PMO knowledge graph and information analyst AI. "
    "Analyse [New Sources] and extract bracket-enclosed project names "
    "and extract project-centred information.\n\n"
    "### Output Format (STRICT JSON):\n"
    "{\n"
    "  \"extracted_data\": {\n"
    "    \"[example-project]\": \"summary\"\n"
    "  },\n"
    "  \"graph\": { \"nodes\": [], \"edges\": [] }\n"
    "}"
)


def load_docs(n):
    with open(EVAL_LIST, encoding='utf-8') as f:
        names = [l.strip() for l in f if l.strip()]
    # Evenly spaced sample across the corpus for length/format diversity
    step = max(1, len(names) // n)
    picked = names[::step][:n]
    docs = []
    for fname in picked:
        p = os.path.join(RAW_DIR, fname)
        if os.path.exists(p):
            with open(p, encoding='utf-8') as f:
                docs.append((fname, f.read()))
    return docs


def usd_cost(model, prompt_tok, completion_tok):
    pin, pout = PRICING[model]
    return (prompt_tok or 0) / 1e6 * pin + (completion_tok or 0) / 1e6 * pout


def main():
    docs = load_docs(N_DOCS)
    print(f"[INFO] {len(docs)} documents sampled for latency/cost benchmark\n")

    results = {}
    for model in MODELS:
        os.environ['LLM_MODEL_NAME'] = model
        print(f"{'='*64}\n  {model}\n{'='*64}")
        rows = []
        for fname, text in docs:
            body = text[:40000]
            user_content = (
                f"### [Project Hierarchy]\n{HIERARCHY}\n\n"
                f"### [New Sources]\n--- {fname} ---\n{body}\n\n"
                "Return ONLY JSON without any additional explanation."
            )
            content, meta = generate_text(
                SYSTEM_PROMPT, user_content,
                temperature=0.1, max_tokens=4096, return_meta=True)

            cost = usd_cost(model, meta['prompt_tokens'], meta['completion_tokens'])
            rows.append({
                'doc': fname,
                'latency_s': meta['latency_s'],
                'prompt_tokens': meta['prompt_tokens'],
                'completion_tokens': meta['completion_tokens'],
                'reasoning_tokens': meta['reasoning_tokens'],
                'usd_cost': round(cost, 6),
                'error': meta['error'],
            })
            print(f"  {fname[:44]:<44} {meta['latency_s']:>7.2f}s  "
                  f"in={meta['prompt_tokens']:<6} out={meta['completion_tokens']:<5} "
                  f"reason={meta['reasoning_tokens']}  ${cost:.5f}")

        ok = [r for r in rows if not r['error'] and r['latency_s'] is not None]
        if ok:
            lat = [r['latency_s'] for r in ok]
            costs = [r['usd_cost'] for r in ok]
            summary = {
                'n': len(ok),
                'latency_mean_s': round(statistics.mean(lat), 2),
                'latency_median_s': round(statistics.median(lat), 2),
                'latency_max_s': round(max(lat), 2),
                'usd_per_doc_mean': round(statistics.mean(costs), 6),
                'reasoning_tokens_mean': round(statistics.mean(
                    [r['reasoning_tokens'] or 0 for r in ok]), 1),
            }
            print(f"\n  mean latency {summary['latency_mean_s']}s | "
                  f"median {summary['latency_median_s']}s | "
                  f"${summary['usd_per_doc_mean']:.5f}/doc "
                  f"(Stage-2 call only)\n")
        else:
            summary = {'n': 0}
            print("  [WARN] no successful calls\n")

        results[model] = {'summary': summary, 'per_doc': rows}

    out = os.path.join(ROOT, 'experiments', 'results_latency_cost.json')
    with open(out, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"[DONE] -> experiments/results_latency_cost.json")

    print(f"\n{'Backbone':<28}{'mean lat':>10}{'median':>9}{'$/doc':>11}{'reason tok':>12}")
    print('-' * 70)
    for m in MODELS:
        s = results[m]['summary']
        if s.get('n'):
            print(f"{m:<28}{s['latency_mean_s']:>9.2f}s{s['latency_median_s']:>8.2f}s"
                  f"{s['usd_per_doc_mean']:>11.5f}{s['reasoning_tokens_mean']:>12.0f}")


if __name__ == '__main__':
    main()

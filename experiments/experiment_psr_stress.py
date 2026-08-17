"""
PSR Stress Test
===============
Purpose: Even when repair is unnecessary under normal conditions (temp=0.1),
     demonstrate its value under production edge cases (high temperature, truncated input)
     for the Multi-Strategy Repair Pipeline (C2).

Test conditions:
  ST1 — High Temperature (temp=0.7): simulates unstable LLM output
  ST2 — Truncated Input (50% cut): simulates context overflow with long documents
  ST3 — Combined (temp=0.7 + 50% cut): worst-case scenario

Compare Full system vs B3 (single-shot parsing) PSR under each condition
"""

import sys, os, json, re

if sys.platform == 'win32' and hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')

ROOT    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BACKEND = os.path.join(ROOT, 'backend')
RAW_DIR = os.path.join(BACKEND, 'raw')
sys.path.insert(0, BACKEND)

from dotenv import load_dotenv
load_dotenv(os.path.join(BACKEND, '.env'))

from wiki_manager import (
    _strip_llm_wrapper, _sanitize_control_chars, _aggressive_string_repair,
    _fix_structural_errors, _close_truncated_json, _regex_salvage
)
from llm_client import generate_text

HIERARCHY_PATH = os.path.join(ROOT, 'project_hierarchy.md')
EVAL_LIST      = os.path.join(ROOT, 'experiments', 'eval_doc_list.txt')

with open(HIERARCHY_PATH, 'r', encoding='utf-8') as f:
    HIERARCHY = f.read()

# 10 stress-test documents (half of the eval set)
with open(EVAL_LIST, 'r', encoding='utf-8') as f:
    eval_docs = [l.strip() for l in f if l.strip()]
STRESS_DOCS = eval_docs[:10]

MODEL_PLAN = [
    ('gpt-4o-mini-2024-07-18', 1),
    ('gpt-4.1-mini', 1),
    ('gpt-5.2', 1),  # already a 10-doc subset; no further stride
]
# NOTE: gpt-5.2 (a reasoning model) ignores the `temperature` parameter
# entirely (llm_client.py omits it from the payload for reasoning models),
# so ST1/ST3 ("high temperature") are effectively no-ops for that arm —
# only the ST2 truncation manipulation is meaningful for gpt-5.2. Flagged
# in the paper's results interpretation, not treated as a bug.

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


# ── Parsers ──────────────────────────────────────────────────────
def robust_parse(raw_text):
    text = _strip_llm_wrapper(raw_text)
    start = text.find('{')
    if start == -1:
        result = _regex_salvage(raw_text)
        return (result, 'S5_no_obj') if result else (None, 'FAIL')
    end = text.rfind('}')
    j = text[start:end+1] if end > start else text[start:]

    for label, fn in [
        ('S1',  lambda t: json.loads(t, strict=False)),
        ('S2',  lambda t: json.loads(_sanitize_control_chars(t))),
        ('S2b', lambda t: json.loads(_aggressive_string_repair(t))),
        ('S3',  lambda t: json.loads(_fix_structural_errors(_sanitize_control_chars(t)))),
        ('S3b', lambda t: json.loads(_fix_structural_errors(_aggressive_string_repair(t)))),
        ('S4',  lambda t: json.loads(_close_truncated_json(_fix_structural_errors(_sanitize_control_chars(t))))),
        ('S4b', lambda t: json.loads(_close_truncated_json(_fix_structural_errors(_aggressive_string_repair(t))))),
    ]:
        try:
            return fn(j), label
        except json.JSONDecodeError:
            pass

    result = _regex_salvage(raw_text)
    return (result, 'S5') if result else (None, 'FAIL')


def b3_parse(raw_text):
    text = _strip_llm_wrapper(raw_text)
    start = text.find('{')
    if start == -1:
        return None, 'FAIL_no_obj'
    end = text.rfind('}')
    j = text[start:end+1] if end > start else text[start:]
    try:
        return json.loads(j, strict=False), 'S1'
    except json.JSONDecodeError as e:
        return None, f'FAIL:{str(e)[:60]}'


# ── Run one condition ─────────────────────────────────────────────
def run_condition(label, temperature, truncate_ratio):
    print(f"\n  {'─'*54}")
    print(f"  Condition: {label}  (temp={temperature}, truncate={truncate_ratio:.0%})")
    print(f"  {'─'*54}")

    strategy_counts = {}
    full_ok = b3_ok = total = 0
    rescued = []   # full OK but b3 FAIL

    for fname in STRESS_DOCS:
        fpath = os.path.join(RAW_DIR, fname)
        if not os.path.exists(fpath):
            continue

        with open(fpath, 'r', encoding='utf-8') as f:
            text = f.read()

        # Truncate input
        max_len = int(len(text) * truncate_ratio)
        text = text[:max_len]

        user_content = (
            f"### [Project Hierarchy]\n{HIERARCHY}\n\n"
            f"### [New Sources]\n--- {fname[:40]} ---\n{text}\n\n"
            "Return ONLY JSON without any additional explanation."
        )

        try:
            # max_tokens=8192 matches production's real extract_info_only
            # budget (see experiment_psr.py); this script previously used
            # half that, inflating stress-condition failures.
            raw = generate_text(SYSTEM_PROMPT, user_content,
                                temperature=temperature, max_tokens=8192)
        except Exception as e:
            print(f"    [LLM ERR] {fname[:40]}: {e}")
            continue

        total += 1
        full_r, full_s = robust_parse(raw)
        b3_r,   b3_s   = b3_parse(raw)

        strategy_counts[full_s] = strategy_counts.get(full_s, 0) + 1
        if full_r: full_ok += 1
        if b3_r:   b3_ok  += 1
        if full_r and not b3_r:
            rescued.append({'doc': fname[:45], 'strategy': full_s,
                            'b3_err': b3_s[:50]})

        sym_full = f"[OK:{full_s}]" if full_r else "[FAIL]"
        sym_b3   = "[OK]"          if b3_r   else f"[FAIL:{b3_s[:30]}]"
        print(f"    {fname[:42]}")
        print(f"      Full:{sym_full:15s}  B3:{sym_b3}")

    full_psr = full_ok / total * 100 if total else 0
    b3_psr   = b3_ok   / total * 100 if total else 0
    diff     = full_psr - b3_psr

    print(f"\n    Full PSR: {full_ok}/{total} = {full_psr:.1f}%")
    print(f"    B3   PSR: {b3_ok}/{total}  = {b3_psr:.1f}%")
    print(f"    Repair saves: +{diff:.1f}pp  ({len(rescued)} docs rescued)")

    if rescued:
        print(f"    Rescued cases:")
        for r in rescued:
            print(f"      [{r['strategy']}] {r['doc']}")
            print(f"             B3 err: {r['b3_err']}")

    strat_summary = {k: v for k, v in strategy_counts.items() if v > 0}
    return {
        'condition': label,
        'temperature': temperature,
        'truncate_ratio': truncate_ratio,
        'total': total,
        'full_psr': round(full_psr, 1),
        'b3_psr': round(b3_psr, 1),
        'improvement_pp': round(diff, 1),
        'rescued_count': len(rescued),
        'strategy_breakdown': strat_summary,
        'rescued_cases': rescued
    }


# ── Main ─────────────────────────────────────────────────────────
def run_stress_for_model(model_name, tag):
    os.environ['LLM_MODEL_NAME'] = model_name
    print(f"\n{'='*60}")
    print(f"  PSR Stress Test — model={model_name}  ({len(STRESS_DOCS)} docs x 3 conditions)")
    print(f"{'='*60}")

    results = []

    # ST1: High Temperature
    results.append(run_condition(
        label='ST1 — High Temp',
        temperature=0.7,
        truncate_ratio=1.0
    ))

    # ST2: Truncated Input (50%)
    results.append(run_condition(
        label='ST2 — 50% Truncation',
        temperature=0.1,
        truncate_ratio=0.5
    ))

    # ST3: Combined worst case
    results.append(run_condition(
        label='ST3 — High Temp + 50% Trunc',
        temperature=0.7,
        truncate_ratio=0.5
    ))

    # ── Summary table ─────────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"  STRESS TEST SUMMARY")
    print(f"{'='*60}")
    print(f"  {'Condition':<30} {'Full PSR':>9} {'B3 PSR':>8} {'Saved':>7}")
    print(f"  {'-'*55}")

    # Baseline (normal conditions, from psr results)
    psr_path = os.path.join(ROOT, 'experiments', f'results_psr_{tag}.json')
    if os.path.exists(psr_path):
        with open(psr_path, encoding='utf-8') as f:
            baseline = json.load(f)
        b_full = baseline['summary']['full_psr']
        b_b3   = baseline['summary']['b3_psr']
        print(f"  {'Baseline (temp=0.1, full input)':<30} {b_full:>8.1f}% {b_b3:>7.1f}% {'0':>6}")

    for r in results:
        rescued_str = f"+{r['rescued_count']}docs" if r['rescued_count'] else "0"
        print(f"  {r['condition']:<30} {r['full_psr']:>8.1f}% {r['b3_psr']:>7.1f}% {rescued_str:>7}")

    # Save
    out = os.path.join(ROOT, 'experiments', f'results_psr_stress_{tag}.json')
    with open(out, 'w', encoding='utf-8') as f:
        json.dump({'model': model_name, 'conditions': results}, f, ensure_ascii=False, indent=2)
    print(f"\n  Results saved -> experiments/results_psr_stress_{tag}.json")
    print(f"{'='*60}\n")
    return results


def main():
    all_results = {}
    for model_name, _ in MODEL_PLAN:
        tag = model_name.replace('.', '').replace('-', '_')
        all_results[model_name] = run_stress_for_model(model_name, tag)

    combined = os.path.join(ROOT, 'experiments', 'results_psr_stress.json')
    with open(combined, 'w', encoding='utf-8') as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)
    print(f"\n[DONE] Combined -> experiments/results_psr_stress.json")


if __name__ == '__main__':
    main()

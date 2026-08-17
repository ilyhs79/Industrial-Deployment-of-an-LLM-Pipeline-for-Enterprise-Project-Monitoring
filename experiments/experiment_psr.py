"""
Experiment: JSON Parse Success Rate (PSR)
=========================================
Compares:
  - Full system  : robust_parse_json() with multi-strategy repair (S1~S5)
  - B3 baseline  : json.loads(strict=False) only, no repair

Measures:
  - Per-strategy success count (how many docs were saved by each strategy)
  - Overall PSR for Full vs B3
  - Failure mode breakdown

Usage:
  python experiments/experiment_psr.py
"""

import sys
import os
import json
import re

# ── Path setup ───────────────────────────────────────────────────
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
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

# ── Config ───────────────────────────────────────────────────────
HIERARCHY_PATH = os.path.join(ROOT, 'project_hierarchy.md')

MODEL_PLAN = [
    ('gpt-4o-mini-2024-07-18', 1),
    ('gpt-4.1-mini', 1),
    ('gpt-5.2', 3),
]

# ── Load hierarchy ───────────────────────────────────────────────
with open(HIERARCHY_PATH, 'r', encoding='utf-8') as f:
    HIERARCHY = f.read()

# ── Collect raw documents (20 docs from eval_doc_list.txt) ─────
EVAL_LIST = os.path.join(ROOT, 'experiments', 'eval_doc_list.txt')

def load_raw_docs():
    # Use only the 20 docs listed in eval_doc_list.txt if it exists
    if os.path.exists(EVAL_LIST):
        with open(EVAL_LIST, 'r', encoding='utf-8') as f:
            selected = [line.strip() for line in f if line.strip()]
    else:
        selected = None

    docs = []
    target = set(selected) if selected else None

    for fname in sorted(os.listdir(RAW_DIR)):
        if target and fname not in target:
            continue
        fpath = os.path.join(RAW_DIR, fname)
        if not os.path.isfile(fpath) or fname.endswith('.csv'):
            continue
        try:
            with open(fpath, 'r', encoding='utf-8') as f:
                text = f.read()
            docs.append({'title': fname, 'text': text, 'path': fpath})
        except Exception as e:
            print(f"[WARN] Could not read {fname}: {e}", file=sys.stderr)

    print(f"[INFO] {len(docs)} evaluation documents loaded (from eval_doc_list.txt)")
    return docs

# ── System prompt for extraction ─────────────────────────────────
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

def build_user_content(doc):
    text = doc['text']
    if len(text) > 40000:
        text = text[:40000] + "\n... [truncated]"
    return (
        f"### [Project Hierarchy]\n{HIERARCHY}\n\n"
        f"### [New Sources]\n--- {doc['title']} ---\n{text}\n\n"
        "Return ONLY JSON without any additional explanation."
    )

# ── Full system parser (instrumented) ────────────────────────────
def robust_parse_json_instrumented(raw_text):
    """
    Same as wiki_manager.robust_parse_json but returns which strategy succeeded.
    Returns: (parsed_dict, strategy_name) or (None, 'FAIL')
    """
    text = _strip_llm_wrapper(raw_text)
    start = text.find('{')
    if start == -1:
        result = _regex_salvage(raw_text)
        if result:
            return result, 'S5_no_object'
        return None, 'FAIL_no_object'

    end = text.rfind('}')
    json_text = text[start:end + 1] if end > start else text[start:]

    # S1
    try:
        return json.loads(json_text, strict=False), 'S1'
    except json.JSONDecodeError:
        pass

    # S2
    try:
        return json.loads(_sanitize_control_chars(json_text)), 'S2'
    except json.JSONDecodeError:
        pass

    # S2b
    try:
        return json.loads(_aggressive_string_repair(json_text)), 'S2b'
    except json.JSONDecodeError:
        pass

    # S3
    try:
        return json.loads(_fix_structural_errors(_sanitize_control_chars(json_text))), 'S3'
    except json.JSONDecodeError:
        pass

    # S3b
    try:
        return json.loads(_fix_structural_errors(_aggressive_string_repair(json_text))), 'S3b'
    except json.JSONDecodeError:
        pass

    # S4
    try:
        return json.loads(_close_truncated_json(_fix_structural_errors(
            _sanitize_control_chars(json_text)))), 'S4'
    except json.JSONDecodeError:
        pass

    # S4b
    try:
        return json.loads(_close_truncated_json(_fix_structural_errors(
            _aggressive_string_repair(json_text)))), 'S4b'
    except json.JSONDecodeError:
        pass

    # S5
    result = _regex_salvage(raw_text)
    if result:
        return result, 'S5'

    return None, 'FAIL'


def b3_parse(raw_text):
    """B3 baseline: single-shot json.loads only."""
    text = _strip_llm_wrapper(raw_text)
    start = text.find('{')
    if start == -1:
        return None, 'FAIL_no_object'
    end = text.rfind('}')
    json_text = text[start:end + 1] if end > start else text[start:]
    try:
        return json.loads(json_text, strict=False), 'S1'
    except json.JSONDecodeError as e:
        return None, f'FAIL: {str(e)[:80]}'


# ── Main experiment ───────────────────────────────────────────────
def run_psr_for_model(model_name, docs, tag):
    os.environ['LLM_MODEL_NAME'] = model_name
    print(f"\n{'='*60}")
    print(f"  PSR Experiment — model={model_name}  docs={len(docs)}")
    print(f"{'='*60}\n")

    results = []
    strategy_counts = {
        'S1': 0, 'S2': 0, 'S2b': 0, 'S3': 0, 'S3b': 0,
        'S4': 0, 'S4b': 0, 'S5': 0, 'S5_no_object': 0,
        'FAIL': 0, 'FAIL_no_object': 0
    }
    b3_success = 0
    b3_fail = 0

    for i, doc in enumerate(docs):
        print(f"[{i+1}/{len(docs)}] {doc['title'][:60]}")

        user_content = build_user_content(doc)

        # Call LLM
        # max_tokens=8192 matches wiki_manager.py's real extract_info_only
        # budget (the shared generate_text call site) -- an earlier version
        # of this script used 4096, half the real production ceiling, which
        # inflated single-shot (B3) failures that don't occur in deployment.
        try:
            raw_response = generate_text(
                system_prompt=SYSTEM_PROMPT,
                user_content=user_content,
                temperature=0.1,
                max_tokens=8192
            )
        except Exception as e:
            print(f"  [LLM ERROR] {e}")
            results.append({
                'doc': doc['title'],
                'llm_error': str(e),
                'full_strategy': 'LLM_ERROR',
                'b3_success': False
            })
            continue

        # Full system parse
        full_parsed, full_strategy = robust_parse_json_instrumented(raw_response)
        strategy_counts[full_strategy] = strategy_counts.get(full_strategy, 0) + 1

        # B3 parse (same response)
        b3_parsed, b3_strategy = b3_parse(raw_response)
        if b3_parsed is not None:
            b3_success += 1
        else:
            b3_fail += 1

        result = {
            'doc': doc['title'],
            'full_success': full_parsed is not None,
            'full_strategy': full_strategy,
            'b3_success': b3_parsed is not None,
            'b3_fail_reason': b3_strategy if b3_parsed is None else None,
            'response_length': len(raw_response)
        }
        results.append(result)

        status_full = f"✅ {full_strategy}" if full_parsed else "❌ FAIL"
        status_b3  = "✅ S1" if b3_parsed else f"❌ {b3_strategy[:40]}"
        print(f"  Full: {status_full}  |  B3: {status_b3}")

    # ── Summary ──────────────────────────────────────────────────
    total = len([r for r in results if 'llm_error' not in r])
    full_success = sum(1 for r in results if r.get('full_success'))
    full_psr = full_success / total * 100 if total else 0
    b3_psr = b3_success / total * 100 if total else 0
    improvement = full_psr - b3_psr

    print(f"\n{'='*60}")
    print(f"  RESULTS SUMMARY")
    print(f"{'='*60}")
    print(f"  Total LLM calls (excluding errors): {total}")
    print(f"")
    print(f"  Full system PSR : {full_success}/{total} = {full_psr:.1f}%")
    print(f"  B3 baseline PSR : {b3_success}/{total} = {b3_psr:.1f}%")
    print(f"  Improvement     : +{improvement:.1f}pp")
    print(f"")
    print(f"  Strategy breakdown (Full system):")
    for strategy, count in sorted(strategy_counts.items(), key=lambda x: -x[1]):
        if count > 0:
            print(f"    {strategy:15s}: {count} docs")

    # Failure mode analysis
    failed_b3_only = [
        r for r in results
        if r.get('full_success') and not r.get('b3_success')
    ]
    if failed_b3_only:
        print(f"\n  Docs rescued by repair (B3 fails, Full succeeds): {len(failed_b3_only)}")
        for r in failed_b3_only:
            print(f"    - {r['doc'][:50]}")
            print(f"      Rescued by: {r['full_strategy']}")
            print(f"      B3 error  : {r.get('b3_fail_reason','')[:60]}")

    # ── Save results ─────────────────────────────────────────────
    summary = {
        'total_calls': total,
        'full_psr': round(full_psr, 2),
        'b3_psr': round(b3_psr, 2),
        'improvement_pp': round(improvement, 2),
        'strategy_counts': strategy_counts
    }
    out_path = os.path.join(ROOT, 'experiments', f'results_psr_{tag}.json')
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump({'model': model_name, 'summary': summary, 'per_doc': results}, f, ensure_ascii=False, indent=2)
    print(f"\n  Results saved -> experiments/results_psr_{tag}.json")
    print(f"{'='*60}\n")
    return summary


def run_psr_experiment():
    docs = load_raw_docs()
    if not docs:
        print("[ERROR] No documents found in raw/")
        return

    all_summaries = {}
    for model_name, stride in MODEL_PLAN:
        subset = docs[::stride] if stride > 1 else docs
        tag = model_name.replace('.', '').replace('-', '_')
        all_summaries[model_name] = run_psr_for_model(model_name, subset, tag)

    combined = os.path.join(ROOT, 'experiments', 'results_psr.json')
    with open(combined, 'w', encoding='utf-8') as f:
        json.dump(all_summaries, f, ensure_ascii=False, indent=2)
    print(f"\n[DONE] Combined -> experiments/results_psr.json")


if __name__ == '__main__':
    run_psr_experiment()

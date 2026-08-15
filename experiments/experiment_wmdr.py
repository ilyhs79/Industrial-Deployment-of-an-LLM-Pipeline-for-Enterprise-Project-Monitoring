"""
Experiment: Information Retention Rate (IRR) + Token Cost per Ingestion (TCI)
==============================================================================
Compares four memory strategies on real production documents:
  - Smart Merge  (C3, full system) : section-aware temporal merge
  - B4 Full Regen                  : always regenerate from scratch
  - B6 Sliding Window(k)           : keep only the k most recent weekly
                                      sections as context (k=2, k=4)
  - B7 Append-Only                 : never merge/dedup; naively concatenate
                                      freshly generated content onto history

Protocol (per project x doc x model):
  1. Ingest each document once  -> history_v1  (via smart merge)
  2. Ingest same document again under EACH strategy -> history_v2_<strategy>
  3. IRR = |S_v1 ∩ S_v2| / |S_v1|
  4. TCI = real input+output tokens per cycle (from API usage; falls back to
     a char/4 proxy only if usage metadata is unavailable for a call)

Runs across multiple backbone models. gpt-4o-mini and gpt-4.1-mini run on
the full eval_doc_list.txt; gpt-5.2 runs on a stratified subset (cost).

Usage:
  python experiments/experiment_wmdr.py
"""

import sys
import os
import json
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BACKEND = os.path.join(ROOT, 'backend')
RAW_DIR = os.path.join(BACKEND, 'raw')
sys.path.insert(0, BACKEND)

from dotenv import load_dotenv
load_dotenv(os.path.join(BACKEND, '.env'))

from wiki_manager import manage_wiki

EVAL_LIST = os.path.join(ROOT, 'experiments', 'eval_doc_list.txt')

# Top-level taxonomy (7 top-level categories from project_hierarchy.md)
PROJECTS = [
    '[Consumer]', '[Telephony]', '[Enterprise]', '[Automotive]',
    '[Platform]', '[Commerce]', '[Sunset]'
]

# Models: (name, doc_subset_stride). stride=1 -> full corpus; stride=3 -> ~1/3 subset.
MODEL_PLAN = [
    ('gpt-4o-mini-2024-07-18', 1),
    ('gpt-4.1-mini', 1),
    ('gpt-5.2', 3),
]

SLIDING_WINDOW_KS = [2, 4]


def load_raw_docs():
    if os.path.exists(EVAL_LIST):
        with open(EVAL_LIST, 'r', encoding='utf-8') as f:
            selected = [line.strip() for line in f if line.strip()]
    else:
        selected = None

    docs = []
    order = selected if selected else sorted(os.listdir(RAW_DIR))
    for fname in order:
        fpath = os.path.join(RAW_DIR, fname)
        if not os.path.isfile(fpath) or fname.endswith('.csv'):
            continue
        try:
            with open(fpath, 'r', encoding='utf-8') as f:
                text = f.read()
            date_match = re.search(r'(20\d{6})', fname)
            date_val = date_match.group(1) if date_match else None
            docs.append({'title': fname, 'text': text, 'lastModified': date_val})
        except Exception as e:
            print(f"[WARN] {fname}: {e}", file=sys.stderr)

    print(f"[INFO] {len(docs)} evaluation documents loaded (from eval_doc_list.txt)")
    return docs


def extract_segments(text, min_len=30):
    """Extract bullet segments from markdown text."""
    segs = []
    for line in text.split('\n'):
        line = line.strip()
        if line.startswith('-') or line.startswith('•'):
            clean = re.sub(r'^[-•]\s*', '', line).strip()
            if len(clean) >= min_len:
                segs.append(clean)
    return segs


def compute_irr(text_v1, text_v2):
    """IRR = |S_v1 ∩ S_v2| / |S_v1|. Higher = better (knowledge preserved)."""
    segs_v1 = set(extract_segments(text_v1))
    segs_v2 = set(extract_segments(text_v2))
    if not segs_v1:
        return 1.0, 0, 0
    retained = len(segs_v1 & segs_v2)
    return retained / len(segs_v1), retained, len(segs_v1)


# ── Section parsing (mirrors wiki_manager.py's parse_md/serialize_md) ──────
_HEADER_RE = re.compile(r'^\s*#+\s*\*?\*?\s*(20\d{2}년\s+\d{1,2}월\s+\d{1,2}주차)')
_DATE_RE = re.compile(r'(\d{4})년\s+(\d{1,2})월\s+(\d{1,2})주차')


def parse_sections(md_text):
    sections = {}
    current_header = None
    current_lines = []
    for line in md_text.split('\n'):
        m = _HEADER_RE.match(line)
        if m:
            if current_header:
                sections[current_header] = '\n'.join(current_lines).strip()
            current_header = '#### ' + m.group(1)
            current_lines = []
        else:
            if current_header is not None:
                current_lines.append(line)
    if current_header:
        sections[current_header] = '\n'.join(current_lines).strip()
    return sections


def _date_key(h):
    m = _DATE_RE.search(h)
    return (int(m.group(1)), int(m.group(2)), int(m.group(3))) if m else (0, 0, 0)


def serialize_sections(sections):
    ordered = sorted(sections.keys(), key=_date_key, reverse=True)
    return "\n\n".join(f"{h}\n{sections[h]}" for h in ordered).strip()


def truncate_to_last_k_weeks(md_text, k):
    """B6: keep only the k most recent weekly sections as prior context."""
    sections = parse_sections(md_text)
    if len(sections) <= k:
        return md_text
    ordered = sorted(sections.keys(), key=_date_key, reverse=True)[:k]
    return serialize_sections({h: sections[h] for h in ordered})


# ── Token accounting ────────────────────────────────────────────────────
def estimate_tci_proxy(text_input, text_output):
    """Fallback char-based proxy (used only if API usage metadata is missing)."""
    return (len(text_input) + len(text_output)) // 4


def sum_real_tokens(usage_list):
    """Sums real prompt+completion(+reasoning) tokens from generate_text's
    return_meta usage records. Returns None if no usable usage was recorded."""
    total = 0
    found = False
    for u in (usage_list or []):
        if not u:
            continue
        pt = u.get('prompt_tokens')
        ct = u.get('completion_tokens')
        rt = u.get('reasoning_tokens') or 0
        if pt is not None and ct is not None:
            total += pt + ct + rt
            found = True
    return total if found else None


def run_single_project_history(doc, project, wiki_state, strategy='smart_merge', k=None):
    """
    Runs generate_history_only for one project under a given memory strategy.
      smart_merge : pass wiki_state as-is (C3 full system)
      full_regen  : wipe existing history before the call (B4)
      sliding_k   : truncate wiki_state history to last-k weekly sections (B6)
    Returns (content, real_token_total_or_None). append_only (B7) is handled
    separately by the caller by reusing the full_regen ("fresh, no-context
    generation") call rather than issuing a duplicate API call.
    """
    history_key = f"wiki/{project}/{project}_history.md"
    ws = dict(wiki_state)

    if strategy == 'full_regen':
        ws[history_key] = ""
    elif strategy == 'sliding_k':
        ws[history_key] = truncate_to_last_k_weeks(ws.get(history_key, ""), k)
    # smart_merge: leave ws untouched

    result_str = manage_wiki(
        new_sources=[doc], wiki_state=ws, target_project=project,
        generate_history_only=True
    )
    content, tokens = '', None
    try:
        result = json.loads(result_str)
        files = result.get('files_to_update', [])
        if files:
            content = files[0].get('content', '')
        tokens = sum_real_tokens(result.get('_usage'))
    except Exception:
        pass

    return content, tokens


def run_wmdr_for_model(model_name, docs, tag):
    os.environ['LLM_MODEL_NAME'] = model_name
    print(f"\n{'='*70}\n  WMDR — model={model_name}  docs={len(docs)}  projects={len(PROJECTS)}\n{'='*70}\n")

    strategies = ['smart_merge', 'full_regen', 'append_only'] + \
                 [f'sliding_{k}' for k in SLIDING_WINDOW_KS]

    results = []
    for project in PROJECTS:
        print(f"\n── [{model_name}] Project: {project} ──")
        wiki_state = {}

        for doc in docs:
            print(f"  {doc['title'][:55]}")

            history_v1, tok_v1 = run_single_project_history(doc, project, wiki_state, strategy='smart_merge')
            history_key = f"wiki/{project}/{project}_history.md"
            wiki_state_after_v1 = {history_key: history_v1}

            row = {'project': project, 'doc': doc['title'], 'model': model_name}

            # Fresh, no-context generation is shared by full_regen (B4) and
            # append_only (B7) — they issue the SAME API call and differ only
            # in the merge policy applied to the result, so we call it once.
            fresh_content, fresh_tok = run_single_project_history(
                doc, project, wiki_state_after_v1, strategy='full_regen')
            prior_text = wiki_state_after_v1.get(history_key, "")
            append_only_content = (prior_text + "\n\n" + fresh_content).strip() if fresh_content else prior_text

            for strat in strategies:
                if strat == 'full_regen':
                    content, tok = fresh_content, fresh_tok
                elif strat == 'append_only':
                    # Reuses the full_regen call (same empty-context generation)
                    # to avoid a duplicate API call, but a real B7 deployment
                    # would still pay for that generation each cycle, so its
                    # reported TCI charges the same token cost as full_regen.
                    content, tok = append_only_content, fresh_tok
                elif strat.startswith('sliding_'):
                    k = int(strat.split('_')[1])
                    content, tok = run_single_project_history(
                        doc, project, wiki_state_after_v1, strategy='sliding_k', k=k)
                else:
                    content, tok = run_single_project_history(
                        doc, project, wiki_state_after_v1, strategy=strat)

                irr, retained, total_v1 = compute_irr(history_v1, content)
                tci = tok if tok is not None else estimate_tci_proxy(
                    wiki_state_after_v1.get(history_key, ""), content)

                row[strat] = {
                    'irr': round(irr, 4), 'retained_segments': retained,
                    'total_v1_segments': total_v1, 'tci_tokens': tci,
                    'tci_is_real': tok is not None
                }
                print(f"    {strat:<14} IRR: {irr:6.1%}  TCI: {tci:>6,} "
                      f"{'(real)' if tok is not None else '(proxy)'}")

            results.append(row)
            wiki_state = wiki_state_after_v1

    # ── Summary ──────────────────────────────────────────────────
    summary = {}
    if results:
        for strat in strategies:
            irrs = [r[strat]['irr'] for r in results]
            tcis = [r[strat]['tci_tokens'] for r in results]
            summary[strat] = {
                'avg_irr': round(sum(irrs) / len(irrs), 4),
                'avg_tci_tokens': round(sum(tcis) / len(tcis)),
            }
        for strat in strategies:
            kpt = summary[strat]['avg_irr'] / summary[strat]['avg_tci_tokens'] \
                if summary[strat]['avg_tci_tokens'] else 0
            summary[strat]['kpt'] = round(kpt, 8)

        print(f"\n{'='*70}\n  SUMMARY — {model_name}\n{'='*70}")
        for strat in strategies:
            s = summary[strat]
            print(f"  {strat:<14} IRR={s['avg_irr']:.1%}  TCI={s['avg_tci_tokens']:,}  KpT={s['kpt']:.6f}")

    out_path = os.path.join(ROOT, 'experiments', f'results_irr_tci_{tag}.json')
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump({'model': model_name, 'summary': summary, 'per_doc': results}, f, ensure_ascii=False, indent=2)
    print(f"\n  Results saved -> experiments/results_irr_tci_{tag}.json")
    return summary


def run_wmdr_experiment():
    all_docs = load_raw_docs()
    if not all_docs:
        print("[ERROR] No documents found in raw/")
        return

    all_summaries = {}
    for model_name, stride in MODEL_PLAN:
        docs = all_docs[::stride] if stride > 1 else all_docs
        tag = model_name.replace('.', '').replace('-', '_')
        all_summaries[model_name] = run_wmdr_for_model(model_name, docs, tag)

    combined_path = os.path.join(ROOT, 'experiments', 'results_irr_tci.json')
    with open(combined_path, 'w', encoding='utf-8') as f:
        json.dump(all_summaries, f, ensure_ascii=False, indent=2)
    print(f"\n[DONE] Combined cross-model summary -> experiments/results_irr_tci.json")


if __name__ == '__main__':
    run_wmdr_experiment()

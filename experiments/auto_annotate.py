"""
LLM-as-Annotator: Automated Gold Standard Generation
==========================================
Uses a different model family from the system backbone (GPT-4o-mini)
to avoid circular evaluation.

Output: experiments/annotation_results.json
      → can be used directly in experiment_pma_f1.py

Usage:
  1. Set ANTHROPIC_API_KEY env var or enter directly in the script
  2. python experiments/auto_annotate.py
"""

import sys, os, json, re, time

if sys.platform == 'win32' and hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')

import requests
import urllib3
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

ROOT    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BACKEND = os.path.join(ROOT, 'backend')
RAW_DIR = os.path.join(BACKEND, 'raw')
EVAL_LIST = os.path.join(ROOT, 'experiments', 'eval_doc_list.txt')
OUT_PATH  = os.path.join(ROOT, 'experiments', 'annotation_results.json')

sys.path.insert(0, BACKEND)
from dotenv import load_dotenv
load_dotenv(os.path.join(BACKEND, '.env'))

HIERARCHY_PATH = os.path.join(ROOT, 'project_hierarchy.md')
with open(HIERARCHY_PATH, 'r', encoding='utf-8') as f:
    HIERARCHY = f.read()

# ── Annotator model configuration ──────────────────────────────────
# This revision tests THREE system backbones (gpt-4o-mini, gpt-4.1-mini,
# gpt-5.2 — see experiment_wmdr.py MODEL_PLAN). The annotator must be
# strictly stronger than ALL of them to avoid circular evaluation.
# gpt-5.2-pro (a genuinely stronger, separate model) is NOT usable here:
# it 404s on /v1/chat/completions ("not a chat model" — it requires the
# separate /v1/responses API, which the rest of this codebase does not
# use). As a pragmatic compromise we instead use gpt-5.2 itself with
# reasoning_effort="high" (vs. the system arm's default effort), giving
# the annotator materially more inference-time compute than any system
# backbone. NOTE: for the gpt-5.2 *system* arm specifically this is the
# same underlying model as the annotator (not a different model family),
# so strict non-circularity is not fully preserved for that one
# comparison — flagged explicitly as a limitation in the paper.
LLM_API_URL    = os.environ.get("LLM_API_URL", "https://api.openai.com/v1/chat/completions")
LLM_API_KEY    = os.environ.get("LLM_API_KEY", "")
ANNOTATOR_MODEL = os.environ.get("ANNOTATOR_MODEL", "gpt-5.2")
ANNOTATOR_REASONING_EFFORT = os.environ.get("ANNOTATOR_REASONING_EFFORT", "high")
SYSTEM_MODEL    = os.environ.get("LLM_MODEL_NAME", "gpt-4o-mini-2024-07-18")
_ANNOTATOR_IS_REASONING = ANNOTATOR_MODEL.lower().startswith(("gpt-5", "o1", "o3", "o4"))

# ── Project categories (real production taxonomy; see project_hierarchy.md) ──
PROJECTS = [
    '[Consumer]', '[Telephony]', '[Enterprise]', '[Automotive]',
    '[Platform]', '[Commerce]', '[Sunset]'
]

# ── Annotation prompt ──────────────────────────────────────────────
# The [Project Hierarchy] block (see user_content in annotate_document)
# already injects the full real taxonomy tree, so Task 1 defers to it
# rather than re-stating a hardcoded (and previously incorrect/anonymised)
# category list here.
SYSTEM_PROMPT = """You are a PMO expert for an IT service organisation.
Analyse the given weekly report and perform two annotation tasks.

### Task 1: Project Mapping
Classify each item (paragraph/bullet) in the document into one of the 7
top-level categories given in the [Project Hierarchy] block below the
document. Use the bracketed top-level category name exactly as it appears
in the hierarchy (e.g. "[Consumer]"). If an item references only a
sub-task name, map it up to its top-level parent category.

### Task 2: Issue Extraction
Extract issues the PMO should attend to and assess their severity.
- BLOCKED: PMO intervention required / external blockage / decision fully stalled
- WARNING: team-manageable delay / potential risk / pending decision
- Not an issue: completed work / on-track progress

### Output Format (STRICT JSON)
{
  "task1": [
    {"item_num": 1, "summary": "Item summary (max 10 chars)", "project": "[Consumer]"},
    {"item_num": 2, "summary": "...", "project": "[Telephony]"}
  ],
  "task2": [
    {"issue_num": 1, "project": "[Consumer]", "summary": "Issue summary (30 chars)", "severity": "BLOCKED"},
    {"issue_num": 2, "project": "[Telephony]", "summary": "...", "severity": "WARNING"}
  ]
}"""


def annotate_document(doc_text, doc_title):
    """Annotate a single document using gpt-4o."""
    text = doc_text[:40000] if len(doc_text) > 40000 else doc_text

    user_content = (
        f"### [Project Hierarchy]\n{HIERARCHY}\n\n"
        f"### [Document Title]\n{doc_title}\n\n"
        f"### [Document Content]\n{text}\n\n"
        "Analyse the document above and perform Task 1 (project mapping) and Task 2 (issue extraction).\n"
        "Return ONLY JSON without any explanation."
    )

    payload = {
        "model": ANNOTATOR_MODEL,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",   "content": user_content}
        ],
    }
    if _ANNOTATOR_IS_REASONING:
        # "high" reasoning effort on long real documents can consume many
        # thousands of hidden reasoning tokens before any visible content is
        # emitted; too tight a budget here silently truncates to empty output.
        payload["max_completion_tokens"] = 20000
        payload["reasoning_effort"] = ANNOTATOR_REASONING_EFFORT
    else:
        payload["temperature"] = 0.1
        payload["max_tokens"] = 4096
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {LLM_API_KEY}"
    }
    is_internal = "internal" in LLM_API_URL
    resp = requests.post(LLM_API_URL, headers=headers, json=payload,
                         verify=not is_internal, timeout=300)
    resp.raise_for_status()
    raw = resp.json()['choices'][0]['message']['content'].strip()

    # Parse JSON
    raw = re.sub(r'^```(?:json)?\s*', '', raw)
    raw = re.sub(r'\s*```$', '', raw)
    start = raw.find('{')
    end   = raw.rfind('}')
    if start == -1 or end == -1:
        raise ValueError(f"JSON not found: {raw[:200]}")

    return json.loads(raw[start:end+1])


def run():
    # Check API key
    if not LLM_API_KEY or LLM_API_KEY == "your_llm_api_key_here":
        print("[ERROR] LLM_API_KEY is not set.")
        print("  Check LLM_API_KEY in backend/.env.")
        sys.exit(1)

    print(f"  System model   : {SYSTEM_MODEL}")
    print(f"  Annotator model: {ANNOTATOR_MODEL}  (using a stronger model)")

    # Evaluation documents 20 loaded
    with open(EVAL_LIST, 'r', encoding='utf-8') as f:
        eval_files = [l.strip() for l in f if l.strip()]

    print(f"\n{'='*60}")
    print(f"  LLM Annotator: {ANNOTATOR_MODEL}")
    print(f"  Documents: {len(eval_files)}")
    print(f"{'='*60}\n")

    # Load existing results (resume support after interruption)
    if os.path.exists(OUT_PATH):
        with open(OUT_PATH, 'r', encoding='utf-8') as f:
            existing = json.load(f)
        done_docs = {d['doc'] for d in existing.get('documents', [])}
        results = existing.get('documents', [])
        print(f"[RESUME] Existing results {len(done_docs)} loaded")
    else:
        done_docs = set()
        results = []

    total_t1 = total_t2 = 0

    for i, fname in enumerate(eval_files):
        if fname in done_docs:
            print(f"  [{i+1:02d}/{len(eval_files)}] SKIP (already done): {fname[:50]}")
            continue

        fpath = os.path.join(RAW_DIR, fname)
        if not os.path.exists(fpath):
            print(f"  [{i+1:02d}/{len(eval_files)}] SKIP (file not found): {fname[:50]}")
            continue

        with open(fpath, 'r', encoding='utf-8') as f:
            doc_text = f.read()

        print(f"  [{i+1:02d}/{len(eval_files)}] {fname[:55]}")

        try:
            annotation = annotate_document(doc_text, fname)

            t1 = annotation.get('task1', [])
            t2 = annotation.get('task2', [])
            total_t1 += len(t1)
            total_t2 += len(t2)

            results.append({
                'doc': fname,
                'annotator': ANNOTATOR_MODEL,
                'task1': t1,
                'task2': t2
            })

            print(f"         Task1: {len(t1)} items  Task2: {len(t2)} issues")

            # intermediate save (resume support)
            with open(OUT_PATH, 'w', encoding='utf-8') as f:
                json.dump({
                    'meta': {
                        'annotator_model': ANNOTATOR_MODEL,
                        'system_model': 'GPT-4o (internal)',
                        'total_docs': len(results)
                    },
                    'documents': results
                }, f, ensure_ascii=False, indent=2)

            time.sleep(0.5)  # rate limit

        except Exception as e:
            print(f"         [ERROR] {e}")
            continue

    # ── Final statistics ────────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"  Done: {len(results)}/{len(eval_files)} document annotations")
    print(f"  Total Task1 items: {total_t1}")
    print(f"  Total Task2 issues: {total_t2}")
    print(f"  Saved to: experiments/annotation_results.json")
    print(f"{'='*60}\n")

    # ── Per-project distribution statistics ─────────────────────────
    proj_counts = {p: 0 for p in PROJECTS}
    issue_counts = {'BLOCKED': 0, 'WARNING': 0}
    for doc in results:
        for item in doc.get('task1', []):
            p = item.get('project', '')
            if p in proj_counts:
                proj_counts[p] += 1
        for issue in doc.get('task2', []):
            s = issue.get('severity', '')
            if s in issue_counts:
                issue_counts[s] += 1

    print("  Task1 project distribution:")
    for p, c in proj_counts.items():
        bar = '█' * min(c // 2, 30)
        print(f"    {p:<22} {c:>4}  {bar}")

    print(f"\n  Task2 severity distribution:")
    print(f"    BLOCKED : {issue_counts['BLOCKED']}")
    print(f"    WARNING : {issue_counts['WARNING']}")


if __name__ == '__main__':
    run()

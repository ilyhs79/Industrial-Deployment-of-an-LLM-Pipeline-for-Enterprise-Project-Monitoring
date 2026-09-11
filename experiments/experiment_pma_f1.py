"""
Experiment: Project Mapping Accuracy (PMA) + Issue Extraction F1 (IE-F1)
=========================================================================
v2: revised metrics
  - PMA: item-level → document-level project set Precision/Recall/F1
  - IE-F1: regex → structured issue extraction from stage-4 dashboard output

Compares: Full system vs B2 (No Norm) vs B1 (No Decomp)
"""

import sys, os, json, re
from datetime import datetime, timedelta

if sys.platform == 'win32' and hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')

ROOT      = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BACKEND   = os.path.join(ROOT, 'backend')
RAW_DIR   = os.path.join(BACKEND, 'raw')
GOLD_PATH = os.path.join(ROOT, 'experiments', 'annotation_results.json')
sys.path.insert(0, BACKEND)

from dotenv import load_dotenv
load_dotenv(os.path.join(BACKEND, '.env'))

from wiki_manager import manage_wiki, robust_parse_json
from llm_client import generate_text

HIERARCHY_PATH = os.path.join(ROOT, 'project_hierarchy.md')
with open(HIERARCHY_PATH, 'r', encoding='utf-8') as f:
    HIERARCHY = f.read()

PROJECTS = [
    '[Line A]', '[Line B]', '[Line C]', '[Line D]',
    '[Line E]', '[Shared and Other]', '[Discontinued]'
]

MODEL_PLAN = [
    ('gpt-4o-mini-2024-07-18', 1),
    ('gpt-4.1-mini', 1),
    ('gpt-5.2', 3),
]

# Reviewer-identified bug: Stage 4 asks the model to filter history to "the
# most recent 14 days" relative to today's real date. Replaying a historical
# corpus (Jan-May 2026) long after the fact means every dashboard correctly
# reports nothing recent, regardless of extraction quality -- collapsing
# IE-F1 to a measure of the recency gate, not of the pipeline. We pin the
# reference date to shortly after each document's own week so the single
# week of history built from that document falls inside the 14-day window.
def reference_date_for(doc_title):
    m = re.search(r'(20\d{6})', doc_title)
    if not m:
        return None
    d = datetime.strptime(m.group(1), '%Y%m%d')
    return (d + timedelta(days=3)).strftime('%Y-%m-%d')

# ── Gold loader ───────────────────────────────────────────────────
def load_gold():
    with open(GOLD_PATH, 'r', encoding='utf-8') as f:
        return json.load(f)

# ── Full system: Stage 2 extraction ──────────────────────────────
def run_full_extraction(doc_text, doc_title):
    result_str = manage_wiki(
        new_sources=[{'title': doc_title, 'text': doc_text}],
        wiki_state={},
        extract_info_only=True
    )
    try:
        result = json.loads(result_str)
        return set(result.get('extracted_data', {}).keys())
    except Exception:
        return set()

# ── B2: No Entity Normalization ───────────────────────────────────
def run_b2_extraction(doc_text, doc_title):
    """Same extraction but skip _remap_extracted_data."""
    SYSTEM_PROMPT = (
        "You are a PMO information analyst. Analyse [New Sources] and extract "
        "bracket-enclosed project names from [Project Hierarchy].\n"
        "### Output Format (JSON):\n"
        "{\"extracted_data\": {\"[project-name]\": \"summary\"},"
        "\"graph\": {\"nodes\": [], \"edges\": []}}"
    )
    text = doc_text[:40000] if len(doc_text) > 40000 else doc_text
    user_content = (
        f"### [Project Hierarchy]\n{HIERARCHY}\n\n"
        f"### [New Sources]\n--- {doc_title} ---\n{text}\n\n"
        "Return ONLY JSON."
    )
    # 8192 matches wiki_manager.py's real extract_info_only budget. B2 is an
    # ablation of normalisation only; holding it to a smaller budget than the
    # full system would confound it with the token-budget artifact of
    # \S{results}.
    raw = generate_text(SYSTEM_PROMPT, user_content, temperature=0.1, max_tokens=8192)
    try:
        result = robust_parse_json(raw)
        # Return RAW keys WITHOUT normalization
        return set(result.get('extracted_data', {}).keys())
    except Exception:
        return set()

# ── B1: No Decomposition ──────────────────────────────────────────
def run_b1_extraction(doc_text, doc_title):
    """Skip Stage2; run per-project history directly from raw doc."""
    found_projects = set()
    for proj in PROJECTS:
        result_str = manage_wiki(
            new_sources=[{'title': doc_title, 'text': doc_text}],
            wiki_state={},
            target_project=proj,
            generate_history_only=True
            # no extracted_context → full doc used directly (B1)
        )
        try:
            result = json.loads(result_str)
            files = result.get('files_to_update', [])
            if files and files[0].get('content', '').strip():
                found_projects.add(proj)
        except Exception:
            pass
    return found_projects

# ── Issue extraction from dashboard ──────────────────────────────
ISSUE_EXTRACT_PROMPT = """Extract the issue list from the wiki dashboard markdown.
Look in the ## Issue Details section or > [!IMPORTANT] callout block.

Output Format (JSON):
{
  "issues": [
    {"project": "[project-name]", "summary": "issue summary (30 chars)", "severity": "BLOCKED or WARNING"}
  ]
}"""

def extract_issues_from_dashboard(dashboard_text, project):
    if not dashboard_text or not dashboard_text.strip():
        return []
    text = dashboard_text[:8000] if len(dashboard_text) > 8000 else dashboard_text
    user_content = (
        f"### [Project: {project}]\n"
        f"### [Dashboard Content]\n{text}\n\n"
        "Extract the issue list as JSON."
    )
    raw = generate_text(ISSUE_EXTRACT_PROMPT, user_content, temperature=0.1, max_tokens=1024)
    try:
        result = robust_parse_json(raw)
        issues = result.get('issues', [])
        for i in issues:
            i['project'] = project
        return issues
    except Exception:
        return []

def run_full_dashboard(doc_text, doc_title):
    """Full pipeline: extract → generate history → generate dashboard."""
    all_issues = []
    # Stage2: extract
    result_str = manage_wiki(
        new_sources=[{'title': doc_title, 'text': doc_text}],
        wiki_state={},
        extract_info_only=True
    )
    try:
        extracted = json.loads(result_str).get('extracted_data', {})
    except Exception:
        return []

    for proj, ctx in extracted.items():
        if proj not in PROJECTS:
            continue
        # Stage3: history
        hist_str = manage_wiki(
            new_sources=[{'title': doc_title, 'text': doc_text}],
            wiki_state={},
            target_project=proj,
            generate_history_only=True,
            extracted_context=ctx
        )
        try:
            hist = json.loads(hist_str).get('files_to_update', [{}])[0].get('content', '')
        except Exception:
            hist = ''
        if not hist.strip():
            continue
        # Stage4: dashboard
        dash_str = manage_wiki(
            new_sources=[],
            wiki_state={f"wiki/{proj}/{proj}_history.md": hist},
            target_project=proj,
            main_file_only=True,
            reference_date=reference_date_for(doc_title)
        )
        try:
            dash = json.loads(dash_str).get('files_to_update', [{}])[0].get('content', '')
        except Exception:
            dash = hist  # fallback to history
        issues = extract_issues_from_dashboard(dash, proj)
        all_issues.extend(issues)
    return all_issues

def run_b2_dashboard(doc_text, doc_title):
    """B2: same as full but no normalization in extraction."""
    all_issues = []
    SYSTEM_PROMPT = (
        "You are a PMO information analyst. Analyse [New Sources] and extract "
        "bracket-enclosed project names from [Project Hierarchy].\n"
        "### Output Format (JSON):\n"
        "{\"extracted_data\": {\"[project-name]\": \"summary\"},"
        "\"graph\": {\"nodes\": [], \"edges\": []}}"
    )
    text = doc_text[:40000] if len(doc_text) > 40000 else doc_text
    user_content = (
        f"### [Project Hierarchy]\n{HIERARCHY}\n\n"
        f"### [New Sources]\n--- {doc_title} ---\n{text}\n\nReturn ONLY JSON."
    )
    # 8192: same production-budget parity as run_b2_extraction above.
    raw = generate_text(SYSTEM_PROMPT, user_content, temperature=0.1, max_tokens=8192)
    try:
        extracted = robust_parse_json(raw).get('extracted_data', {})
    except Exception:
        return []

    for proj, ctx in extracted.items():
        # No normalization — use raw project key
        # Map to closest valid project if possible
        matched = next((p for p in PROJECTS if p.replace(' ','') in proj.replace(' ','')), None)
        if not matched:
            continue
        hist_str = manage_wiki(
            new_sources=[{'title': doc_title, 'text': doc_text}],
            wiki_state={},
            target_project=matched,
            generate_history_only=True
        )
        try:
            hist = json.loads(hist_str).get('files_to_update', [{}])[0].get('content', '')
        except Exception:
            hist = ''
        if not hist.strip():
            continue
        issues = extract_issues_from_dashboard(hist, matched)
        all_issues.extend(issues)
    return all_issues

# ── PMA: document-level project set F1 ───────────────────────────
def compute_pma_f1(gold_projects: set, pred_projects: set):
    """
    Document-level: precision, recall, F1 on project sets.
    gold_projects: set of project names from gold annotation
    pred_projects: set of project names extracted by system
    """
    # Normalize: strip whitespace + brackets
    def norm(s): return re.sub(r'\s+','',s.lower().strip('[]'))
    gold_n = {norm(p) for p in gold_projects}
    pred_n = {norm(p) for p in pred_projects}

    tp = len(gold_n & pred_n)
    fp = len(pred_n - gold_n)
    fn = len(gold_n - pred_n)
    p  = tp/(tp+fp) if (tp+fp) > 0 else 0.0
    r  = tp/(tp+fn) if (tp+fn) > 0 else 0.0
    f1 = 2*p*r/(p+r) if (p+r) > 0 else 0.0
    return round(p,4), round(r,4), round(f1,4)

# ── IE-F1: issue set matching ─────────────────────────────────────
def compute_ie_f1(gold_issues, pred_issues):
    if not gold_issues:
        return 0.0, 0.0, 0.0
    if not pred_issues:
        return 0.0, 0.0, 0.0
    def norm(s): return re.sub(r'\s+','',s.lower().strip('[]'))
    gold_set = [(norm(g['project']), g['severity']) for g in gold_issues]
    pred_set = [(norm(p.get('project','')), p.get('severity','')) for p in pred_issues]
    tp = sum(1 for p in pred_set if p in gold_set)
    fp = len(pred_set) - tp
    fn = len(gold_set) - tp
    pr = tp/(tp+fp) if (tp+fp)>0 else 0.0
    rc = tp/(tp+fn) if (tp+fn)>0 else 0.0
    f1 = 2*pr*rc/(pr+rc) if (pr+rc)>0 else 0.0
    return round(pr,4), round(rc,4), round(f1,4)

# ── B1: No Decomposition ─────────────────────────────────────────
def run_b1_pipeline(doc_text, doc_title):
    """
    B1: Feed full raw doc directly to per-project history generation.
    No Stage2 (global extraction) → cross-project contamination occurs.
    """
    found_projects = set()
    all_issues = []

    for proj in PROJECTS:
        # Generate history: feed full raw doc without extracted_context
        hist_str = manage_wiki(
            new_sources=[{'title': doc_title, 'text': doc_text}],
            wiki_state={},
            target_project=proj,
            generate_history_only=True
            # No extracted_context → B1 condition
        )
        try:
            hist = json.loads(hist_str).get('files_to_update', [{}])[0].get('content', '')
        except Exception:
            hist = ''

        if not hist.strip():
            continue

        found_projects.add(proj)

        # Generate dashboard
        dash_str = manage_wiki(
            new_sources=[],
            wiki_state={f"wiki/{proj}/{proj}_history.md": hist},
            target_project=proj,
            main_file_only=True,
            reference_date=reference_date_for(doc_title)
        )
        try:
            dash = json.loads(dash_str).get('files_to_update', [{}])[0].get('content', '')
        except Exception:
            dash = hist
        issues = extract_issues_from_dashboard(dash, proj)
        all_issues.extend(issues)

    return found_projects, all_issues


# ── Main ─────────────────────────────────────────────────────────
def run_for_model(model_name, documents, tag):
    os.environ['LLM_MODEL_NAME'] = model_name

    # B1-only mode: append B1 results if full/B2 already computed
    out_path = os.path.join(ROOT, 'experiments', f'results_pma_f1_v2_{tag}.json')
    b1_only = os.path.exists(out_path)

    print(f"\n{'='*60}")
    print(f"  PMA + IE-F1 — model={model_name}  docs={len(documents)}")
    if b1_only:
        print(f"  Mode: B1-only (appending to existing results)")
    print(f"{'='*60}\n")

    pma_results  = {'full': [], 'b2': [], 'b1': []}
    ief1_results = {'full': [], 'b2': [], 'b1': []}

    # Load existing results
    if b1_only:
        with open(out_path, encoding='utf-8') as f:
            prev = json.load(f)
        # Populate lists with prior full/B2 values (order irrelevant; averages used)
        n = len(documents)
        pma_results['full']  = [(prev['pma']['full']['P'],
                                  prev['pma']['full']['R'],
                                  prev['pma']['full']['F1'])] * n
        pma_results['b2']    = [(prev['pma']['b2']['P'],
                                  prev['pma']['b2']['R'],
                                  prev['pma']['b2']['F1'])] * n
        ief1_results['full'] = [prev['ie_f1']['full']] * n
        ief1_results['b2']   = [prev['ie_f1']['b2']]   * n

    for doc_entry in documents:
        doc_name   = doc_entry['doc']
        gold_task1 = doc_entry.get('task1', [])
        gold_task2 = doc_entry.get('task2', [])

        fpath = os.path.join(RAW_DIR, doc_name)
        if not os.path.exists(fpath):
            print(f"[SKIP] {doc_name}")
            continue

        with open(fpath, 'r', encoding='utf-8') as f:
            doc_text = f.read()

        # Gold project set for this document
        gold_projs = set(item['project'] for item in gold_task1
                         if item.get('project') and item['project'] != '[ambiguous]')

        print(f"Processing: {doc_name[:52]}")
        print(f"  Gold projects: {len(gold_projs)}  Gold issues: {len(gold_task2)}")

        if not b1_only:
            # ── Full system ──────────────────────────────────────
            full_projs  = run_full_extraction(doc_text, doc_name)
            fp, fr, ff1 = compute_pma_f1(gold_projs, full_projs)
            pma_results['full'].append((fp, fr, ff1))

            full_issues = run_full_dashboard(doc_text, doc_name)
            ip, ir, if1 = compute_ie_f1(gold_task2, full_issues)
            ief1_results['full'].append(if1)
            print(f"  Full  PMA P/R/F1: {fp:.2f}/{fr:.2f}/{ff1:.2f}  "
                  f"IE-F1: {if1:.3f}  (issues found: {len(full_issues)})")

            # ── B2: No Norm ──────────────────────────────────────
            b2_projs    = run_b2_extraction(doc_text, doc_name)
            b2p,b2r,b2f = compute_pma_f1(gold_projs, b2_projs)
            pma_results['b2'].append((b2p, b2r, b2f))

            b2_issues = run_b2_dashboard(doc_text, doc_name)
            bp, br, bf = compute_ie_f1(gold_task2, b2_issues)
            ief1_results['b2'].append(bf)
            print(f"  B2    PMA P/R/F1: {b2p:.2f}/{b2r:.2f}/{b2f:.2f}  "
                  f"IE-F1: {bf:.3f}  (issues found: {len(b2_issues)})")

        # ── B1: No Decomposition ──────────────────────────────────
        b1_projs, b1_issues = run_b1_pipeline(doc_text, doc_name)
        b1p,b1r,b1f = compute_pma_f1(gold_projs, b1_projs)
        pma_results['b1'].append((b1p, b1r, b1f))
        bp1, br1, bf1 = compute_ie_f1(gold_task2, b1_issues)
        ief1_results['b1'].append(bf1)
        print(f"  B1    PMA P/R/F1: {b1p:.2f}/{b1r:.2f}/{b1f:.2f}  "
              f"IE-F1: {bf1:.3f}  (issues found: {len(b1_issues)})")

    # ── Aggregate ─────────────────────────────────────────────────
    def avg_f1(triples): return sum(t[2] for t in triples)/len(triples) if triples else 0
    def avg_p(triples):  return sum(t[0] for t in triples)/len(triples) if triples else 0
    def avg_r(triples):  return sum(t[1] for t in triples)/len(triples) if triples else 0
    def avg(vals):       return sum(vals)/len(vals) if vals else 0

    print(f"\n{'='*60}")
    print(f"  RESULTS SUMMARY")
    print(f"{'='*60}")
    print(f"  {'System':<20} {'PMA-P':>7} {'PMA-R':>7} {'PMA-F1':>8} {'IE-F1':>8}")
    print(f"  {'-'*52}")
    for name, label in [('full','Full system'),
                         ('b1','B1 (No Decomp)'),
                         ('b2','B2 (No Norm)')]:
        if not pma_results[name]:
            continue
        pp = avg_p(pma_results[name])
        rr = avg_r(pma_results[name])
        ff = avg_f1(pma_results[name])
        ie = avg(ief1_results[name])
        print(f"  {label:<20} {pp:>7.1%} {rr:>7.1%} {ff:>8.1%} {ie:>8.3f}")

    # Save
    payload = {
        'model': model_name,
        'pma': {
            'full': {'P': avg_p(pma_results['full']),
                     'R': avg_r(pma_results['full']),
                     'F1': avg_f1(pma_results['full'])},
            'b1':   {'P': avg_p(pma_results['b1']),
                     'R': avg_r(pma_results['b1']),
                     'F1': avg_f1(pma_results['b1'])},
            'b2':   {'P': avg_p(pma_results['b2']),
                     'R': avg_r(pma_results['b2']),
                     'F1': avg_f1(pma_results['b2'])}
        },
        'ie_f1': {
            'full': avg(ief1_results['full']),
            'b1':   avg(ief1_results['b1']),
            'b2':   avg(ief1_results['b2'])
        }
    }
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print(f"\n  Results saved -> experiments/results_pma_f1_v2_{tag}.json")
    print(f"{'='*60}\n")
    return payload


def main():
    gold_data = load_gold()
    documents = gold_data.get('documents', [])

    all_results = {}
    for model_name, stride in MODEL_PLAN:
        docs = documents[::stride] if stride > 1 else documents
        tag = model_name.replace('.', '').replace('-', '_')
        all_results[model_name] = run_for_model(model_name, docs, tag)

    combined = os.path.join(ROOT, 'experiments', 'results_pma_f1_v2.json')
    with open(combined, 'w', encoding='utf-8') as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)
    print(f"\n[DONE] Combined -> experiments/results_pma_f1_v2.json")


if __name__ == '__main__':
    main()

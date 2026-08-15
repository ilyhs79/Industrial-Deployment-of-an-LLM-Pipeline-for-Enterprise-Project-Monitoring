"""
B5: Hybrid RAG Baseline (BM25 + Dense Embeddings, RRF fusion)
================================================================
Upgraded from the original TF-IDF-only baseline (see git history) after
R2 flagged it as "a very simple and weak RAG baseline... lacks embedding-based
or hybrid retrieval common in modern approaches."

  - Chunk evaluation documents (512 chars, 64-char overlap)
  - BM25 (rank_bm25) sparse retrieval  +  text-embedding-3-small dense retrieval
  - Reciprocal Rank Fusion (RRF) of the two rankings
  - Per-project query -> top-5 fused chunks -> LLM issue extraction

Runs across multiple backbone models (see MODEL_PLAN in experiment_wmdr.py
for the same full/subset split rationale).
"""

import sys, os, json, re, math

if sys.platform == 'win32' and hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')

import numpy as np
from rank_bm25 import BM25Okapi

ROOT      = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BACKEND   = os.path.join(ROOT, 'backend')
RAW_DIR   = os.path.join(BACKEND, 'raw')
GOLD_PATH = os.path.join(ROOT, 'experiments', 'annotation_results.json')
EVAL_LIST = os.path.join(ROOT, 'experiments', 'eval_doc_list.txt')
sys.path.insert(0, BACKEND)

from dotenv import load_dotenv
load_dotenv(os.path.join(BACKEND, '.env'))

from llm_client import generate_text, get_embedding
from wiki_manager import robust_parse_json

PROJECTS = [
    '[Consumer]', '[Telephony]', '[Enterprise]', '[Automotive]',
    '[Platform]', '[Commerce]', '[Sunset]'
]

MODEL_PLAN = [
    ('gpt-4o-mini-2024-07-18', 1),
    ('gpt-4.1-mini', 1),
    ('gpt-5.2', 3),
]

# ── Config ────────────────────────────────────────────────────────
CHUNK_SIZE    = 512
CHUNK_OVERLAP = 64
TOP_K         = 5
RRF_K         = 60  # standard RRF damping constant

# ── Chunking ──────────────────────────────────────────────────────
def chunk_text(text, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunks.append(text[start:end])
        start += chunk_size - overlap
    return chunks


def tokenize_ko(text):
    """Lightweight char-bigram tokenizer for BM25 over mixed Korean/English text
    (BM25's whitespace-token assumption underperforms on unspaced Hangul)."""
    text = re.sub(r'\s+', ' ', text.strip())
    return [text[i:i+2] for i in range(len(text) - 1)] or [text]


# ── Hybrid RAG index ─────────────────────────────────────────────
class HybridRAG:
    def __init__(self):
        self.chunks = []
        self.doc_ids = []
        self.bm25 = None
        self.embeddings = None  # np.array [n_chunks, dim]

    def index_documents(self, doc_list):
        print(f"  [RAG] Indexing {len(doc_list)} documents...")
        all_chunks, all_doc_ids = [], []
        for doc_name, text in doc_list:
            c = chunk_text(text)
            all_chunks.extend(c)
            all_doc_ids.extend([doc_name] * len(c))
        print(f"  [RAG] Total chunks: {len(all_chunks)}")

        self.chunks, self.doc_ids = all_chunks, all_doc_ids
        self.bm25 = BM25Okapi([tokenize_ko(c) for c in all_chunks])

        print(f"  [RAG] Fetching {len(all_chunks)} embeddings (text-embedding-3-small)...")
        vecs = []
        for i, c in enumerate(all_chunks):
            vecs.append(get_embedding(c))
            if (i + 1) % 50 == 0:
                print(f"    ...{i+1}/{len(all_chunks)}")
        self.embeddings = np.array(vecs, dtype=np.float32)
        norms = np.linalg.norm(self.embeddings, axis=1, keepdims=True)
        self.embeddings = self.embeddings / np.clip(norms, 1e-8, None)
        print(f"  [RAG] Hybrid index built. BM25 vocab-free (char-bigram); dense dim={self.embeddings.shape[1]}")

    def retrieve(self, query, top_k=TOP_K, filter_doc=None):
        doc_indices = [i for i, d in enumerate(self.doc_ids) if d == filter_doc] if filter_doc else list(range(len(self.chunks)))
        if not doc_indices:
            return []

        # BM25 ranking (restricted to filter_doc's chunks)
        bm25_scores_all = self.bm25.get_scores(tokenize_ko(query))
        bm25_ranked = sorted(doc_indices, key=lambda i: -bm25_scores_all[i])
        bm25_rank = {i: r for r, i in enumerate(bm25_ranked)}

        # Dense ranking (cosine sim, restricted to filter_doc's chunks)
        q_vec = np.array(get_embedding(query), dtype=np.float32)
        q_vec = q_vec / max(np.linalg.norm(q_vec), 1e-8)
        dense_scores = {i: float(np.dot(self.embeddings[i], q_vec)) for i in doc_indices}
        dense_ranked = sorted(doc_indices, key=lambda i: -dense_scores[i])
        dense_rank = {i: r for r, i in enumerate(dense_ranked)}

        # Reciprocal Rank Fusion
        rrf_scores = {}
        for i in doc_indices:
            rrf_scores[i] = 1.0 / (RRF_K + bm25_rank.get(i, len(doc_indices))) + \
                            1.0 / (RRF_K + dense_rank.get(i, len(doc_indices)))

        top = sorted(doc_indices, key=lambda i: -rrf_scores[i])[:top_k]
        return [(self.chunks[i], rrf_scores[i]) for i in top]


# ── Issue extraction prompt ───────────────────────────────────────
ISSUE_PROMPT = """From the following document chunks, '{project}' extract PMO issues related to the project.

Issue criteria:
- BLOCKED: PMO intervention required / external blockage / decision fully stalled
- WARNING: team-manageable delay / potential risk

Output Format (JSON):
{{
  "issues": [
    {{"project": "{project}", "summary": "issue summary (30 chars)", "severity": "BLOCKED or WARNING"}}
  ]
}}

If no relevant issues: {{"issues": []}}"""

def extract_issues_rag(rag, doc_name, project):
    query = f"{project} issue blocker delay risk problem"
    chunks = rag.retrieve(query, top_k=TOP_K, filter_doc=doc_name)
    if not chunks:
        return []

    context = "\n\n".join(f"[Chunk {i+1}]\n{c}" for i, (c, _) in enumerate(chunks))
    system_prompt = ISSUE_PROMPT.format(project=project)
    user_content = f"### [Retrieved Document Chunks]\n{context}\n\nReturn ONLY JSON."

    raw = generate_text(system_prompt, user_content, temperature=0.1, max_tokens=1024)
    try:
        result = robust_parse_json(raw)
        return result.get('issues', [])
    except Exception:
        return []

# ── IE-F1 ─────────────────────────────────────────────────────────
def compute_ie_f1(gold_issues, pred_issues):
    if not gold_issues or not pred_issues:
        return 0.0, 0.0, 0.0
    def norm(s): return re.sub(r'\s+', '', s.lower().strip('[]'))
    gold_set = [(norm(g['project']), g['severity']) for g in gold_issues]
    pred_set = [(norm(p.get('project','')), p.get('severity','')) for p in pred_issues]
    tp = sum(1 for p in pred_set if p in gold_set)
    fp = len(pred_set) - tp
    fn = len(gold_set) - tp
    pr = tp/(tp+fp) if (tp+fp) > 0 else 0.0
    rc = tp/(tp+fn) if (tp+fn) > 0 else 0.0
    f1 = 2*pr*rc/(pr+rc) if (pr+rc) > 0 else 0.0
    return round(pr, 4), round(rc, 4), round(f1, 4)

# ── Main ─────────────────────────────────────────────────────────
def load_eval_docs():
    with open(EVAL_LIST, 'r', encoding='utf-8') as f:
        eval_files = [l.strip() for l in f if l.strip()]
    doc_list = []
    for fname in eval_files:
        fpath = os.path.join(RAW_DIR, fname)
        if not os.path.exists(fpath):
            continue
        with open(fpath, 'r', encoding='utf-8') as f:
            text = f.read()
        doc_list.append((fname, text))
    return doc_list


def run_b5_for_model(model_name, doc_list, gold_map, tag):
    os.environ['LLM_MODEL_NAME'] = model_name
    print(f"\n{'='*60}")
    print(f"  B5 Hybrid RAG — model={model_name}  docs={len(doc_list)}")
    print(f"{'='*60}\n")

    rag = HybridRAG()
    rag.index_documents(doc_list)

    f1_scores, results = [], []
    for fname, _ in doc_list:
        gold_entry = gold_map.get(fname, {})
        gold_issues = gold_entry.get('task2', [])

        all_pred_issues = []
        for proj in PROJECTS:
            all_pred_issues.extend(extract_issues_rag(rag, fname, proj))

        pr, rc, f1 = compute_ie_f1(gold_issues, all_pred_issues)
        f1_scores.append(f1)
        results.append({'doc': fname, 'gold_count': len(gold_issues),
                         'pred_count': len(all_pred_issues),
                         'precision': pr, 'recall': rc, 'f1': f1})
        print(f"  {fname[:45]:<45}  gold={len(gold_issues):<3} pred={len(all_pred_issues):<3} F1={f1:.3f}")

    avg_f1 = sum(f1_scores) / len(f1_scores) if f1_scores else 0.0
    print(f"\n  {model_name}: avg IE-F1 = {avg_f1:.4f}")

    out = os.path.join(ROOT, 'experiments', f'results_b5_rag_{tag}.json')
    with open(out, 'w', encoding='utf-8') as f:
        json.dump({'model': model_name,
                    'summary': {'avg_ie_f1': round(avg_f1, 4), 'retrieval': 'BM25+dense RRF hybrid',
                                'chunk_size': CHUNK_SIZE, 'top_k': TOP_K},
                    'per_doc': results}, f, ensure_ascii=False, indent=2)
    return avg_f1


def main():
    doc_list = load_eval_docs()
    if os.path.exists(GOLD_PATH):
        with open(GOLD_PATH, 'r', encoding='utf-8') as f:
            gold_data = json.load(f)
        gold_map = {d['doc']: d for d in gold_data.get('documents', [])}
    else:
        print(f"[WARN] {GOLD_PATH} not found — run auto_annotate.py first. Proceeding with empty gold (F1=0).")
        gold_map = {}

    all_results = {}
    for model_name, stride in MODEL_PLAN:
        docs = doc_list[::stride] if stride > 1 else doc_list
        tag = model_name.replace('.', '').replace('-', '_')
        all_results[model_name] = run_b5_for_model(model_name, docs, gold_map, tag)

    combined = os.path.join(ROOT, 'experiments', 'results_b5_rag.json')
    with open(combined, 'w', encoding='utf-8') as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)
    print(f"\n[DONE] Combined -> experiments/results_b5_rag.json")


if __name__ == '__main__':
    main()

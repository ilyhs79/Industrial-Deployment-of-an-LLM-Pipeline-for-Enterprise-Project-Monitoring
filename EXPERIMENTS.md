# Experimental Methodology

This document describes the experimental setup used to evaluate the four contributions (C1–C4) reported in the paper.

All experiments are run against the real production corpus (22 weekly reports, January–May 2026) and repeated across **three backbone models** to test whether each contribution's value is stable under backbone migration.

---

## Overview

### Baselines

| Baseline | What is disabled / replaced |
|----------|------------------------------|
| B1 — No Decomposition | C4 (two-stage pipeline); full raw document per project |
| B2 — No Entity Normalisation | C1 (taxonomy matching) |
| B3 — No JSON Repair | C2 (multi-strategy cascade → single `json.loads`) |
| B4 — Full Regeneration | C3 (history wiped and regenerated each cycle) |
| B5 — Hybrid RAG | End-to-end alternative: BM25 + dense embeddings, RRF fusion |
| B6 — Sliding-Window Memory | C3 replaced by last-*k*-weeks context (*k* = 2, 4) |
| B7 — Append-Only Memory | C3 replaced by naive concatenation, no merge/dedup |

### Backbones

| Model | Corpus coverage |
|---|---|
| `gpt-4o-mini-2024-07-18` (deployed) | all 22 documents |
| `gpt-4.1-mini` | all 22 documents |
| `gpt-5.2` | 8-document stratified subset (10 for stress test), for cost |

Set `LLM_API_URL`, `LLM_API_KEY`, `LLM_MODEL_NAME` in `backend/.env`. Each script
overrides `LLM_MODEL_NAME` per arm via its own `MODEL_PLAN`, so no manual switching
is needed.

> **Note:** `llm_client.py` routes reasoning models (`gpt-5*`, `o1`, `o3`, `o4`)
> differently — they reject `temperature`/`top_p`/penalties and require
> `max_completion_tokens` instead of `max_tokens`. This is handled automatically.

---

## Step 1 — Prepare Evaluation Documents

```bash
python experiments/select_eval_docs.py
```

Output: `experiments/eval_doc_list.txt` — 22 narrative weekly reports.
CSV-derived text files and exact duplicates are excluded.

> The actual evaluation documents are proprietary and not included in this
> repository. See `supplementary/synthetic_docs/` for synthetic documents
> reproducing the structural characteristics of the corpus.

---

## Step 2 — Generate Gold Standard Annotations

```bash
python experiments/auto_annotate.py
```

Annotator: **`gpt-5.2` at `reasoning_effort=high`**. This is deliberately stronger
than every tested system backbone — a `gpt-4o` annotator would no longer satisfy
non-circularity once `gpt-5.2` is itself under evaluation.

**Task 1:** assigns each document item to one of 7 top-level project categories.
**Task 2:** extracts PMO issues with severity labels (BLOCKED / WARNING).

Output: `experiments/annotation_results.json` — 783 Task 1 items, 317 Task 2
issues (36 BLOCKED, 281 WARNING) across 22 documents. The script resumes from
partial output, so it is safe to re-run after a timeout.

> **Not human-validated.** This gold standard has not been spot-checked by a human
> rater. A three-annotator protocol with Cohen's κ adjudication is specified in
> `../annotation_guideline.md` with a blank template at `../annotation_sheet.xlsx`,
> but was not executed. Absolute metric values should be read with this in mind;
> cross-backbone comparisons share one annotator and remain internally consistent.

---

## Step 3 — PSR: JSON Parse Success Rate

### 3a. Unit validation (no API calls)

```bash
python experiments/experiment_psr_unit.py
```

Eight synthetic specimens, one per failure mode. This test measures **the parser,
not the LLM** — it is model-independent by construction.

| Failure Mode | Description | Rescued by |
|---|---|---|
| FM-1 | Markdown code fence wrapping | — (B3 also passes) |
| FM-2 | Embedded raw newline in string value | — (B3 also passes) |
| FM-3 | Embedded raw tab in string value | S5 |
| FM-4 | Trailing comma before `}` or `]` | S3 |
| FM-5 | Stray unescaped backslash | S2 |
| FM-6 | Token-limit truncation (unclosed brackets) | S4 |
| FM-7 | Combined: newline + trailing comma | S3 |
| FM-8 | Severe structural corruption | S4 |

Result: full cascade **8/8**, single-shot (B3) **2/8**.

### 3b. Normal conditions (22 documents × 3 backbones)

```bash
python experiments/experiment_psr.py
```

### 3c. Stress test (10 documents × 3 conditions × 3 backbones)

```bash
python experiments/experiment_psr_stress.py
```

| Condition | Temperature | Input |
|-----------|-------------|-------|
| ST1 | 0.7 | full |
| ST2 | 0.1 | 50% truncated |
| ST3 | 0.7 | 50% truncated |

> `gpt-5.2` ignores `temperature`, so ST1/ST3 are effectively no-ops for that arm;
> only ST2 stresses it.

---

## Step 4 — IRR / TCI / KpT: Memory Strategy Comparison

```bash
python experiments/experiment_wmdr.py
```

Ingests each document twice per project and compares five memory strategies
(smart merge, full regeneration, append-only, sliding-window *k*=2 and *k*=4).

- **IRR** = `|S_v1 ∩ S_v2| / |S_v1|` — knowledge segments preserved on re-ingestion
- **TCI** — **real** input+output(+reasoning) tokens per cycle, read from the API
  `usage` field, not a character-count proxy
- **KpT** = `IRR / TCI`

`full_regen` and `append_only` share a single API call (both are empty-context
regeneration; they differ only in the merge policy applied afterwards), so
append-only's reported TCI is charged the same generation cost.

Output: `experiments/results_irr_tci_*.json`

---

## Step 5 — PMA + IE-F1

```bash
python experiments/experiment_pma_f1.py
```

Requires `annotation_results.json` from Step 2. Compares Full system, B1, B2.
Output: `experiments/results_pma_f1_v2_*.json`

---

## Step 6 — B5: Hybrid RAG Baseline

```bash
python experiments/experiment_b5_rag.py
```

BM25 (char-bigram tokenised, for unspaced Korean) + `text-embedding-3-small`
dense retrieval, fused by Reciprocal Rank Fusion, top-5 chunks per project query.

> Upgraded from a TF-IDF-only baseline, which reviewers correctly identified as
> not representative of modern retrieval.

Output: `experiments/results_b5_rag_*.json`

---

## Step 7 — Latency and Cost

```bash
python experiments/experiment_latency_cost.py
```

Measures wall-clock latency and USD cost per document on the dominant call type
(Stage-2 extraction), sampled over 3 documents per backbone at list API prices.
Output: `experiments/results_latency_cost.json`

---

## Results Summary

### Ablation — deployed backbone (`gpt-4o-mini`), 22 documents

All IE-F1 values below use the corrected metric (one-to-one matching with a
validated equivalence judge). The superseded formula is kept in
`ie_metrics.score_legacy` for comparison; it overstates issue recovery
1.9-4.8x depending on the arm.

| System | PMA-P | PMA-F1 | IE-F1 | IRR | KpT |
|--------|------:|-------:|------:|----:|----:|
| B1 (No Decomp) | 90.9% | 92.5% | 0.099 | — | — |
| B2 (No Norm) | 0.1% | 0.1% | 0.000 | — | — |
| B4 (Full Regen) | — | — | — | 6.8% | 0.0000059 |
| B5 (Hybrid RAG) | — | — | 0.077 | — | — |
| B6 (Window k=2) | — | — | — | 32.8% | 0.0000279 |
| B6 (Window k=4) | — | — | — | 53.3% | 0.0000452 |
| B7 (Append-only) | — | — | — | 100.0%† | 0.0000870† |
| **Ours (Full)** | **91.1%** | 73.7% | 0.102 | **98.9%**‡ | 0.0000840 |

† Retains everything by construction, but archive size grows without bound —
a cost a two-pass IRR/TCI protocol does not capture.

‡ Single-cycle. Replaying all 22 documents chronologically
(`experiment_multicycle_semantic.py`) gives 84.5% literal and 88.1% judged
bullet retention: one re-ingestion does not represent continuous operation.

### JSON parse success rate (%) — single-shot (B3) vs. full cascade

| Backbone | Normal | ST1 | ST2 | ST3 |
|---|---:|---:|---:|---:|
| `gpt-4o-mini` (B3) | 100 | 100 | 100 | 100 |
| `gpt-4.1-mini` (B3) | 77.3 | 80 | 70 | **50** |
| `gpt-5.2` (B3) | 75.0 | 90 | 90 | 100 |
| **Full cascade, all backbones** | **100** | **100** | **100** | **100** |

The repair cascade looks redundant on the deployed backbone and is essential on
both newer ones. Mechanism: `gpt-4.1-mini` is more verbose, hits the completion
ceiling, and truncates — FM-6, which S4 recovers.

### Accuracy and cost across backbones

| Backbone | PMA-F1 | IE-F1 | B5 IE-F1 | Latency | USD/doc | TCI |
|---|---:|---:|---:|---:|---:|---:|
| `gpt-4o-mini` | 73.7% | 0.102 | 0.077 | 42s | $0.0126 | 11,775 |
| `gpt-4.1-mini` | 87.9% | 0.243 | 0.115 | 104s | $0.0481 | 12,400 |
| `gpt-5.2` | 83.7% | 0.375 | 0.104 | 182s | $0.2577 | 13,117 |

Latency and USD are per document over the full ingestion pipeline (22/22/8
documents); TCI is per project re-ingestion cycle, a different protocol —
the two columns are not commensurable.

> **The `gpt-5.2` IE-F1 inversion was a harness defect, since fixed.** Stage 4
> summarises the two most recent weeks; replaying a Jan-May 2026 corpus against
> today's date made the model that obeyed that instruction look like it had
> failed. Pinning the reference date to each document's own week removes the
> inversion. Separately, that arm intermittently emits a spurious top-level key
> named `"[Project Hierarchy]"`, echoing the prompt's own section header as an
> extracted entity; C1 drops it before storage.

---

## Dependencies

```bash
pip install requests python-dotenv scikit-learn numpy rank_bm25 openpyxl
```

No GPU required; all experiments run on CPU. Estimated API cost for full
replication across all three backbones: roughly $60–90, dominated by the
`gpt-5.2` arm (~20x the per-document cost of `gpt-4o-mini`) and by the
equivalence judging behind IE-F1 and the gold-omission audit.

## Evaluation machinery added after the first submission

| Script | Purpose |
|---|---|
| `ie_metrics.py` | scoring variants; `score_legacy` is the superseded formula |
| `ie_judge.py` | equivalence judge, cached verdicts, one-to-one matching |
| `generate_ie_predictions.py` | regenerates every arm and saves predictions |
| `score_ie_final.py` | scores saved predictions under all variants |
| `generate_gold_recall_candidates.py` → `make_gold_recall_sheet.py` → `score_gold_recall.py` | gold-omission audit |
| `experiment_multicycle_semantic.py` | 22-cycle replay, literal and judged retention |
| `validate_prefilter_threshold.py` | evidence that an embedding prefilter is unsafe |
| `make_scoping_audit_sheet.py` | sheet for auditing what scoping removes |

Run order matters: these share `cache_ie_judge.json`, and concurrent writers
lose each other's entries. Run one at a time.

Predictions are saved deliberately. The metric defect reported in the paper
forced a full regeneration only because no experiment had kept its outputs;
with `preds/` on disk, a future metric change is a rescore.

## Additions for the journal version (December 2026)

| Script | What it does | Paper |
|---|---|---|
| `experiments/experiment_scoping_controlled.py`, `analyze_scoping_controlled.py`, `experiment_scoping_issues_controlled.py` | Context scoping with a shared extraction (B1 vs B1s) | Routing (C4), scoping table |
| `experiments/experiment_backbone_issues_controlled.py` | Backbone comparison with production date inputs and the graph guard (repaired runs) | Issue F1 tables |
| `experiments/make_human_reference_sheet.py`, `build_human_reference.py`, `score_human_reference.py`, `score_backbones_human_ref.py`, `test_reference_effect.py` | Build and score the six-document human reference (annotation data not released) | Human reference |
| `experiments/experiment_memory_replay.py` | 22-document multi-cycle replay of C3, B4h and B7 | Temporal merge (C3) |
| `experiments/_graph_guard.py`, `experiment_graph_guard_diagnostic.py` | Guard for malformed graph nodes (D6) and the paired date/no-date diagnostic | Production behaviour |
| `experiments/check_wiki_outputs.py` | Link check (A1) and placeholder check (A2) on a generated wiki | Audit, checks table |
| `production_replay/` + `backend/run_bulk_ingest.js` | Replay of the unmodified batch job in an isolated copy; `hooks/sitecustomize.py` logs every model response without code changes; `analyze_replay.py` summarises skips, surviving summaries, sections and checks | Replaying production |

Usage for the replay: `REPO=<repo root> bash production_replay/setup_run.sh <run_dir>`, then `PYTHON_CMD=<python> bash production_replay/run_replay.sh <run_dir>`, then `python production_replay/analyze_replay.py <run_dir> ...`. Source reports are not released; put your own in `backend/raw/`.

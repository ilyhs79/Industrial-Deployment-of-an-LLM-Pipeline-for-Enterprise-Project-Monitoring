# Production PMO Knowledge-Management Pipeline

Anonymous code release accompanying the paper *What Testing a Deployed
LLM Knowledge-Management Pipeline Revealed: An Industrial Experience
Report*.

An LLM pipeline that ingests weekly project status reports and maintains a
structured, continuously updated wiki per project category. It has run in
production since late 2025 inside a large enterprise; the paper evaluates
it on the 22 weekly reports of January--May 2026. This repository is the
code, with all project, product, and organisation names replaced by generic
placeholders.

## Contributions

| | Component | Where |
|---|---|---|
| **C1** | Taxonomy-constrained entity normalisation | `wiki_manager.py` (`_remap_extracted_data`, `_build_hierarchy_mapping`) |
| **C2** | Eight-strategy JSON repair cascade | `wiki_manager.py` (`robust_parse_json`, S1--S5) |
| **C3** | Section-aware temporal merge | `wiki_manager.py` (`generate_history_only` branch) |
| **C4** | Two-stage routing | `wikiService.js` orchestration + Stage-2/3 split |

## Layout

```
backend/
  wiki_manager.py      # pipeline core: C1-C4, JSON repair, week merge
  llm_client.py        # OpenAI-compatible client; per-model parameter handling
  wikiService.js       # stage orchestration
  server.js            # Express API
frontend/              # wiki browser UI
experiments/           # every experiment in the paper (see EXPERIMENTS.md)
production_replay/     # replay of the unmodified batch job (see EXPERIMENTS.md)
supplementary/
  synthetic_docs/      # 10 synthetic weekly reports
project_hierarchy.md   # anonymised taxonomy (7 top-level categories)
```

## Setup

```bash
cp backend/.env.example backend/.env    # then fill in credentials
cd backend && npm install
pip install requests python-dotenv scikit-learn numpy rank_bm25 openpyxl
node backend/server.js
```

`llm_client.py` targets any OpenAI-compatible endpoint. Reasoning models
(`gpt-5*`, `o1`, `o3`, `o4`) are routed differently: they reject sampling
parameters and require `max_completion_tokens`, which the client handles.

## Reproducing the experiments

See `EXPERIMENTS.md`. Note two limits on reproducibility:

1. **The evaluation corpus is proprietary and is not included.** The paper's
   numbers come from 22 real weekly reports that cannot be released.
   `supplementary/synthetic_docs/` reproduces the corpus's structure, not its
   content, and is roughly two orders of magnitude shorter per document, so
   it will not reproduce the paper's values.
2. **Result files are not included**, as they embed excerpts of the
   proprietary corpus.

The experiments that do not depend on the private corpus run as-is:
`experiment_psr_unit.py` (parser regression suite) and
`experiment_repair_baselines.py` (cascade vs. off-the-shelf libraries) make
no API calls and need no data.

### Evaluation machinery added during revision

The paper reports that its original IE metric was wrong; the replacement
and the audits around it are here:

| File | What it does |
|---|---|
| `ie_metrics.py` | scoring variants, including the original formula kept for comparison |
| `ie_judge.py` | issue-equivalence judge, verdict cache, one-to-one matching |
| `generate_ie_predictions.py` | regenerates every arm and **saves predictions**, so a future metric change is a rescore rather than a rerun |
| `score_ie_final.py` | scores saved predictions under all variants |
| `generate_gold_recall_candidates.py`, `make_gold_recall_sheet.py`, `score_gold_recall.py` | the gold-omission audit |
| `experiment_multicycle_semantic.py` | 22-cycle chronological replay, literal and judged retention |
| `validate_prefilter_threshold.py` | why an embedding prefilter was rejected |

Scripts added later (scoping with a shared extraction, the human
reference, the memory replay, the graph-guard diagnostic, the output
checks and the production replay) are listed at the end of
`EXPERIMENTS.md`.

Judges run at temperature 0.0; verdicts are cached by text pair in
`cache_ie_judge.json` (not released, as it embeds corpus excerpts), so
repeated runs vary only in generation.

## Anonymisation

Project, product, and organisation names are placeholders: five generic
business lines (`[Line A]`--`[Line E]`), a residual catch-all
(`[Shared and Other]`), and a wind-down line (`[Discontinued]`); products
appear as `ProductM`, `ProductN`, and so on.

The abstraction is deliberate. Even with names removed, *which* business
lines one organisation runs together is itself identifying, so the taxonomy
here keeps only the structure the pipeline and the paper's analysis need:
seven top-level entries, sub-tasks for C1 to map upward, a residual bucket
that absorbs cross-cutting work, and a discontinued line. The synthetic
corpus uses the same placeholders.

Korean text remaining in prompts and in week-label parsing is intrinsic to
the system, which processes Korean-language reports, and carries no
organisational identifiers.

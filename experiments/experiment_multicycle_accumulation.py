"""
Multi-cycle temporal accumulation (real 5-month replay).
============================================================
A reviewer noted that IRR's protocol (ingest a document once, ingest the
SAME document a second time, measure retention) is a single re-ingestion
cycle, not a simulation of real multi-week accumulation, and that C3's
byte-identical preservation of untouched weeks is largely guaranteed by
construction (only the target week's section is ever replaced), so 98.9%
retention over one cycle is not strong evidence about long-run behaviour.

This script replays the real corpus in chronological order -- the actual
sequence of weekly ingestions production would perform over the deployment
window -- for every canonical project, carrying the wiki state forward
document to document exactly as wikiService.js's processIngestion does
(Stage 2 extract -> per-project Stage 3 history, smart merge). After all
22 documents are ingested we check, for every weekly section ever written,
whether it is STILL byte-identical in the final archive after N further
ingestion cycles touched other weeks -- not just one.

Reports: % of weeks preserved byte-identical across the full chain,
per-project week counts, and TCI (tokens) per cycle to check the archive
grows linearly rather than compounding.

Usage:
  python experiments/experiment_multicycle_accumulation.py
"""
import sys, os, json, re, statistics
from datetime import datetime

if sys.platform == 'win32' and hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BACKEND = os.path.join(ROOT, 'backend')
RAW_DIR = os.path.join(BACKEND, 'raw')
EVAL_LIST = os.path.join(ROOT, 'experiments', 'eval_doc_list.txt')
sys.path.insert(0, BACKEND)

from dotenv import load_dotenv
load_dotenv(os.path.join(BACKEND, '.env'))

from wiki_manager import manage_wiki

PROJECTS = [
    '[Line A]', '[Line B]', '[Line C]', '[Line D]',
    '[Line E]', '[Shared and Other]', '[Discontinued]'
]

MODEL = 'gpt-4o-mini-2024-07-18'
_HEADER_RE = re.compile(r'^\s*#+\s*\*?\*?\s*(20\d{2}년\s+\d{1,2}월\s+\d{1,2}주차)')


def parse_sections(md_text):
    sections = {}
    cur, buf = None, []
    for line in md_text.split('\n'):
        m = _HEADER_RE.match(line)
        if m:
            if cur:
                sections[cur] = '\n'.join(buf).strip()
            cur = '#### ' + m.group(1)
            buf = []
        else:
            if cur is not None:
                buf.append(line)
    if cur:
        sections[cur] = '\n'.join(buf).strip()
    return sections


def load_docs_chronological():
    with open(EVAL_LIST, encoding='utf-8') as f:
        names = [l.strip() for l in f if l.strip()]
    dated = []
    for fname in names:
        m = re.search(r'(20\d{6})', fname)
        date_val = m.group(1) if m else '99999999'
        dated.append((date_val, fname))
    dated.sort(key=lambda x: x[0])
    return [f for _, f in dated]


def main():
    docs = load_docs_chronological()
    print(f"[INFO] Replaying {len(docs)} documents in chronological order, "
          f"{len(PROJECTS)} projects, backbone={MODEL}\n")
    os.environ['LLM_MODEL_NAME'] = MODEL

    # project -> {history_file_path: content}
    wiki_state = {p: '' for p in PROJECTS}
    # project -> {week_header: content the FIRST time it was written}
    first_written = {p: {} for p in PROJECTS}
    tci_log = []  # (cycle_index, project, prompt_tokens, completion_tokens)

    for i, fname in enumerate(docs, 1):
        fpath = os.path.join(RAW_DIR, fname)
        if not os.path.exists(fpath):
            continue
        with open(fpath, encoding='utf-8') as f:
            text = f.read()

        print(f"[{i:02d}/{len(docs)}] {fname[:50]}")

        extract_str = manage_wiki(
            new_sources=[{'title': fname, 'text': text}],
            wiki_state={}, extract_info_only=True)
        try:
            extracted = json.loads(extract_str).get('extracted_data', {})
        except Exception:
            print("      [WARN] extraction parse failed, skipping doc")
            continue

        for proj, ctx in extracted.items():
            if proj not in PROJECTS:
                continue
            hist_path = f"wiki/{proj}/{proj}_history.md"
            hist_str = manage_wiki(
                new_sources=[{'title': fname, 'text': text}],
                wiki_state={hist_path: wiki_state[proj]},
                target_project=proj, generate_history_only=True,
                extracted_context=ctx)
            try:
                parsed = json.loads(hist_str)
            except Exception:
                print(f"      [WARN] {proj}: history parse failed")
                continue
            new_content = parsed.get('files_to_update', [{}])[0].get('content', '')
            if not new_content.strip():
                continue

            for meta in parsed.get('_usage', []):
                tci_log.append({
                    'cycle': i, 'project': proj,
                    'prompt_tokens': meta.get('prompt_tokens'),
                    'completion_tokens': meta.get('completion_tokens'),
                })

            secs_before = parse_sections(wiki_state[proj])
            secs_after = parse_sections(new_content)
            for wk, content in secs_after.items():
                if wk not in secs_before:
                    first_written[proj][wk] = content  # newly created this cycle

            wiki_state[proj] = new_content
            print(f"      {proj}: {len(secs_after)} weeks in archive")

    # ── Final byte-identical check across the full chain ───────────
    print(f"\n{'='*64}\n  FINAL BYTE-IDENTICAL CHECK ({len(docs)} cycles)\n{'='*64}")
    total_weeks = 0
    survived = 0
    per_project_report = {}
    mismatches = []
    for proj in PROJECTS:
        final_secs = parse_sections(wiki_state[proj])
        n_first = len(first_written[proj])
        n_survived = 0
        for wk, content in first_written[proj].items():
            final_content = final_secs.get(wk)
            if final_content == content:
                n_survived += 1
            else:
                mismatches.append({
                    'project': proj, 'week': wk,
                    'first_written_len': len(content),
                    'final_len': len(final_content) if final_content is not None else None,
                    'missing_in_final': final_content is None,
                    'first_written_content': content,
                    'final_content': final_content,
                })
        total_weeks += n_first
        survived += n_survived
        per_project_report[proj] = {
            'weeks_ever_written': n_first,
            'weeks_final': len(final_secs),
            'weeks_survived_byte_identical': n_survived,
            'survival_rate': round(n_survived / n_first, 4) if n_first else None,
        }
        print(f"  {proj}: {n_first} weeks written, {len(final_secs)} in final "
              f"archive, {n_survived}/{n_first} byte-identical "
              f"({n_survived/n_first:.1%})" if n_first else f"  {proj}: no data")

    if mismatches:
        print(f"\n  {'='*60}\n  MISMATCH DETAIL ({len(mismatches)} weeks changed)\n  {'='*60}")
        for m in mismatches:
            print(f"\n  {m['project']} {m['week']}  "
                  f"(missing_in_final={m['missing_in_final']}, "
                  f"len {m['first_written_len']} -> {m['final_len']})")
            print(f"    FIRST: {m['first_written_content'][:200]!r}")
            print(f"    FINAL: {(m['final_content'] or '')[:200]!r}")

    overall_rate = survived / total_weeks if total_weeks else None
    print(f"\n  Overall: {survived}/{total_weeks} weekly sections still "
          f"byte-identical after the full {len(docs)}-cycle chain "
          f"({overall_rate:.1%})" if total_weeks else "  no data")

    # ── TCI growth pattern ───────────────────────────────────────────
    by_cycle = {}
    for row in tci_log:
        by_cycle.setdefault(row['cycle'], []).append(
            (row['prompt_tokens'] or 0) + (row['completion_tokens'] or 0))
    cycle_totals = [(c, sum(v)) for c, v in sorted(by_cycle.items())]
    print(f"\n  TCI per cycle (total tokens across all projects touched that cycle):")
    for c, tot in cycle_totals:
        print(f"    cycle {c:2d}: {tot:,} tokens")
    if len(cycle_totals) >= 4:
        first_half = statistics.mean(t for _, t in cycle_totals[:len(cycle_totals)//2])
        second_half = statistics.mean(t for _, t in cycle_totals[len(cycle_totals)//2:])
        print(f"\n  Mean tokens/cycle, first half: {first_half:,.0f}  "
              f"second half: {second_half:,.0f}  "
              f"ratio: {second_half/first_half:.2f}x" if first_half else "")

    out = {
        'model': MODEL,
        'n_cycles': len(docs),
        'per_project': per_project_report,
        'overall_survival_rate': overall_rate,
        'tci_per_cycle': [{'cycle': c, 'tokens': t} for c, t in cycle_totals],
        'mismatches': mismatches,
    }
    out_path = os.path.join(ROOT, 'experiments', 'results_multicycle_accumulation.json')
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"\n[DONE] -> {out_path}")


if __name__ == '__main__':
    main()

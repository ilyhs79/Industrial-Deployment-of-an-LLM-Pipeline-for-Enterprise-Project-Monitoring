"""
Multi-cycle archive retention, repeated and judged semantically.
=================================================================
IRR ingests a document twice and measures byte-identical survival across
that one cycle. Reviewers have repeatedly, and correctly, called that a
regression check rather than evidence about long-horizon knowledge
management, and the paper now says so.

experiment_multicycle_accumulation.py already does the harder thing:
replay all 22 documents in chronological order, exactly as production
would over the deployment window, then ask whether each weekly section
written along the way is still intact after every later ingestion touched
the archive. It was set aside because two runs disagreed (92.4% against
87.4%) -- which, given this paper's own central finding, is an argument
for repeating it rather than for dropping it.

This adds the two things it was missing.

  Repetition. Three replays, so the retention figure comes with a spread
  instead of resting on one run.

  Semantics. Byte-identical survival undercounts: a week rewritten in
  different words but carrying the same facts is scored lost. For every
  week that is not byte-identical we compare its bullets against the final
  archive's bullets for that week using the equivalence judge validated at
  96.2% agreement, kappa = 0.923 (Appendix B), and report literal and
  judged retention side by side. The gap between them is the paraphrase
  IRR was blind to.

What this still does not measure: whether the archive correctly *updates*
-- new facts absorbed, resolved issues closed, contradictions removed.
Retention is one of the four properties long-horizon quality needs, and
the only one in reach without a second annotated corpus.

Usage:
  python experiments/experiment_multicycle_semantic.py
"""

import sys, os, json, re, time, statistics, collections

if sys.platform == 'win32' and hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'backend'))
OUT = os.path.join(ROOT, 'experiments', 'results_multicycle_semantic.json')

import experiment_multicycle_accumulation as MC
import ie_judge as J
from wiki_manager import manage_wiki

N_RUNS = 3
BULLET = re.compile(r'^\s*[-*+]\s+(.*\S)\s*$', re.M)


def bullets(md):
    """Bullet lines of a section, stripped of the marker."""
    return [b.strip() for b in BULLET.findall(md or '') if b.strip()]


def replay():
    """One chronological replay. Returns per-week first-written and final
    content, mirroring experiment_multicycle_accumulation."""
    docs = MC.load_docs_chronological()
    wiki_state = {p: '' for p in MC.PROJECTS}
    first_written = {p: {} for p in MC.PROJECTS}

    for i, fname in enumerate(docs, 1):
        fpath = os.path.join(MC.RAW_DIR, fname)
        if not os.path.exists(fpath):
            continue
        with open(fpath, encoding='utf-8') as f:
            text = f.read()

        extract_str = manage_wiki(new_sources=[{'title': fname, 'text': text}],
                                  wiki_state={}, extract_info_only=True)
        if isinstance(extract_str, str) and extract_str.lstrip().startswith('Error'):
            raise RuntimeError(f'extraction failed on {fname}: {extract_str[:150]}')
        try:
            extracted = json.loads(extract_str).get('extracted_data', {})
        except Exception:
            print(f"      [WARN] {fname[:40]}: extraction unparseable", flush=True)
            continue

        for proj, ctx in extracted.items():
            if proj not in MC.PROJECTS:
                continue
            hist_path = f"wiki/{proj}/{proj}_history.md"
            hist_str = manage_wiki(
                new_sources=[{'title': fname, 'text': text}],
                wiki_state={hist_path: wiki_state[proj]},
                target_project=proj, generate_history_only=True,
                extracted_context=ctx)
            if isinstance(hist_str, str) and hist_str.lstrip().startswith('Error'):
                raise RuntimeError(f'history failed on {proj}: {hist_str[:150]}')
            try:
                new_content = json.loads(hist_str).get(
                    'files_to_update', [{}])[0].get('content', '')
            except Exception:
                continue
            if not new_content.strip():
                continue

            before = MC.parse_sections(wiki_state[proj])
            after = MC.parse_sections(new_content)
            for wk, content in after.items():
                if wk not in before:
                    first_written[proj][wk] = content
            wiki_state[proj] = new_content
        print(f"  [{i:02d}/{len(docs)}] {fname[:44]}", flush=True)

    return first_written, {p: MC.parse_sections(wiki_state[p])
                           for p in MC.PROJECTS}


def score(first_written, final, cache):
    """Literal and judged retention over weeks and over bullets."""
    wk_total = wk_literal = 0
    b_total = b_literal = b_judged = 0

    for proj, weeks in first_written.items():
        fin = final.get(proj, {})
        for wk, original in weeks.items():
            wk_total += 1
            current = fin.get(wk)
            if current == original:
                wk_literal += 1
                n = len(bullets(original))
                b_total += n
                b_literal += n
                b_judged += n
                continue

            orig_b = bullets(original)
            cur_b = bullets(current or '')
            b_total += len(orig_b)
            cur_set = set(cur_b)
            unmatched = []
            for ob in orig_b:
                if ob in cur_set:
                    b_literal += 1
                    b_judged += 1
                else:
                    unmatched.append(ob)
            # a rewritten week can still carry the same facts
            if unmatched and cur_b:
                pairs = [(ob, cb) for ob in unmatched for cb in cur_b]
                verdicts = J.judge_pairs(pairs, cache=cache, verbose=False)
                k = 0
                for ob in unmatched:
                    hit = any(verdicts[k + j] for j in range(len(cur_b)))
                    k += len(cur_b)
                    if hit:
                        b_judged += 1

    return {
        'weeks_total': wk_total,
        'weeks_byte_identical': wk_literal,
        'week_literal_rate': round(wk_literal / wk_total, 4) if wk_total else 0.0,
        'bullets_total': b_total,
        'bullet_literal_rate': round(b_literal / b_total, 4) if b_total else 0.0,
        'bullet_judged_rate': round(b_judged / b_total, 4) if b_total else 0.0,
    }


def main():
    cache = J.load_cache()
    print(f"[INFO] {N_RUNS} chronological replays, backbone={MC.MODEL}\n")
    os.environ['LLM_MODEL_NAME'] = MC.MODEL

    runs, t0 = [], time.time()
    for r in range(1, N_RUNS + 1):
        print(f"{'='*70}\n  replay {r}/{N_RUNS}  ({(time.time()-t0)/60:.0f}m)\n{'='*70}")
        fw, fin = replay()
        s = score(fw, fin, cache)
        J.save_cache(cache)
        runs.append(s)
        print(f"\n  weeks byte-identical {s['weeks_byte_identical']}/"
              f"{s['weeks_total']} = {s['week_literal_rate']:.1%}")
        print(f"  bullets literal {s['bullet_literal_rate']:.1%}  "
              f"judged {s['bullet_judged_rate']:.1%}\n")

    def agg(key):
        v = [x[key] for x in runs]
        return {'mean': round(statistics.mean(v), 4),
                'sd': round(statistics.stdev(v), 4) if len(v) > 1 else 0.0,
                'per_run': v}

    res = {'model': MC.MODEL, 'n_runs': N_RUNS, 'n_cycles': 22,
           'week_literal': agg('week_literal_rate'),
           'bullet_literal': agg('bullet_literal_rate'),
           'bullet_judged': agg('bullet_judged_rate'),
           'runs': runs}
    with open(OUT, 'w', encoding='utf-8') as f:
        json.dump(res, f, ensure_ascii=False, indent=2)

    print(f"{'='*70}\n  MULTI-CYCLE RETENTION ({N_RUNS} replays of 22 cycles)\n{'='*70}")
    for label, key in (('weeks byte-identical', 'week_literal'),
                       ('bullets literal', 'bullet_literal'),
                       ('bullets judged-equivalent', 'bullet_judged')):
        a = res[key]
        print(f"  {label:<28}{a['mean']:>8.1%}  sd {a['sd']:.1%}   {a['per_run']}")
    gap = res['bullet_judged']['mean'] - res['bullet_literal']['mean']
    print(f"\n  paraphrase invisible to a literal metric: {gap:+.1%} of bullets")
    print(f"  single-cycle IRR reports 98.9%; across 22 cycles the literal "
          f"figure is {res['week_literal']['mean']:.1%}")
    print(f"\n  -> {OUT}")


if __name__ == '__main__':
    main()

"""
Analyse production replay runs (run1..run3).
Per run:
  - which source files the unmodified batch job skipped (console WARN lines);
  - for every logged extraction response: does the production graph cleaner
    raise, and how many project summaries would survive with the guard;
  - what was published: project folders and weekly sections per page,
    compared with the 13 Aug 2026 snapshot;
  - the A1/A2 output checks on the published wiki;
  - tokens and list-price cost (gpt-4o-mini: $0.15/M input, $0.60/M output).
No model calls. Usage: python analyze_replay.py run1 run2 run3
"""
import os, sys, re, json, copy, glob

if sys.platform == 'win32' and hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(SRC, 'backend'))
sys.path.insert(0, os.path.join(SRC, 'experiments'))
import wiki_manager as W                       # parsing and the production cleaner
import check_wiki_outputs as K
ORIG_CLEAN = W._clean_graph_projects
HIER = open(os.path.join(SRC, 'project_hierarchy.md'), encoding='utf-8').read()
SNAP = os.path.join(SRC, 'backend', 'wiki')
WEEKHDR = re.compile(r'^#### 20\d{2}년 \d{1,2}월 \d주차', re.M)


def sections(wiki_dir):
    out = {}
    for p in glob.glob(os.path.join(wiki_dir, '*', '*_history.md')):
        out[os.path.basename(os.path.dirname(p))] = len(WEEKHDR.findall(open(p, encoding='utf-8').read()))
    return out


def extraction_calls(run):
    recs = [json.loads(l) for l in open(os.path.join(run, 'calls.jsonl'), encoding='utf-8')]
    ext = [r for r in recs if '지식 그래프' in r['system_head']]
    return recs, ext


def guard_compare(resp):
    try:
        parsed = W.robust_parse_json(resp)
    except Exception as e:
        return {'parse_ok': False}
    g = parsed.get('graph')
    nodes = g.get('nodes') if isinstance(g, dict) else None
    n_str = sum(1 for x in nodes if not isinstance(x, dict)) if isinstance(nodes, list) else 0
    raises = False
    if g is not None:
        try:
            ORIG_CLEAN(copy.deepcopy(g), HIER)
        except Exception:
            raises = True
    ext = parsed.get('extracted_data', {}) or {}
    try:
        mapped = W._remap_extracted_data(copy.deepcopy(ext), HIER)
    except Exception:
        mapped = ext
    projs = [k for k, v in mapped.items() if str(v).strip()]
    return {'parse_ok': True, 'string_nodes': n_str, 'raises': raises,
            'projects_guard_on': len(projs), 'projects_guard_off': 0 if raises else len(projs),
            'summary_chars': sum(len(str(v)) for v in mapped.values())}


def analyse(run):
    con = open(os.path.join(run, 'console.txt'), encoding='utf-8', errors='replace').read()
    err = open(os.path.join(run, 'console_err.txt'), encoding='utf-8', errors='replace').read()
    skipped = re.findall(r'Skipping this file', con + err)
    n_txt = len([f for f in os.listdir(os.path.join(run, 'backend', 'raw')) if f.endswith('.txt')])
    recs, ext = extraction_calls(run)
    G = [guard_compare(r['response']) for r in ext]
    ok = [g for g in G if g.get('parse_ok')]
    fail = [g for g in ok if g['raises']]
    succ = [g for g in ok if not g['raises']]
    sec = sections(os.path.join(run, 'backend', 'wiki'))
    chk = K.summary(K.check(os.path.join(run, 'backend', 'wiki')))
    tin = sum((r['meta'] or {}).get('prompt_tokens') or 0 for r in recs)
    tout = sum((r['meta'] or {}).get('completion_tokens') or 0 for r in recs)
    models = sorted({(r['meta'] or {}).get('model') for r in recs})
    log = open(os.path.join(run, 'backend', 'wiki', 'log.md'), encoding='utf-8').read() if os.path.exists(os.path.join(run, 'backend', 'wiki', 'log.md')) else ''
    return {
        'run': os.path.basename(run),
        'txt_sources': n_txt,
        'skipped_files': len(skipped),
        'extraction_calls': len(ext), 'parse_failed': len(G) - len(ok),
        'cleaner_raises': len(fail),
        'projects_published_path': sum(g['projects_guard_off'] for g in ok),
        'projects_with_guard': sum(g['projects_guard_on'] for g in ok),
        'summary_chars_failed_mean': round(sum(g['summary_chars'] for g in fail) / len(fail)) if fail else None,
        'summary_chars_ok_mean': round(sum(g['summary_chars'] for g in succ) / len(succ)) if succ else None,
        'project_folders': len(sec), 'weekly_sections': sec,
        'checks': chk,
        'log_entries': len(re.findall(r'^## ', log, re.M)),
        'calls': len(recs), 'tokens_in': tin, 'tokens_out': tout,
        'usd': round(tin * 0.15e-6 + tout * 0.60e-6, 3), 'models': models,
    }


if __name__ == '__main__':
    runs = [os.path.join(HERE, r) for r in (sys.argv[1:] or ['run1', 'run2', 'run3'])]
    res = {'snapshot_sections': sections(SNAP), 'runs': [analyse(r) for r in runs if os.path.exists(os.path.join(r, 'calls.jsonl'))]}
    json.dump(res, open(os.path.join(HERE, 'results_production_replay.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print(json.dumps(res, ensure_ascii=False, indent=1))

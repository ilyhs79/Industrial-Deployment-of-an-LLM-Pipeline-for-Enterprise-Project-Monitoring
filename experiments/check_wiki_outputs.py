"""
Output checks A1 and A2 (Table "Inventory of the failures"), run on a wiki folder.
================================================================================
A1  link check: every link in a generated page must resolve to a file in the
    wiki folder. Markdown links [text](path) and wiki links [[name]] are both
    checked. A wiki link resolves if some page file has that base name.
A2  placeholder check: a page line is flagged if it contains a bracketed
    placeholder that occurs in a prompt string of wiki_manager.py (current
    source, plus the 13 Aug 2026 production bytecode if present), such as
    "[원본에서 찾은 대분류 명칭]", or the filler "OOO". Bracketed official
    project names are not placeholders and are ignored. The check does not
    catch prompt structure copied as plain headings.

No LLM calls. Usage:
  python experiments/check_wiki_outputs.py [wiki_dir] [--json out.json]
Default wiki_dir: backend/wiki (the deployed snapshot).
"""
import os, re, sys, json, ast, argparse

if sys.platform == 'win32' and hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WM = os.path.join(ROOT, 'backend', 'wiki_manager.py')
HIER = os.path.join(ROOT, 'project_hierarchy.md')
MIN_LEN = 6


def norm(line):
    s = line.strip()
    s = re.sub(r'^[#>\-\*\s]+', '', s)          # heading / bullet markers
    s = s.replace('**', '').replace('`', '')
    s = re.sub(r'^[^\w\[\(]+', '', s)             # leading emoji or symbols
    return re.sub(r'\s+', ' ', s).strip()


PYC = os.path.join(ROOT, 'backend', '__pycache__', 'wiki_manager.cpython-313.pyc')
BR = re.compile(r'\[[^\[\]\n]{2,40}\]')


def prompt_placeholders():
    """Bracketed spans in prompt strings (source + August bytecode)."""
    texts = []
    tree = ast.parse(open(WM, encoding='utf-8').read())
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            texts.append(node.value)
    if os.path.exists(PYC):
        texts.append(open(PYC, 'rb').read().decode('utf-8', 'ignore'))
    toks = set()
    for t in texts:
        toks.update(BR.findall(t))
    return toks


def allowed_lines():
    names = set()
    if os.path.exists(HIER):
        for m in re.finditer(r'\[([^\]]+)\]', open(HIER, encoding='utf-8').read()):
            names.add(m.group(1).strip())
    return names


WEEK = re.compile(r'^20\d{2}년 \d{1,2}월 \d주차')


def check(wiki_dir):
    pages = []
    for d, _, fs in os.walk(wiki_dir):
        for f in fs:
            if f.endswith('.md'):
                pages.append(os.path.join(d, f))
    basenames = {os.path.splitext(os.path.basename(p))[0] for p in pages}
    res = {'pages': len(pages), 'links': [], 'leaks': []}
    names = allowed_lines()
    key = lambda x: re.sub(r'[\s_/]+', ' ', x.strip('[]')).strip()
    name_keys = {key(n) for n in names}
    P = {t for t in prompt_placeholders()
         if key(t) not in name_keys                      # project names and variants
         and not t.startswith('[!')                      # callouts the schema requires
         and not re.search(r'[\\^{}\x00-\x1f]', t)      # regex fragments, binary noise
         and re.search(r'[가-힣]', t)}                     # natural-language placeholders
    res['placeholders'] = sorted(P)
    for p in pages:
        rel = os.path.relpath(p, wiki_dir)
        text = open(p, encoding='utf-8').read()
        # A1 markdown links
        for m in re.finditer(r'\]\(([^\n]*?\.md)\)', text):
            target = m.group(1)
            cands = [os.path.join(os.path.dirname(p), target), os.path.join(wiki_dir, target),
                     os.path.join(os.path.dirname(wiki_dir), target)]
            ok = any(os.path.exists(c) for c in cands)
            res['links'].append({'page': rel, 'kind': 'md', 'target': target, 'ok': ok})
        # A1 wiki links
        for m in re.finditer(r'\[\[([^\]]+)\]\]', text):
            name = m.group(1).split('|')[0].split('/')[-1].strip()
            res['links'].append({'page': rel, 'kind': 'wiki', 'target': name,
                                 'ok': name in basenames})
        # A2 template leak
        for i, line in enumerate(text.split('\n'), 1):
            hit = [t for t in BR.findall(line) if t in P] + (['OOO'] if 'OOO' in line else [])
            if hit:
                res['leaks'].append({'page': rel, 'line': i, 'text': line.strip()[:80], 'tokens': hit})
    return res


def summary(res):
    L = res['links']
    by = {}
    for k in ('md', 'wiki'):
        x = [l for l in L if l['kind'] == k]
        by[k] = {'links': len(x), 'broken': sum(not l['ok'] for l in x),
                 'pages_with_broken': len({l['page'] for l in x if not l['ok']})}
    leak_pages = {}
    for l in res['leaks']:
        leak_pages[l['page']] = leak_pages.get(l['page'], 0) + 1
    return {'pages': res['pages'], 'A1': by, 'A2': {'lines': len(res['leaks']), 'pages': leak_pages}}


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('wiki_dir', nargs='?', default=os.path.join(ROOT, 'backend', 'wiki'))
    ap.add_argument('--json')
    a = ap.parse_args()
    r = check(a.wiki_dir)
    s = summary(r)
    print(json.dumps(s, ensure_ascii=False, indent=1))
    for l in r['leaks']:
        print('LEAK', l['page'], l['line'], l['text'])
    if a.json:
        json.dump({'summary': s, 'detail': r}, open(a.json, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)

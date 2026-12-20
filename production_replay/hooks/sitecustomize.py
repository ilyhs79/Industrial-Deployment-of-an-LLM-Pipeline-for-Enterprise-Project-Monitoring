"""
Response logger for the production replay (no production code is changed).
Python imports this file at start-up when its folder is on PYTHONPATH.
It wraps llm_client.generate_text so that every model call made by the
unmodified wiki_manager.py is appended to the JSONL file named in
REPLAY_LOG. wiki_manager.py does `from llm_client import generate_text`,
so it receives the wrapper.
"""
import os, sys, json, time
_log = os.environ.get('REPLAY_LOG')
_backend = os.environ.get('REPLAY_BACKEND')
if _log and _backend:
    sys.path.insert(0, _backend)
    import llm_client as _lc
    _orig = _lc.generate_text

    def generate_text(system_prompt, user_content, *a, **k):
        out = _orig(system_prompt, user_content, *a, **k)
        text, meta = (out if isinstance(out, tuple) else (out, None))
        rec = {'t': time.time(), 'pid': os.getpid(),
               'system_head': str(system_prompt)[:160],
               'user_len': len(str(user_content)),
               'user_head': str(user_content)[:300],
               'response': text if isinstance(text, str) else str(text),
               'meta': meta}
        with open(_log, 'a', encoding='utf-8') as f:
            f.write(json.dumps(rec, ensure_ascii=False) + '\n')
        return out

    _lc.generate_text = generate_text

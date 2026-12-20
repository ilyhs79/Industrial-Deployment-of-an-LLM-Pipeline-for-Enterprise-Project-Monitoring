"""
Harness guard for a production defect found on 2026-12-19.

The extraction prompt sometimes returns graph nodes or edges as plain
strings. wiki_manager._clean_graph_projects then raises on node.get(...),
and manage_wiki returns {"error": ...}, discarding the whole extraction,
including extracted_data. The experiments that import this module do not
use the graph. The guard drops non-dict nodes before the
production cleaner runs and counts how often that happened, so the count
can be reported. Production code is not modified.
"""
import wiki_manager as W

STATS = {'calls': 0, 'graphs_with_string_items': 0, 'string_items_dropped': 0}
_orig = W._clean_graph_projects


def _guarded(graph, hierarchy_content):
    STATS['calls'] += 1
    if isinstance(graph, dict):
        dropped = 0
        for key in ('nodes',):
            items = graph.get(key)
            if isinstance(items, list):
                keep = [x for x in items if isinstance(x, dict)]
                dropped += len(items) - len(keep)
                graph[key] = keep
        if dropped:
            STATS['graphs_with_string_items'] += 1
            STATS['string_items_dropped'] += dropped
    else:
        STATS['graphs_with_string_items'] += 1
        return {}
    return _orig(graph, hierarchy_content)


W._clean_graph_projects = _guarded

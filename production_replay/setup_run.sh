#!/usr/bin/env bash
# Build an isolated copy of the pipeline for one production replay run.
# Usage: REPO=<path to this repository> setup_run.sh <run_dir>
# The copy gets the backend code, an empty wiki and the source reports in
# $REPO/backend/raw (not released: put your own reports there).
set -e
REPO="${REPO:?set REPO to the repository root}"
RUN="$1"
rm -rf "$RUN"; mkdir -p "$RUN/backend"
# guideline files read from backend/.. if present
for f in project_hierarchy.md; do [ -f "$REPO/$f" ] && cp "$REPO/$f" "$RUN/"; done
cd "$REPO/backend"
for f in *.js *.py package.json .env; do [ -f "$f" ] && cp "$f" "$RUN/backend/"; done
[ -d node_modules ] && cp -r node_modules "$RUN/backend/"
mkdir -p "$RUN/backend/wiki" "$RUN/backend/raw"
cp raw/* "$RUN/backend/raw/"
# the pipeline code must be byte-identical to the original
for f in wiki_manager.py wikiService.js llm_client.py csvService.js; do
  cmp "$f" "$RUN/backend/$f"
done
echo "setup ok: $(ls "$RUN/backend/raw" | wc -l) raw files"

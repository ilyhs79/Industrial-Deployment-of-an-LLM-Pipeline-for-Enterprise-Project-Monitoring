# PMO LLM Wiki — Source Code

This repository contains the source code for the paper:

> **An LLM-Based Automated Knowledge Management Pipeline for Enterprise Project Monitoring:
> A Multi-Strategy Approach to Structured Information Extraction**
> Scientific Reports (submitted)

## Overview

An end-to-end LLM-based pipeline that automatically ingests weekly project status reports
and maintains a structured, continuously updated wiki per project category.

### Four Contributions
- **C1** Hierarchically-constrained entity normalisation
- **C2** Multi-strategy JSON repair pipeline (8 strategies, 5 failure modes)
- **C3** Section-aware temporal smart merge
- **C4** Two-stage decomposed extraction pipeline

## Structure

```
backend/
  wiki_manager.py       # Core pipeline (C1-C4)
  llm_client.py         # LLM API wrapper
  evaluate_history.py   # Quality evaluation
  bulk_ingest.py        # Batch ingestion entry point
  wikiService.js        # Node.js orchestration
  server.js             # Express API server
frontend/
  index.html / app.js / styles.css
confluence_to_llm.py    # Confluence page fetcher
supplementary/
  synthetic_docs/       # 10 synthetic documents for reproducibility
```

## Setup

```bash
# 1. Copy environment template
cp backend/.env.example backend/.env
# Fill in your LLM API credentials

# 2. Install Node dependencies
cd backend && npm install

# 3. Install Python dependencies
pip install requests beautifulsoup4 python-dotenv

# 4. Run
node backend/server.js
```

## Configuration (backend/.env)

```
LLM_API_URL=https://api.openai.com/v1/chat/completions
LLM_API_KEY=your_api_key_here
LLM_MODEL_NAME=gpt-4o-mini
CONFLUENCE_DOMAIN=https://your-confluence-domain.com
CONFLUENCE_API_TOKEN=your_token_here
```

## Synthetic Documents

See `supplementary/synthetic_docs/` for 10 anonymised synthetic weekly reports
that reproduce the structural characteristics of the evaluation corpus.

## Citation

To be added upon acceptance.

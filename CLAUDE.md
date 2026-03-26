# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Theme extraction pipeline for Culture Amp employee survey comments. Reads a CSV of survey responses, embeds them with OpenAI, clusters by semantic similarity (UMAP + HDBSCAN), then uses GPT-4o-mini to label each cluster and select representative quotes.

## Commands

- **Run pipeline**: `uv run python main.py [csv_path] [output_path]`
  - Defaults: `sample_data/survey_comments.csv` → `output/themes.json`
  - Requires `OPENAI_API_KEY` env var (or in `config/.env.local`)
- **Run all tests**: `uv run pytest -v`
- **Run single test file**: `uv run pytest tests/test_preprocess.py -v`
- **Run single test**: `uv run pytest tests/test_preprocess.py::test_load_and_clean_drops_empty_comments -v`
- **Add dependency**: `uv add <package>`

## Architecture

```
main.py                  — CLI entrypoint, orchestrates the 4-stage pipeline
pipeline/
    preprocess.py        — Load CSV, clean text, filter empty/short comments
    embed.py             — Batch embeddings via OpenAI text-embedding-3-small
    cluster.py           — UMAP dimensionality reduction → HDBSCAN clustering
    label.py             — GPT-4o-mini labels clusters, selects representative quotes
```

**Data flow**: CSV → `load_and_clean()` → `embed_comments()` → `cluster_embeddings()` → `label_cluster()` per cluster → JSON

**Output**: `output/themes.json` with `themes` array (label, description, comment_count, representative_comments) and `metadata`.

## Data

- Input: `sample_data/survey_comments.csv` (599 rows, 8 departments, 3 survey questions)
- Columns: `response_id`, `employee_id`, `survey_name`, `question`, `department`, `submitted_at`, `comment`

## Testing

Tests mock all OpenAI API calls. Clustering tests use synthetic data with known cluster structure. No API key needed to run tests.

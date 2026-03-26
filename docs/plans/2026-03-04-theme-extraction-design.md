# Theme Extraction Pipeline Design

## Overview

A pipeline that reads employee survey comments from CSV and produces themed output: themes with labels, descriptions, and representative verbatim quotes.

## Approach

Embeddings + clustering + LLM labeling. Comments are embedded, clustered by semantic similarity, then an LLM labels each cluster and selects representative quotes.

## Architecture

Linear pipeline with 4 stages, each a separate module:

```
main.py (CLI entrypoint)
pipeline/
    preprocess.py  — Load CSV, clean text, filter empty/junk comments
    embed.py       — Generate embeddings via OpenAI text-embedding-3-small
    cluster.py     — UMAP dimensionality reduction -> HDBSCAN clustering
    label.py       — GPT-4o-mini labels each cluster, selects representative quotes
output/
    themes.json    — Final structured output
```

## Data Flow

1. **Preprocess**: Read CSV with pandas, strip whitespace, drop empty/very short comments. Output: list of comment dicts with `response_id`, `department`, `question`, `comment`.
2. **Embed**: Batch comments to OpenAI `text-embedding-3-small` (1536 dims). Output: numpy array of embeddings.
3. **Cluster**: UMAP reduction to ~15 dims, then HDBSCAN with `min_cluster_size=5`. Comments labeled as noise (-1) are excluded from theme output.
4. **Label**: For each cluster, send its comments to GPT-4o-mini. Prompt asks for: theme label, description, and 2-5 representative comment IDs. Uses Pydantic models for structured output parsing.

## Output Format

```json
{
  "themes": [
    {
      "label": "Leadership Transparency",
      "description": "Employees want more open communication from leadership...",
      "comment_count": 23,
      "representative_comments": [
        {
          "response_id": "R0001",
          "department": "Engineering",
          "comment": "I wish leadership would be more transparent..."
        }
      ]
    }
  ],
  "metadata": {
    "total_comments": 599,
    "clustered_comments": 540,
    "noise_comments": 59,
    "model": "text-embedding-3-small",
    "llm": "gpt-4o-mini"
  }
}
```

## Dependencies

- `openai` — embeddings + LLM
- `pandas` — CSV handling
- `numpy` — embedding arrays
- `umap-learn` — dimensionality reduction
- `hdbscan` — clustering
- `pydantic` — structured output parsing

## Configuration

- `OPENAI_API_KEY` environment variable
- UMAP/HDBSCAN parameters hardcoded with sensible defaults

## Decisions

- **HDBSCAN over K-means**: Handles outliers naturally (noise label), auto-determines cluster count, handles varying density. Better for messy survey data.
- **UMAP over raw embeddings**: Improves clustering quality in high-dimensional space, reduces compute.
- **GPT-4o-mini over GPT-4o**: Sufficient for labeling/quote selection, much cheaper.
- **text-embedding-3-small**: Cheap, fast, good quality for this use case.
- **Structured outputs via Pydantic**: Reliable parsing, type safety.

# Centroid-Based Representative Comment Selection

## Problem

Representative comments are currently selected by the LLM during labeling. This is non-deterministic and adds complexity to the prompt. Instead, select the 2-3 comments closest to the cluster centroid in UMAP-reduced embedding space.

## Design

### `pipeline/cluster.py` — Add `select_representative_comments()`

- Input: reduced embeddings (ndarray), labels (ndarray), comments (list[dict]), cluster_id (int), n (int, default 3)
- Compute centroid as mean of cluster's reduced embeddings
- Return the n comments with smallest Euclidean distance to centroid

### `pipeline/label.py` — Simplify

- Remove `representative_response_ids` from `ThemeOutput`
- Remove representative selection instruction from system prompt
- `label_cluster()` returns only label + description

### `main.py` — Rewire orchestration

- After clustering, use `select_representative_comments()` per cluster with reduced embeddings
- Reduced embeddings are already returned by `cluster_embeddings()`

### Tests

- Update `test_label.py` to match simplified schema
- Add test for `select_representative_comments` with synthetic data (known geometry, verify correct comments selected)

## Decisions

- **Embedding space**: UMAP-reduced (15d) — matches the space HDBSCAN clustered on
- **Location**: Function in `cluster.py` — operates on the same reduced embeddings
- **Count**: Default 3 representative comments per cluster

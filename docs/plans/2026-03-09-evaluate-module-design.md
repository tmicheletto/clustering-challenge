# Evaluate Module Design

## Purpose

Add a `pipeline/evaluate.py` module that computes the DBCV validity index for HDBSCAN clusters using `hdbscan.validity.validity_index`. Integrate it into the main pipeline so the score appears in output metadata.

## Changes

### 1. `pipeline/cluster.py` — Return tuple

Change `cluster_embeddings()` to return `(labels, reduced_embeddings)` instead of just `labels`. This exposes the UMAP-reduced embeddings needed by the validity index calculation.

### 2. `pipeline/evaluate.py` — New module

Single function:

```python
def compute_validity_index(embeddings: np.ndarray, labels: np.ndarray) -> float
```

Calls `hdbscan.validity.validity_index(embeddings, labels)`. Returns DBCV score (float, -1 to 1, higher is better).

### 3. `main.py` — Pipeline integration

After clustering, call `compute_validity_index(reduced, labels)` and include the result in `output.metadata.validity_index`.

### 4. Update callers

All callers of `cluster_embeddings` unpack the new tuple return value.

### 5. Tests

- Update existing `test_cluster.py` tests to unpack tuples
- New `tests/test_evaluate.py` with synthetic clustered data, verify returns float in [-1, 1]

## Out of scope

- Parameter sweeping or optimization
- Notebook updates

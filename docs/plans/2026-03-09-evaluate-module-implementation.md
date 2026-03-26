# Evaluate Module Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Add `pipeline/evaluate.py` with DBCV validity index, integrate into main pipeline output.

**Architecture:** `cluster_embeddings()` returns `(labels, reduced)` tuple. New `compute_validity_index()` wraps `hdbscan.validity.validity_index`. Main pipeline calls it and adds score to metadata.

**Tech Stack:** Python, hdbscan, numpy

---

### Task 1: Update cluster_embeddings to return tuple

**Files:**
- Modify: `pipeline/cluster.py:13-36`
- Test: `tests/test_cluster.py`

**Step 1: Update existing tests to expect tuple return**

Edit `tests/test_cluster.py` — change both tests to unpack a tuple:

```python
import numpy as np

from pipeline.cluster import cluster_embeddings


def test_cluster_embeddings_returns_labels():
    """Should return integer labels array with same length as input."""
    rng = np.random.default_rng(42)
    cluster_centers = [np.array([0, 0]), np.array([10, 0]), np.array([0, 10])]
    points = []
    for center in cluster_centers:
        points.append(rng.normal(loc=center, scale=0.3, size=(20, 2)))
    embeddings = np.vstack(points)

    labels, reduced = cluster_embeddings(embeddings)

    assert isinstance(labels, np.ndarray)
    assert len(labels) == 60
    unique_labels = set(labels)
    non_noise = unique_labels - {-1}
    assert len(non_noise) >= 2
    # Reduced embeddings should have same row count
    assert isinstance(reduced, np.ndarray)
    assert reduced.shape[0] == 60


def test_cluster_embeddings_noise_label():
    """Noise points should be labeled -1."""
    rng = np.random.default_rng(42)
    cluster = rng.normal(loc=[0, 0], scale=0.1, size=(20, 2))
    noise = rng.uniform(-100, 100, size=(5, 2))
    embeddings = np.vstack([cluster, noise])

    labels, reduced = cluster_embeddings(embeddings)

    assert -1 in labels
```

**Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_cluster.py -v`
Expected: FAIL — `labels, reduced = ...` can't unpack a single ndarray.

**Step 3: Update cluster_embeddings to return tuple**

Edit `pipeline/cluster.py` — change return type and return statement:

```python
import numpy as np
import hdbscan
import umap

RANDOM_SEED = 42


def cluster_embeddings(
    embeddings: np.ndarray,
    umap_n_components: int = 15,
    umap_n_neighbors: int = 15,
    min_cluster_size: int = 5,
) -> tuple[np.ndarray, np.ndarray]:
    """Reduce dimensionality with UMAP then cluster with HDBSCAN.

    Returns (labels, reduced_embeddings). Noise points are labeled -1.
    """
    np.random.seed(RANDOM_SEED)

    n_components = min(umap_n_components, embeddings.shape[1])

    reducer = umap.UMAP(
        n_components=n_components,
        n_neighbors=umap_n_neighbors,
        metric="cosine",
        random_state=42,
    )
    reduced = reducer.fit_transform(embeddings)

    clusterer = hdbscan.HDBSCAN(
        min_cluster_size=min_cluster_size,
        metric="euclidean",
    )
    clusterer.fit(reduced)

    return clusterer.labels_, reduced
```

**Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/test_cluster.py -v`
Expected: PASS — both tests green.

**Step 5: Commit**

```bash
git add pipeline/cluster.py tests/test_cluster.py
git commit -m "refactor: return (labels, reduced) tuple from cluster_embeddings"
```

---

### Task 2: Create pipeline/evaluate.py with tests

**Files:**
- Create: `pipeline/evaluate.py`
- Create: `tests/test_evaluate.py`

**Step 1: Write the failing test**

Create `tests/test_evaluate.py`:

```python
import numpy as np

from pipeline.evaluate import compute_validity_index


def test_compute_validity_index_returns_float():
    """Should return a float DBCV score for well-separated clusters."""
    rng = np.random.default_rng(42)
    cluster_a = rng.normal(loc=[0, 0], scale=0.3, size=(30, 2))
    cluster_b = rng.normal(loc=[10, 10], scale=0.3, size=(30, 2))
    embeddings = np.vstack([cluster_a, cluster_b])
    labels = np.array([0] * 30 + [1] * 30)

    score = compute_validity_index(embeddings, labels)

    assert isinstance(score, float)
    assert -1.0 <= score <= 1.0


def test_compute_validity_index_well_separated_is_positive():
    """Well-separated clusters should produce a positive validity score."""
    rng = np.random.default_rng(42)
    cluster_a = rng.normal(loc=[0, 0], scale=0.1, size=(30, 2))
    cluster_b = rng.normal(loc=[50, 50], scale=0.1, size=(30, 2))
    embeddings = np.vstack([cluster_a, cluster_b])
    labels = np.array([0] * 30 + [1] * 30)

    score = compute_validity_index(embeddings, labels)

    assert score > 0
```

**Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_evaluate.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'pipeline.evaluate'`

**Step 3: Implement pipeline/evaluate.py**

Create `pipeline/evaluate.py`:

```python
import numpy as np
from hdbscan.validity import validity_index


def compute_validity_index(embeddings: np.ndarray, labels: np.ndarray) -> float:
    """Compute the DBCV validity index for HDBSCAN clusters.

    Returns a float between -1 and 1. Higher values indicate
    better-defined clusters.
    """
    return float(validity_index(embeddings, labels))
```

**Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/test_evaluate.py -v`
Expected: PASS — both tests green.

**Step 5: Commit**

```bash
git add pipeline/evaluate.py tests/test_evaluate.py
git commit -m "feat: add evaluate module with DBCV validity index"
```

---

### Task 3: Integrate into main.py pipeline

**Files:**
- Modify: `main.py:14,30,57-66`
- Modify: `tests/test_main.py`

**Step 1: Update test_main.py for new return type and validity_index**

Edit `tests/test_main.py` — the mock for `cluster_embeddings` must return a tuple, mock `compute_validity_index`, and assert `validity_index` in metadata:

```python
import json
from unittest.mock import patch, MagicMock

import numpy as np

from main import run_pipeline


@patch("main.compute_validity_index")
@patch("main.label_cluster")
@patch("main.cluster_embeddings")
@patch("main.embed_comments")
def test_run_pipeline_produces_valid_output(mock_embed, mock_cluster, mock_label, mock_validity, tmp_path):
    """Full pipeline should produce a JSON file with themes and metadata."""
    csv_path = tmp_path / "comments.csv"
    csv_path.write_text(
        "response_id,employee_id,survey_name,question,department,submitted_at,comment\n"
        "R1,E1,S1,Q1,Eng,2024-01-01,Leadership needs to be more transparent about direction\n"
        "R2,E2,S1,Q1,Sales,2024-01-01,We need better communication from the executive team\n"
        "R3,E3,S1,Q1,Product,2024-01-01,The all hands meetings are really useful and informative\n"
        "R4,E4,S1,Q1,Eng,2024-01-01,I appreciate the open door policy from my manager\n"
        "R5,E5,S1,Q1,Sales,2024-01-01,Cross team collaboration has improved significantly this quarter\n"
        "R6,E6,S1,Q1,Design,2024-01-01,Remote work flexibility is the best thing about this company\n"
    )
    output_path = tmp_path / "themes.json"

    rng = np.random.default_rng(42)
    mock_embed.return_value = rng.random((6, 1536))
    mock_cluster.return_value = (np.array([0, 0, 0, 1, 1, 1]), rng.random((6, 15)))
    mock_validity.return_value = 0.75

    from pipeline.label import ThemeOutput
    mock_label.return_value = ThemeOutput(
        label="Test Theme",
        description="A test theme",
        representative_response_ids=["R1"],
    )

    run_pipeline(str(csv_path), str(output_path))

    assert output_path.exists()
    data = json.loads(output_path.read_text())
    assert "themes" in data
    assert "metadata" in data
    assert data["metadata"]["total_comments"] == 6
    assert data["metadata"]["validity_index"] == 0.75
```

**Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_main.py -v`
Expected: FAIL — `main.py` doesn't import `compute_validity_index` yet and still expects single return from `cluster_embeddings`.

**Step 3: Update main.py**

Edit `main.py` — add import, unpack tuple, call evaluate, add to metadata:

```python
import json
import sys
from pathlib import Path

from dotenv import load_dotenv

# Load env vars before other imports so NUMBA_NUM_THREADS is set before numba init
load_dotenv("config/.env.local")

import numpy as np  # noqa: E402

from pipeline.preprocess import load_csv, load_and_clean  # noqa: E402
from pipeline.embed import embed_comments  # noqa: E402
from pipeline.cluster import cluster_embeddings  # noqa: E402
from pipeline.evaluate import compute_validity_index  # noqa: E402
from pipeline.label import label_cluster  # noqa: E402


def run_pipeline(csv_path: str, output_path: str = "output/themes.json") -> None:
    """Run the full theme extraction pipeline."""

    print(f"Loading data from {csv_path}...")
    df = load_csv(csv_path)
    comments = load_and_clean(df)
    print(f"  {len(comments)} comments after cleaning (from {len(df)} rows)")

    print("Generating embeddings...")
    embeddings = embed_comments(comments)

    print("Clustering...")
    labels, reduced = cluster_embeddings(embeddings)
    cluster_ids = sorted(set(labels) - {-1})
    noise_count = int(np.sum(labels == -1))
    print(f"  Found {len(cluster_ids)} clusters, {noise_count} noise comments")

    print("Evaluating clusters...")
    validity = compute_validity_index(reduced, labels)
    print(f"  DBCV validity index: {validity:.4f}")

    print("Labeling themes...")
    themes = []
    for cluster_id in cluster_ids:
        cluster_comments = [c for c, label in zip(comments, labels) if label == cluster_id]
        theme = label_cluster(cluster_comments)

        # Resolve representative comments from IDs
        comment_map = {c["response_id"]: c for c in cluster_comments}
        representative = [
            comment_map[rid]
            for rid in theme.representative_response_ids
            if rid in comment_map
        ]

        themes.append({
            "label": theme.label,
            "description": theme.description,
            "comment_count": len(cluster_comments),
            "representative_comments": representative,
        })
        print(f"  [{cluster_id}] {theme.label} ({len(cluster_comments)} comments)")

    output = {
        "themes": themes,
        "metadata": {
            "total_comments": len(comments),
            "clustered_comments": len(comments) - noise_count,
            "noise_comments": noise_count,
            "num_themes": len(themes),
            "validity_index": validity,
            "embedding_model": "text-embedding-3-small",
            "llm_model": "gpt-4o-mini",
        },
    }

    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    output_file.write_text(json.dumps(output, indent=2))
    print(f"\nOutput written to {output_path}")


def main():
    csv_path = sys.argv[1] if len(sys.argv) > 1 else "sample_data/survey_comments.csv"
    output_path = sys.argv[2] if len(sys.argv) > 2 else "output/themes.json"
    run_pipeline(csv_path, output_path)


if __name__ == "__main__":
    main()
```

**Step 4: Run all tests**

Run: `uv run pytest -v`
Expected: All 13 tests PASS (11 existing + 2 new evaluate tests).

**Step 5: Commit**

```bash
git add main.py tests/test_main.py
git commit -m "feat: integrate validity index into pipeline output"
```

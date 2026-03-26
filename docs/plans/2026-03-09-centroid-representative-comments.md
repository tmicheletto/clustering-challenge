# Centroid-Based Representative Comment Selection — Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Replace LLM-based representative comment selection with deterministic centroid-proximity selection in UMAP-reduced embedding space.

**Architecture:** Add `select_representative_comments()` to `pipeline/cluster.py` that computes cluster centroids and returns the N closest comments. Simplify `pipeline/label.py` to only produce label + description. Rewire `main.py` to call both.

**Tech Stack:** numpy (already a dependency)

---

### Task 1: Add `select_representative_comments` with TDD

**Files:**
- Create: `tests/test_select_representatives.py`
- Modify: `pipeline/cluster.py:1-36`

**Step 1: Write the failing test**

Create `tests/test_select_representatives.py`:

```python
import numpy as np

from pipeline.cluster import select_representative_comments


def test_select_representative_comments_returns_closest_to_centroid():
    """Should return the n comments closest to the cluster centroid."""
    # Cluster 0 has 5 points centered around [0, 0]
    # Points at known distances: [0,0]=0, [1,0]=1, [0,1]=1, [3,0]=3, [0,4]=4
    reduced = np.array([
        [0.0, 0.0],   # cluster 0 - closest to centroid
        [1.0, 0.0],   # cluster 0
        [0.0, 1.0],   # cluster 0
        [3.0, 0.0],   # cluster 0 - far
        [0.0, 4.0],   # cluster 0 - farthest
        [50.0, 50.0],  # cluster 1
        [51.0, 50.0],  # cluster 1
    ])
    labels = np.array([0, 0, 0, 0, 0, 1, 1])
    comments = [
        {"response_id": "R1", "comment": "at origin"},
        {"response_id": "R2", "comment": "one right"},
        {"response_id": "R3", "comment": "one up"},
        {"response_id": "R4", "comment": "three right"},
        {"response_id": "R5", "comment": "four up"},
        {"response_id": "R6", "comment": "cluster 1 a"},
        {"response_id": "R7", "comment": "cluster 1 b"},
    ]

    result = select_representative_comments(reduced, labels, comments, cluster_id=0, n=3)

    assert len(result) == 3
    result_ids = [c["response_id"] for c in result]
    # Centroid of cluster 0 is [0.8, 1.0]. Distances:
    # R1=[0,0]: 1.28, R2=[1,0]: 1.02, R3=[0,1]: 0.80, R4=[3,0]: 2.33, R5=[0,4]: 3.12
    # Closest 3: R3, R2, R1
    assert "R3" in result_ids
    assert "R2" in result_ids
    assert "R1" in result_ids


def test_select_representative_comments_n_exceeds_cluster_size():
    """When n > cluster size, return all comments in the cluster."""
    reduced = np.array([[0.0, 0.0], [1.0, 0.0]])
    labels = np.array([0, 0])
    comments = [
        {"response_id": "R1", "comment": "a"},
        {"response_id": "R2", "comment": "b"},
    ]

    result = select_representative_comments(reduced, labels, comments, cluster_id=0, n=5)

    assert len(result) == 2
```

**Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_select_representatives.py -v`
Expected: FAIL with `ImportError: cannot import name 'select_representative_comments'`

**Step 3: Write minimal implementation**

Add to `pipeline/cluster.py` after the existing `cluster_embeddings` function:

```python
def select_representative_comments(
    reduced: np.ndarray,
    labels: np.ndarray,
    comments: list[dict],
    cluster_id: int,
    n: int = 3,
) -> list[dict]:
    """Return the n comments closest to the cluster centroid in reduced embedding space."""
    mask = labels == cluster_id
    cluster_embeddings = reduced[mask]
    cluster_comments = [c for c, m in zip(comments, mask) if m]

    centroid = cluster_embeddings.mean(axis=0)
    distances = np.linalg.norm(cluster_embeddings - centroid, axis=1)
    nearest_indices = np.argsort(distances)[:n]

    return [cluster_comments[i] for i in nearest_indices]
```

**Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/test_select_representatives.py -v`
Expected: 2 passed

**Step 5: Commit**

```bash
git add pipeline/cluster.py tests/test_select_representatives.py
git commit -m "feat: add centroid-based representative comment selection"
```

---

### Task 2: Simplify `label.py` to remove representative selection

**Files:**
- Modify: `pipeline/label.py:1-53`
- Modify: `tests/test_label.py:1-45`

**Step 1: Update the test to match new schema**

Replace `tests/test_label.py` with:

```python
import json
from unittest.mock import MagicMock, patch

from pipeline.label import label_cluster, ThemeOutput


@patch("pipeline.label.openai.OpenAI")
def test_label_cluster_returns_theme_output(mock_openai_cls):
    """label_cluster should return a ThemeOutput with label and description only."""
    comments = [
        {"response_id": "R1", "department": "Eng", "question": "Q1", "comment": "Leadership needs to communicate better"},
        {"response_id": "R2", "department": "Sales", "question": "Q1", "comment": "We need more transparency from leaders"},
        {"response_id": "R3", "department": "Product", "question": "Q1", "comment": "Exec communication is lacking"},
    ]

    mock_client = MagicMock()
    mock_openai_cls.return_value = mock_client

    mock_message = MagicMock()
    mock_message.content = json.dumps({
        "label": "Leadership Communication",
        "description": "Employees want better communication from leadership",
    })
    mock_response = MagicMock()
    mock_response.choices = [MagicMock(message=mock_message)]
    mock_client.chat.completions.create.return_value = mock_response

    result = label_cluster(comments)

    assert isinstance(result, ThemeOutput)
    assert result.label == "Leadership Communication"
    assert result.description == "Employees want better communication from leadership"
    assert not hasattr(result, "representative_response_ids")


def test_theme_output_model():
    """ThemeOutput should have label and description only."""
    theme = ThemeOutput(
        label="Test Theme",
        description="A test theme",
    )
    assert theme.label == "Test Theme"
    assert theme.description == "A test theme"
```

**Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_label.py -v`
Expected: FAIL (ThemeOutput still expects `representative_response_ids`)

**Step 3: Update `pipeline/label.py`**

Replace entire file with:

```python
import json

import openai
from pydantic import BaseModel

LLM_MODEL = "gpt-4o-mini"


class ThemeOutput(BaseModel):
    label: str
    description: str


SYSTEM_PROMPT = """You are an analyst identifying themes in employee survey comments.
You will receive a set of comments that have been grouped by semantic similarity.
Your job is to:
1. Provide a short theme label (3-6 words)
2. Write a one-sentence description of the theme

Respond with valid JSON matching this schema:
{
  "label": "string",
  "description": "string"
}"""


def label_cluster(comments: list[dict]) -> ThemeOutput:
    """Use GPT-4o-mini to label a cluster of comments.

    Expects each comment dict to have at least 'response_id' and 'comment' keys.
    """
    client = openai.OpenAI()

    comments_text = "\n".join(
        f"[{c['response_id']}] {c['comment']}" for c in comments
    )

    response = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": comments_text},
        ],
        response_format={"type": "json_object"},
        temperature=0.2,
    )

    raw = json.loads(response.choices[0].message.content)
    return ThemeOutput(**raw)
```

**Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/test_label.py -v`
Expected: 2 passed

**Step 5: Commit**

```bash
git add pipeline/label.py tests/test_label.py
git commit -m "refactor: simplify label.py to return only label and description"
```

---

### Task 3: Rewire `main.py` orchestration and update integration test

**Files:**
- Modify: `main.py:1-88`
- Modify: `tests/test_main.py:1-46`

**Step 1: Update the integration test**

Replace `tests/test_main.py` with:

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
    )

    run_pipeline(str(csv_path), str(output_path))

    assert output_path.exists()
    data = json.loads(output_path.read_text())
    assert "themes" in data
    assert "metadata" in data
    assert data["metadata"]["total_comments"] == 6
    assert data["metadata"]["validity_index"] == 0.75
    # Representative comments should be present (selected by centroid proximity)
    for theme in data["themes"]:
        assert "representative_comments" in theme
        assert len(theme["representative_comments"]) <= 3
```

**Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_main.py -v`
Expected: FAIL (main.py still references `representative_response_ids`)

**Step 3: Update `main.py` orchestration**

Replace the `run_pipeline` function's imports and labeling loop. Add the import at the top:

```python
from pipeline.cluster import cluster_embeddings, select_representative_comments  # noqa: E402
```

Replace the labeling loop (lines 41-59) with:

```python
    print("Labeling themes...")
    themes = []
    for cluster_id in cluster_ids:
        cluster_comments = [c for c, label in zip(comments, labels) if label == cluster_id]
        theme = label_cluster(cluster_comments)
        representative = select_representative_comments(reduced, labels, comments, cluster_id, n=3)

        themes.append({
            "label": theme.label,
            "description": theme.description,
            "comment_count": len(cluster_comments),
            "representative_comments": representative,
        })
        print(f"  [{cluster_id}] {theme.label} ({len(cluster_comments)} comments)")
```

**Step 4: Run all tests**

Run: `uv run pytest -v`
Expected: All tests pass

**Step 5: Commit**

```bash
git add main.py tests/test_main.py
git commit -m "refactor: use centroid-based representative comment selection in pipeline"
```

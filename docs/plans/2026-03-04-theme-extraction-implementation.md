# Theme Extraction Pipeline Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Build a pipeline that reads survey comments from CSV, embeds them, clusters by semantic similarity, and uses an LLM to label themes and select representative quotes.

**Architecture:** Linear 4-stage pipeline (preprocess → embed → cluster → label) with each stage as a separate module under `pipeline/`. CLI entrypoint in `main.py` orchestrates the stages and writes JSON output.

**Tech Stack:** Python 3.14+, uv, OpenAI API (text-embedding-3-small + gpt-4o-mini), UMAP, HDBSCAN, pandas, Pydantic

**Design doc:** `docs/plans/2026-03-04-theme-extraction-design.md`

---

### Task 1: Project Setup and Dependencies

**Files:**
- Modify: `pyproject.toml`
- Create: `pipeline/__init__.py`

**Step 1: Add dependencies**

```bash
uv add openai pandas numpy umap-learn hdbscan pydantic
```

**Step 2: Create the pipeline package**

```bash
mkdir -p pipeline
touch pipeline/__init__.py
```

**Step 3: Verify environment works**

Run: `uv run python -c "import openai, pandas, numpy, umap, hdbscan, pydantic; print('OK')"`
Expected: `OK`

**Step 4: Commit**

```bash
git add pyproject.toml uv.lock pipeline/__init__.py
git commit -m "chore: add dependencies and pipeline package"
```

---

### Task 2: Preprocessing Module

**Files:**
- Create: `pipeline/preprocess.py`
- Create: `tests/test_preprocess.py`

**Step 1: Write the failing test**

Create `tests/test_preprocess.py`:

```python
import pandas as pd
from pipeline.preprocess import load_and_clean


def test_load_and_clean_drops_empty_comments():
    """Empty and whitespace-only comments should be removed."""
    df = pd.DataFrame({
        "response_id": ["R1", "R2", "R3"],
        "employee_id": ["E1", "E2", "E3"],
        "survey_name": ["S1", "S1", "S1"],
        "question": ["Q1", "Q1", "Q1"],
        "department": ["Eng", "Eng", "Eng"],
        "submitted_at": ["2024-01-01", "2024-01-01", "2024-01-01"],
        "comment": ["Great culture", "   ", ""],
    })
    result = load_and_clean(df)
    assert len(result) == 1
    assert result[0]["response_id"] == "R1"
    assert result[0]["comment"] == "Great culture"


def test_load_and_clean_drops_short_comments():
    """Comments shorter than 10 characters should be removed."""
    df = pd.DataFrame({
        "response_id": ["R1", "R2"],
        "employee_id": ["E1", "E2"],
        "survey_name": ["S1", "S1"],
        "question": ["Q1", "Q1"],
        "department": ["Eng", "Eng"],
        "submitted_at": ["2024-01-01", "2024-01-01"],
        "comment": ["Good", "I really enjoy the team culture here"],
    })
    result = load_and_clean(df)
    assert len(result) == 1
    assert result[0]["response_id"] == "R2"


def test_load_and_clean_strips_whitespace():
    """Comments should have leading/trailing whitespace stripped."""
    df = pd.DataFrame({
        "response_id": ["R1"],
        "employee_id": ["E1"],
        "survey_name": ["S1"],
        "question": ["Q1"],
        "department": ["Eng"],
        "submitted_at": ["2024-01-01"],
        "comment": ["  Great team environment  "],
    })
    result = load_and_clean(df)
    assert result[0]["comment"] == "Great team environment"


def test_load_and_clean_keeps_relevant_fields():
    """Output dicts should only contain response_id, department, question, comment."""
    df = pd.DataFrame({
        "response_id": ["R1"],
        "employee_id": ["E1"],
        "survey_name": ["S1"],
        "question": ["Q1"],
        "department": ["Eng"],
        "submitted_at": ["2024-01-01"],
        "comment": ["I love working here so much"],
    })
    result = load_and_clean(df)
    assert set(result[0].keys()) == {"response_id", "department", "question", "comment"}
```

**Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_preprocess.py -v`
Expected: FAIL — `ImportError: cannot import name 'load_and_clean'`

**Step 3: Write minimal implementation**

Create `pipeline/preprocess.py`:

```python
from pathlib import Path

import pandas as pd

MIN_COMMENT_LENGTH = 10
KEEP_COLUMNS = ["response_id", "department", "question", "comment"]


def load_csv(path: str | Path) -> pd.DataFrame:
    """Read the survey comments CSV into a DataFrame."""
    return pd.read_csv(path)


def load_and_clean(df: pd.DataFrame) -> list[dict]:
    """Clean comments and return list of dicts with relevant fields only.

    Drops empty, whitespace-only, and short (< 10 char) comments.
    Strips leading/trailing whitespace from comments.
    """
    df = df.copy()
    df["comment"] = df["comment"].astype(str).str.strip()
    df = df[df["comment"].str.len() >= MIN_COMMENT_LENGTH]
    return df[KEEP_COLUMNS].to_dict(orient="records")
```

**Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_preprocess.py -v`
Expected: All 4 tests PASS

**Step 5: Commit**

```bash
git add pipeline/preprocess.py tests/test_preprocess.py
git commit -m "feat: add preprocessing module with CSV loading and cleaning"
```

---

### Task 3: Embedding Module

**Files:**
- Create: `pipeline/embed.py`
- Create: `tests/test_embed.py`

**Step 1: Write the failing test**

Create `tests/test_embed.py`. We mock the OpenAI API to avoid real API calls in tests:

```python
from unittest.mock import MagicMock, patch

import numpy as np

from pipeline.embed import embed_comments

EMBEDDING_DIM = 1536


def _make_mock_embedding(dim: int = EMBEDDING_DIM) -> list[float]:
    return np.random.rand(dim).tolist()


@patch("pipeline.embed.openai.OpenAI")
def test_embed_comments_returns_numpy_array(mock_openai_cls):
    """embed_comments should return a numpy array of shape (n, 1536)."""
    comments = [
        {"response_id": "R1", "comment": "Great culture"},
        {"response_id": "R2", "comment": "Love the team"},
    ]

    mock_client = MagicMock()
    mock_openai_cls.return_value = mock_client

    mock_embedding_1 = MagicMock()
    mock_embedding_1.embedding = _make_mock_embedding()
    mock_embedding_2 = MagicMock()
    mock_embedding_2.embedding = _make_mock_embedding()

    mock_response = MagicMock()
    mock_response.data = [mock_embedding_1, mock_embedding_2]
    mock_client.embeddings.create.return_value = mock_response

    result = embed_comments(comments)

    assert isinstance(result, np.ndarray)
    assert result.shape == (2, EMBEDDING_DIM)
    mock_client.embeddings.create.assert_called_once()


@patch("pipeline.embed.openai.OpenAI")
def test_embed_comments_batches_large_inputs(mock_openai_cls):
    """Comments exceeding batch size should be split into multiple API calls."""
    comments = [{"response_id": f"R{i}", "comment": f"Comment {i}"} for i in range(150)]

    mock_client = MagicMock()
    mock_openai_cls.return_value = mock_client

    def make_response(n):
        mock_resp = MagicMock()
        mock_resp.data = [MagicMock(embedding=_make_mock_embedding()) for _ in range(n)]
        return mock_resp

    mock_client.embeddings.create.side_effect = [make_response(100), make_response(50)]

    result = embed_comments(comments)

    assert result.shape == (150, EMBEDDING_DIM)
    assert mock_client.embeddings.create.call_count == 2
```

**Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_embed.py -v`
Expected: FAIL — `ImportError: cannot import name 'embed_comments'`

**Step 3: Write minimal implementation**

Create `pipeline/embed.py`:

```python
import numpy as np
import openai

MODEL = "text-embedding-3-small"
BATCH_SIZE = 100


def embed_comments(comments: list[dict]) -> np.ndarray:
    """Generate embeddings for a list of comment dicts using OpenAI API.

    Sends comments in batches of BATCH_SIZE. Returns numpy array of shape (n, dim).
    Requires OPENAI_API_KEY environment variable to be set.
    """
    client = openai.OpenAI()
    texts = [c["comment"] for c in comments]
    all_embeddings = []

    for i in range(0, len(texts), BATCH_SIZE):
        batch = texts[i : i + BATCH_SIZE]
        response = client.embeddings.create(model=MODEL, input=batch)
        all_embeddings.extend([item.embedding for item in response.data])

    return np.array(all_embeddings)
```

**Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_embed.py -v`
Expected: All 2 tests PASS

**Step 5: Commit**

```bash
git add pipeline/embed.py tests/test_embed.py
git commit -m "feat: add embedding module with OpenAI batching"
```

---

### Task 4: Clustering Module

**Files:**
- Create: `pipeline/cluster.py`
- Create: `tests/test_cluster.py`

**Step 1: Write the failing test**

Create `tests/test_cluster.py`:

```python
import numpy as np

from pipeline.cluster import cluster_embeddings


def test_cluster_embeddings_returns_labels():
    """Should return integer labels array with same length as input."""
    rng = np.random.default_rng(42)
    # Create 3 obvious clusters of 20 points each in 2D, then pad to look like embeddings
    cluster_centers = [np.array([0, 0]), np.array([10, 0]), np.array([0, 10])]
    points = []
    for center in cluster_centers:
        points.append(rng.normal(loc=center, scale=0.3, size=(20, 2)))
    embeddings = np.vstack(points)

    labels = cluster_embeddings(embeddings)

    assert isinstance(labels, np.ndarray)
    assert len(labels) == 60
    # Should find at least 2 clusters (not all noise)
    unique_labels = set(labels)
    non_noise = unique_labels - {-1}
    assert len(non_noise) >= 2


def test_cluster_embeddings_noise_label():
    """Noise points should be labeled -1."""
    rng = np.random.default_rng(42)
    # One tight cluster + some scattered noise
    cluster = rng.normal(loc=[0, 0], scale=0.1, size=(20, 2))
    noise = rng.uniform(-100, 100, size=(5, 2))
    embeddings = np.vstack([cluster, noise])

    labels = cluster_embeddings(embeddings)

    assert -1 in labels
```

**Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_cluster.py -v`
Expected: FAIL — `ImportError: cannot import name 'cluster_embeddings'`

**Step 3: Write minimal implementation**

Create `pipeline/cluster.py`:

```python
import hdbscan
import numpy as np
import umap


def cluster_embeddings(
    embeddings: np.ndarray,
    umap_n_components: int = 15,
    umap_n_neighbors: int = 15,
    min_cluster_size: int = 5,
) -> np.ndarray:
    """Reduce dimensionality with UMAP then cluster with HDBSCAN.

    Returns array of integer cluster labels. Noise points are labeled -1.
    """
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

    return clusterer.labels_
```

**Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_cluster.py -v`
Expected: All 2 tests PASS

**Step 5: Commit**

```bash
git add pipeline/cluster.py tests/test_cluster.py
git commit -m "feat: add clustering module with UMAP and HDBSCAN"
```

---

### Task 5: Labeling Module

**Files:**
- Create: `pipeline/label.py`
- Create: `tests/test_label.py`

**Step 1: Write the failing test**

Create `tests/test_label.py`:

```python
import json
from unittest.mock import MagicMock, patch

from pipeline.label import label_cluster, ThemeOutput


@patch("pipeline.label.openai.OpenAI")
def test_label_cluster_returns_theme_output(mock_openai_cls):
    """label_cluster should return a ThemeOutput with label, description, and representative IDs."""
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
        "representative_response_ids": ["R1", "R3"],
    })
    mock_response = MagicMock()
    mock_response.choices = [MagicMock(message=mock_message)]
    mock_client.chat.completions.create.return_value = mock_response

    result = label_cluster(comments)

    assert isinstance(result, ThemeOutput)
    assert result.label == "Leadership Communication"
    assert "R1" in result.representative_response_ids
    assert len(result.representative_response_ids) >= 2


def test_theme_output_model():
    """ThemeOutput should validate correctly."""
    theme = ThemeOutput(
        label="Test Theme",
        description="A test theme",
        representative_response_ids=["R1", "R2"],
    )
    assert theme.label == "Test Theme"
    assert len(theme.representative_response_ids) == 2
```

**Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_label.py -v`
Expected: FAIL — `ImportError: cannot import name 'label_cluster'`

**Step 3: Write minimal implementation**

Create `pipeline/label.py`:

```python
import json

import openai
from pydantic import BaseModel

LLM_MODEL = "gpt-4o-mini"


class ThemeOutput(BaseModel):
    label: str
    description: str
    representative_response_ids: list[str]


SYSTEM_PROMPT = """You are an analyst identifying themes in employee survey comments.
You will receive a set of comments that have been grouped by semantic similarity.
Your job is to:
1. Provide a short theme label (3-6 words)
2. Write a one-sentence description of the theme
3. Select 2-5 response_ids of comments that best represent this theme

Respond with valid JSON matching this schema:
{
  "label": "string",
  "description": "string",
  "representative_response_ids": ["string"]
}"""


def label_cluster(comments: list[dict]) -> ThemeOutput:
    """Use GPT-4o-mini to label a cluster of comments and select representative quotes.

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

**Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_label.py -v`
Expected: All 2 tests PASS

**Step 5: Commit**

```bash
git add pipeline/label.py tests/test_label.py
git commit -m "feat: add labeling module with GPT-4o-mini and structured output"
```

---

### Task 6: Main Pipeline Orchestration

**Files:**
- Modify: `main.py`
- Create: `tests/test_main.py`

**Step 1: Write the failing test**

Create `tests/test_main.py`:

```python
import json
from unittest.mock import patch, MagicMock

import numpy as np

from main import run_pipeline


@patch("main.label_cluster")
@patch("main.embed_comments")
def test_run_pipeline_produces_valid_output(mock_embed, mock_label, tmp_path):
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

    # Mock embeddings: return random but consistent embeddings
    rng = np.random.default_rng(42)
    mock_embed.return_value = rng.random((6, 1536))

    # Mock labeler: return a theme for any cluster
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
```

**Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_main.py -v`
Expected: FAIL — `ImportError: cannot import name 'run_pipeline'`

**Step 3: Write the implementation**

Rewrite `main.py`:

```python
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from pipeline.preprocess import load_csv, load_and_clean
from pipeline.embed import embed_comments
from pipeline.cluster import cluster_embeddings
from pipeline.label import label_cluster


def run_pipeline(csv_path: str, output_path: str = "output/themes.json") -> None:
    """Run the full theme extraction pipeline."""
    print(f"Loading data from {csv_path}...")
    df = load_csv(csv_path)
    comments = load_and_clean(df)
    print(f"  {len(comments)} comments after cleaning (from {len(df)} rows)")

    print("Generating embeddings...")
    embeddings = embed_comments(comments)

    print("Clustering...")
    labels = cluster_embeddings(embeddings)
    cluster_ids = sorted(set(labels) - {-1})
    noise_count = int(np.sum(labels == -1))
    print(f"  Found {len(cluster_ids)} clusters, {noise_count} noise comments")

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

**Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_main.py -v`
Expected: PASS

**Step 5: Run ALL tests**

Run: `uv run pytest -v`
Expected: All tests PASS

**Step 6: Commit**

```bash
git add main.py tests/test_main.py
git commit -m "feat: add main pipeline orchestration with CLI entrypoint"
```

---

### Task 7: End-to-End Test with Real Data

This is a manual integration test to verify the full pipeline works.

**Step 1: Set API key and run**

```bash
export OPENAI_API_KEY="your-key-here"
uv run python main.py sample_data/survey_comments.csv output/themes.json
```

Expected: Pipeline completes, prints cluster info, writes `output/themes.json`.

**Step 2: Inspect output**

```bash
cat output/themes.json | python -m json.tool | head -50
```

Verify:
- Themes have sensible labels and descriptions
- Representative comments are verbatim from the CSV (not paraphrased)
- Each theme has 2-5 representative comments
- Metadata counts look reasonable

**Step 3: Add output dir to .gitignore and commit**

```bash
echo "output/" >> .gitignore
git add .gitignore
git commit -m "chore: add output directory to gitignore"
```

---

### Task 8: Update CLAUDE.md

**Files:**
- Modify: `CLAUDE.md`

**Step 1: Update CLAUDE.md with final architecture and commands**

Update to reflect the actual implemented structure, run commands, and test commands.

**Step 2: Commit**

```bash
git add CLAUDE.md
git commit -m "docs: update CLAUDE.md with pipeline architecture"
```

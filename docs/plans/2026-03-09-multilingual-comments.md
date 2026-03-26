# Multilingual Comment Handling Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Handle multilingual survey comments (including CJK) by switching from character-based to token-based minimum length filtering, and updating the labeling prompt to produce English labels for mixed-language input.

**Architecture:** Replace `MIN_COMMENT_LENGTH = 10` character filter with `MIN_TOKEN_COUNT = 3` using tiktoken's `cl100k_base` encoding. Update the labeling system prompt to handle multilingual input. No changes to embedding, clustering, or output.

**Tech Stack:** tiktoken (new dependency), existing OpenAI/pandas/pytest stack

---

### Task 1: Add tiktoken dependency

**Step 1: Install tiktoken**

Run: `uv add tiktoken`

**Step 2: Verify installation**

Run: `uv run python -c "import tiktoken; enc = tiktoken.get_encoding('cl100k_base'); print(enc.encode('hello world'))"`
Expected: `[15339, 1917]`

**Step 3: Commit**

```bash
git add pyproject.toml uv.lock
git commit -m "chore: add tiktoken dependency"
```

---

### Task 2: Update preprocess.py — token-based filtering (TDD)

**Files:**
- Modify: `pipeline/preprocess.py`
- Test: `tests/test_preprocess.py`

**Step 1: Update existing tests for token-based filtering**

In `tests/test_preprocess.py`, update `test_load_and_clean_drops_short_comments`:

```python
def test_load_and_clean_drops_short_comments():
    """Comments with fewer than 3 tokens should be removed."""
    df = pd.DataFrame({
        "response_id": ["R1", "R2"],
        "employee_id": ["E1", "E2"],
        "survey_name": ["S1", "S1"],
        "question": ["Q1", "Q1"],
        "department": ["Eng", "Eng"],
        "submitted_at": ["2024-01-01", "2024-01-01"],
        "comment": ["Ok", "I really enjoy the team culture here"],
    })
    result = load_and_clean(df)
    assert len(result) == 1
    assert result[0]["response_id"] == "R2"
```

Note: "Ok" is 1 token, well under the 3-token minimum. "Good" (the old test value) is also 1 token, but we change to "Ok" to be explicit about what we're testing.

**Step 2: Add test for CJK comments passing the filter**

Add to `tests/test_preprocess.py`:

```python
def test_load_and_clean_keeps_cjk_comments():
    """Chinese comments with enough tokens should be kept."""
    df = pd.DataFrame({
        "response_id": ["R1", "R2"],
        "employee_id": ["E1", "E2"],
        "survey_name": ["S1", "S1"],
        "question": ["Q1", "Q1"],
        "department": ["Eng", "Eng"],
        "submitted_at": ["2024-01-01", "2024-01-01"],
        "comment": ["好", "我非常喜欢这里的团队文化和工作环境"],
    })
    result = load_and_clean(df)
    assert len(result) == 1
    assert result[0]["response_id"] == "R2"
```

Note: "好" (good) is 1 token — too short. The longer Chinese sentence has many tokens.

**Step 3: Run tests to verify they fail**

Run: `uv run pytest tests/test_preprocess.py -v`
Expected: `test_load_and_clean_keeps_cjk_comments` FAIL (new test), `test_load_and_clean_drops_short_comments` may pass or fail depending on whether "Ok" happens to be under 10 chars (it is, so it should still pass with old logic — but we want to confirm).

**Step 4: Update `pipeline/preprocess.py` to use token-based filtering**

Replace the full file content with:

```python
from pathlib import Path

import pandas as pd
import tiktoken

MIN_TOKEN_COUNT = 3
KEEP_COLUMNS = ["response_id", "department", "question", "comment"]

_encoding = tiktoken.get_encoding("cl100k_base")


def _token_count(text: str) -> int:
    """Count the number of tokens in a string using cl100k_base encoding."""
    return len(_encoding.encode(text))


def load_csv(path: str | Path) -> pd.DataFrame:
    """Read the survey comments CSV into a DataFrame."""
    return pd.read_csv(path)


def load_and_clean(df: pd.DataFrame) -> list[dict]:
    """Clean comments and return list of dicts with relevant fields only.

    Drops empty, whitespace-only, and short (< 3 tokens) comments.
    Strips leading/trailing whitespace from comments.
    """
    df = df.copy()
    df["comment"] = df["comment"].astype(str).str.strip()
    df = df[df["comment"].apply(_token_count) >= MIN_TOKEN_COUNT]
    return df[KEEP_COLUMNS].to_dict(orient="records")
```

**Step 5: Run tests to verify they pass**

Run: `uv run pytest tests/test_preprocess.py -v`
Expected: All 5 tests PASS

**Step 6: Commit**

```bash
git add pipeline/preprocess.py tests/test_preprocess.py
git commit -m "feat: switch to token-based comment length filtering for multilingual support"
```

---

### Task 3: Update labeling prompt for multilingual input

**Files:**
- Modify: `pipeline/label.py`
- Test: `tests/test_label.py`

**Step 1: Update the system prompt in `pipeline/label.py`**

Replace the `SYSTEM_PROMPT` string with:

```python
SYSTEM_PROMPT = """You are an analyst identifying themes in employee survey comments.
You will receive a set of comments that have been grouped by semantic similarity.
Comments may be in various languages. Your job is to:
1. Provide a short theme label in English (3-6 words)
2. Write a one-sentence description of the theme in English

Respond with valid JSON matching this schema:
{
  "label": "string",
  "description": "string"
}"""
```

**Step 2: Run existing label tests to verify nothing breaks**

Run: `uv run pytest tests/test_label.py -v`
Expected: All tests PASS (the prompt change doesn't affect the mock-based tests)

**Step 3: Commit**

```bash
git add pipeline/label.py
git commit -m "feat: update labeling prompt for multilingual comment support"
```

---

### Task 4: Run full test suite and verify

**Step 1: Run all tests**

Run: `uv run pytest -v`
Expected: All tests PASS

**Step 2: Commit (if any fixes needed)**

Only if fixes were required.

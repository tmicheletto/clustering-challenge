from pathlib import Path

import pandas as pd
import tiktoken

MIN_TOKEN_COUNT = 3
KEEP_COLUMNS = ["response_id", "department", "question", "comment"]

# BPE tokenizer matching OpenAI's embedding model; used for token-based length filtering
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
    df = df.dropna(subset=["comment"])
    df["comment"] = df["comment"].astype(str).str.strip()
    df = df[df["comment"].apply(_token_count) >= MIN_TOKEN_COUNT]
    return df[KEEP_COLUMNS].to_dict(orient="records")

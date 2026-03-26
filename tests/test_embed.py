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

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

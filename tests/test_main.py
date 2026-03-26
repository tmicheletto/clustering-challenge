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

import pandas as pd
from pipeline.preprocess import load_and_clean


def test_load_and_clean_drops_empty_and_null_comments():
    """Empty, whitespace-only, and NaN comments should be removed."""
    df = pd.DataFrame({
        "response_id": ["R1", "R2", "R3", "R4"],
        "employee_id": ["E1", "E2", "E3", "E4"],
        "survey_name": ["S1", "S1", "S1", "S1"],
        "question": ["Q1", "Q1", "Q1", "Q1"],
        "department": ["Eng", "Eng", "Eng", "Eng"],
        "submitted_at": ["2024-01-01", "2024-01-01", "2024-01-01", "2024-01-01"],
        "comment": ["Great team culture", "   ", "", None],
    })
    result = load_and_clean(df)
    assert len(result) == 1
    assert result[0]["response_id"] == "R1"
    assert result[0]["comment"] == "Great team culture"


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

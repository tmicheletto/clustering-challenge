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

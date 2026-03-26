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

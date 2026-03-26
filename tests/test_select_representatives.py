import numpy as np

from pipeline.cluster import select_representative_comments


def test_select_representative_comments_returns_closest_to_centroid():
    """Should return the n comments closest to the cluster centroid."""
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

import numpy as np
from hdbscan.validity import validity_index


def compute_validity_index(embeddings: np.ndarray, labels: np.ndarray) -> float:
    """Compute the DBCV validity index for HDBSCAN clusters.

    Returns a float between -1 and 1. Higher values indicate
    better-defined clusters.
    """
    return float(validity_index(np.asarray(embeddings, dtype=np.float64), labels))

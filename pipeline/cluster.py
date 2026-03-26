import hdbscan
import numpy as np
import umap

RANDOM_SEED = 42


def cluster_embeddings(
    embeddings: np.ndarray,
    umap_n_components: int = 2,
    umap_n_neighbors: int = 30,
    min_dist=0.0,
    min_cluster_size: int = 5,
) -> tuple[np.ndarray, np.ndarray]:
    """Reduce dimensionality with UMAP then cluster with HDBSCAN.

    Returns (labels, reduced_embeddings). Noise points are labeled -1.
    """

    reducer = umap.UMAP(
        n_neighbors=umap_n_neighbors,
        n_components=umap_n_components,
        min_dist=min_dist,
        random_state=42,
    )
    reduced = reducer.fit_transform(embeddings)

    clusterer = hdbscan.HDBSCAN(
        min_cluster_size=min_cluster_size,
    )
    clusterer.fit(reduced)

    return clusterer.labels_, reduced


def select_representative_comments(
    reduced: np.ndarray,
    labels: np.ndarray,
    comments: list[dict],
    cluster_id: int,
    n: int = 3,
) -> list[dict]:
    """Return the n comments closest to the cluster centroid in reduced embedding space."""
    mask = labels == cluster_id
    cluster_embeddings = reduced[mask]
    cluster_comments = [c for c, m in zip(comments, mask) if m]

    centroid = cluster_embeddings.mean(axis=0)
    distances = np.linalg.norm(cluster_embeddings - centroid, axis=1)
    nearest_indices = np.argsort(distances)[:n]

    return [cluster_comments[i] for i in nearest_indices]

# Notebooks

## Prerequisites

- `OPENAI_API_KEY` set in environment or in `config/.env.local`
- Dependencies installed: `uv sync`

## Running

Start Jupyter from the project root:

```bash
uv run jupyter notebook notebooks/
```

Or open a specific notebook:

```bash
uv run jupyter notebook notebooks/evaluate_clustering.ipynb
```

## Notebooks

### evaluate_clustering.ipynb

Evaluates the quality of the UMAP + HDBSCAN clustering pipeline. Re-runs the pipeline stages (preprocess, embed, cluster) and produces diagnostic plots:

- **Loss vs k** — elbow plot sweeping `min_cluster_size` to find the optimal number of clusters
- **Cluster cardinality** — comment count per cluster
- **Cluster magnitude** — total point-to-centroid distance per cluster
- **Cardinality vs magnitude** — scatter plot identifying large but loose clusters
- **Cohesion** — mean distance to centroid per cluster
- **Silhouette score** — overall clustering quality metric
- **2D UMAP projection** — all comments colored by cluster assignment

Note: The notebook calls the OpenAI embeddings API, so each full run incurs API costs.

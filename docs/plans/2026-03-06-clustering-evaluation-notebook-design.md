# Clustering Evaluation Notebook Design

## Purpose

Jupyter notebook for evaluating the quality of the clustering pipeline output. Provides visual diagnostics to assess cluster quality, identify loose/large clusters, and find the optimal number of clusters.

## Data Access

The notebook imports pipeline modules directly (`preprocess`, `embed`, `cluster`) and re-runs the pipeline stages. Requires `OPENAI_API_KEY` for embedding generation.

## Notebook Sections

### 1. Setup & Data Loading
- Import pipeline modules and matplotlib
- Load CSV, clean comments, generate embeddings

### 2. Loss vs Number of Clusters (Elbow Plot)
- Sweep over `min_cluster_size` values (e.g. 3–30)
- For each value, run HDBSCAN clustering and compute:
  - Number of clusters (k)
  - Total point-to-centroid distance (loss)
- Line plot: loss (y) vs k (x)
- Analogous to k-means elbow plot — helps identify the sweet spot

### 3. Cluster Cardinality
- Bar chart of comment count per cluster (sorted descending)
- Uses default pipeline config (min_cluster_size=5)

### 4. Cluster Magnitude
- Bar chart of total point-to-centroid distance per cluster
- Centroid = mean embedding of cluster members
- Distance = sum of Euclidean distances from each point to its cluster centroid

### 5. Cardinality vs Magnitude
- Scatter plot: x=cardinality, y=magnitude
- Each point labeled with cluster ID
- Identifies clusters that are large but loose (high magnitude relative to cardinality)

### 6. Additional Diagnostics
- **Noise ratio**: % of comments labeled -1 (unclustered)
- **Silhouette score**: overall clustering quality metric
- **2D UMAP projection**: scatter plot of all comments colored by cluster
- **Mean cohesion per cluster**: magnitude / cardinality (average distance to centroid)

## Libraries
- `matplotlib` for all plots
- `numpy` for distance computations
- `sklearn.metrics.silhouette_score` for silhouette
- Pipeline modules: `preprocess`, `embed`, `cluster`

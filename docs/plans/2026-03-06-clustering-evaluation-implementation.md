# Clustering Evaluation Notebook Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Create a Jupyter notebook that evaluates clustering pipeline quality with cardinality, magnitude, loss-vs-k, and diagnostic plots.

**Architecture:** Single notebook (`notebooks/evaluate_clustering.ipynb`) that imports pipeline modules directly, re-runs preprocessing/embedding/clustering, and produces matplotlib visualizations. Needs `matplotlib`, `scikit-learn` as new dependencies.

**Tech Stack:** Jupyter, matplotlib, scikit-learn (silhouette_score), numpy, existing pipeline modules

---

### Task 1: Add dependencies

**Files:**
- Modify: `pyproject.toml:7-15` (add matplotlib, scikit-learn, jupyter to deps)

**Step 1: Add matplotlib, scikit-learn, and jupyter**

Run:
```bash
uv add matplotlib scikit-learn jupyter
```

**Step 2: Verify install**

Run:
```bash
uv run python -c "import matplotlib; import sklearn; print('ok')"
```
Expected: `ok`

**Step 3: Commit**

```bash
git add pyproject.toml uv.lock
git commit -m "chore: add matplotlib, scikit-learn, jupyter dependencies"
```

---

### Task 2: Create notebook with setup and data loading cells

**Files:**
- Create: `notebooks/evaluate_clustering.ipynb`

**Step 1: Create the notebooks directory**

```bash
mkdir -p notebooks
```

**Step 2: Create notebook with first two cells**

Create `notebooks/evaluate_clustering.ipynb` with these cells:

**Cell 1 (markdown):**
```markdown
# Clustering Pipeline Evaluation

Evaluates the quality of UMAP + HDBSCAN clustering on survey comment embeddings.
Produces diagnostic plots for cardinality, magnitude, loss-vs-k, and cluster separation.
```

**Cell 2 (code):**
```python
import sys
sys.path.insert(0, "..")

from dotenv import load_dotenv
load_dotenv("../config/.env.local")

import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import silhouette_score
import umap

from pipeline.preprocess import load_csv, load_and_clean
from pipeline.embed import embed_comments
from pipeline.cluster import cluster_embeddings
```

**Cell 3 (markdown):**
```markdown
## Load and embed comments
```

**Cell 4 (code):**
```python
df = load_csv("../sample_data/survey_comments.csv")
comments = load_and_clean(df)
embeddings = embed_comments(comments)
print(f"{len(comments)} comments, embedding shape: {embeddings.shape}")
```

**Step 3: Verify notebook runs**

Run:
```bash
cd notebooks && uv run jupyter nbconvert --to notebook --execute evaluate_clustering.ipynb --output /dev/null 2>&1 | tail -5; cd ..
```

Note: This will be slow (calls OpenAI embeddings API). Verify no import errors.

**Step 4: Commit**

```bash
git add notebooks/evaluate_clustering.ipynb
git commit -m "feat: add evaluation notebook with setup and data loading"
```

---

### Task 3: Add loss-vs-k elbow plot

**Files:**
- Modify: `notebooks/evaluate_clustering.ipynb` (add cells)

**Step 1: Add elbow plot cells**

**Cell 5 (markdown):**
```markdown
## Loss vs Number of Clusters

Sweep `min_cluster_size` from 3 to 30. For each, run HDBSCAN and compute total
point-to-centroid distance (loss). Plot loss against the resulting number of clusters.
```

**Cell 6 (code):**
```python
def compute_total_centroid_distance(embeddings, labels):
    """Total Euclidean distance from each point to its cluster centroid (excludes noise)."""
    total = 0.0
    for cid in set(labels):
        if cid == -1:
            continue
        mask = labels == cid
        members = embeddings[mask]
        centroid = members.mean(axis=0)
        total += np.linalg.norm(members - centroid, axis=1).sum()
    return total


min_sizes = range(3, 31)
results = []
for ms in min_sizes:
    labs = cluster_embeddings(embeddings, min_cluster_size=ms)
    k = len(set(labs) - {-1})
    loss = compute_total_centroid_distance(embeddings, labs)
    noise = int(np.sum(labs == -1))
    results.append({"min_cluster_size": ms, "k": k, "loss": loss, "noise": noise})
    print(f"min_cluster_size={ms:2d}  k={k:2d}  loss={loss:.1f}  noise={noise}")
```

**Cell 7 (code):**
```python
ks = [r["k"] for r in results]
losses = [r["loss"] for r in results]

fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(ks, losses, "o-", markersize=6)
for r in results:
    ax.annotate(f'ms={r["min_cluster_size"]}', (r["k"], r["loss"]),
                textcoords="offset points", xytext=(5, 5), fontsize=7, alpha=0.7)
ax.set_xlabel("Number of Clusters (k)")
ax.set_ylabel("Total Point-to-Centroid Distance (Loss)")
ax.set_title("Loss vs Number of Clusters")
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()
```

**Step 2: Commit**

```bash
git add notebooks/evaluate_clustering.ipynb
git commit -m "feat: add loss-vs-k elbow plot to evaluation notebook"
```

---

### Task 4: Add cardinality and magnitude bar charts

**Files:**
- Modify: `notebooks/evaluate_clustering.ipynb` (add cells)

**Step 1: Add default clustering + cardinality/magnitude cells**

**Cell 8 (markdown):**
```markdown
## Per-Cluster Analysis (default config)

Run clustering with default `min_cluster_size=5` and analyze each cluster.
```

**Cell 9 (code):**
```python
labels = cluster_embeddings(embeddings)
cluster_ids = sorted(set(labels) - {-1})
noise_count = int(np.sum(labels == -1))
print(f"{len(cluster_ids)} clusters, {noise_count} noise comments ({noise_count/len(labels)*100:.1f}%)")
```

**Cell 10 (code) — Cardinality:**
```python
cardinalities = []
for cid in cluster_ids:
    count = int(np.sum(labels == cid))
    cardinalities.append(count)

fig, ax = plt.subplots(figsize=(12, 5))
ax.bar(range(len(cluster_ids)), cardinalities)
ax.set_xticks(range(len(cluster_ids)))
ax.set_xticklabels([str(c) for c in cluster_ids], rotation=45)
ax.set_xlabel("Cluster ID")
ax.set_ylabel("Number of Comments")
ax.set_title("Cluster Cardinality")
ax.grid(True, alpha=0.3, axis="y")
plt.tight_layout()
plt.show()
```

**Cell 11 (code) — Magnitude:**
```python
magnitudes = []
for cid in cluster_ids:
    mask = labels == cid
    members = embeddings[mask]
    centroid = members.mean(axis=0)
    mag = np.linalg.norm(members - centroid, axis=1).sum()
    magnitudes.append(mag)

fig, ax = plt.subplots(figsize=(12, 5))
ax.bar(range(len(cluster_ids)), magnitudes)
ax.set_xticks(range(len(cluster_ids)))
ax.set_xticklabels([str(c) for c in cluster_ids], rotation=45)
ax.set_xlabel("Cluster ID")
ax.set_ylabel("Total Point-to-Centroid Distance")
ax.set_title("Cluster Magnitude")
ax.grid(True, alpha=0.3, axis="y")
plt.tight_layout()
plt.show()
```

**Step 2: Commit**

```bash
git add notebooks/evaluate_clustering.ipynb
git commit -m "feat: add cardinality and magnitude bar charts"
```

---

### Task 5: Add cardinality-vs-magnitude scatter and diagnostics

**Files:**
- Modify: `notebooks/evaluate_clustering.ipynb` (add cells)

**Step 1: Add cardinality vs magnitude scatter**

**Cell 12 (markdown):**
```markdown
## Cardinality vs Magnitude

Scatter plot to identify clusters that are large but loose (high magnitude relative to cardinality).
```

**Cell 13 (code):**
```python
fig, ax = plt.subplots(figsize=(8, 6))
ax.scatter(cardinalities, magnitudes, s=80, alpha=0.7)
for i, cid in enumerate(cluster_ids):
    ax.annotate(str(cid), (cardinalities[i], magnitudes[i]),
                textcoords="offset points", xytext=(5, 5), fontsize=9)
ax.set_xlabel("Cardinality (comment count)")
ax.set_ylabel("Magnitude (total centroid distance)")
ax.set_title("Cardinality vs Magnitude")
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()
```

**Step 2: Add cohesion bar chart**

**Cell 14 (markdown):**
```markdown
## Mean Cohesion per Cluster

Average distance to centroid (magnitude / cardinality). Lower = tighter cluster.
```

**Cell 15 (code):**
```python
cohesions = [m / c for m, c in zip(magnitudes, cardinalities)]

fig, ax = plt.subplots(figsize=(12, 5))
ax.bar(range(len(cluster_ids)), cohesions)
ax.set_xticks(range(len(cluster_ids)))
ax.set_xticklabels([str(c) for c in cluster_ids], rotation=45)
ax.set_xlabel("Cluster ID")
ax.set_ylabel("Mean Distance to Centroid")
ax.set_title("Cluster Cohesion (lower = tighter)")
ax.grid(True, alpha=0.3, axis="y")
plt.tight_layout()
plt.show()
```

**Step 3: Add silhouette score**

**Cell 16 (markdown):**
```markdown
## Silhouette Score

Overall clustering quality metric. Range [-1, 1], higher is better.
Computed only on clustered (non-noise) points.
```

**Cell 17 (code):**
```python
non_noise_mask = labels != -1
if non_noise_mask.sum() > 1 and len(set(labels[non_noise_mask])) > 1:
    score = silhouette_score(embeddings[non_noise_mask], labels[non_noise_mask])
    print(f"Silhouette score: {score:.4f}")
else:
    print("Cannot compute silhouette score (need >= 2 clusters with non-noise points)")
```

**Step 4: Add 2D UMAP projection**

**Cell 18 (markdown):**
```markdown
## 2D UMAP Projection

All comments projected to 2D and colored by cluster assignment. Noise points shown in grey.
```

**Cell 19 (code):**
```python
reducer_2d = umap.UMAP(n_components=2, metric="cosine", random_state=42)
proj = reducer_2d.fit_transform(embeddings)

fig, ax = plt.subplots(figsize=(10, 8))

# Plot noise points first in grey
noise_mask = labels == -1
if noise_mask.any():
    ax.scatter(proj[noise_mask, 0], proj[noise_mask, 1],
               c="lightgrey", s=10, alpha=0.5, label="noise")

# Plot each cluster
cmap = plt.cm.get_cmap("tab20", len(cluster_ids))
for i, cid in enumerate(cluster_ids):
    mask = labels == cid
    ax.scatter(proj[mask, 0], proj[mask, 1],
               c=[cmap(i)], s=15, alpha=0.7, label=f"cluster {cid}")

ax.set_title("2D UMAP Projection of Comments by Cluster")
ax.legend(bbox_to_anchor=(1.05, 1), loc="upper left", fontsize=7, ncol=2)
plt.tight_layout()
plt.show()
```

**Step 5: Commit**

```bash
git add notebooks/evaluate_clustering.ipynb
git commit -m "feat: add scatter plot, cohesion, silhouette, and UMAP projection"
```

---

### Task 6: Run full notebook and verify all plots render

**Step 1: Execute notebook end-to-end**

```bash
cd notebooks && uv run jupyter nbconvert --to notebook --execute evaluate_clustering.ipynb --ExecutePreprocessor.timeout=300 --output evaluate_clustering_executed.ipynb && cd ..
```

**Step 2: Verify output**

Check that `notebooks/evaluate_clustering_executed.ipynb` has output cells with no errors. Delete the executed copy:

```bash
rm notebooks/evaluate_clustering_executed.ipynb
```

**Step 3: Final commit**

```bash
git add notebooks/evaluate_clustering.ipynb
git commit -m "chore: verify notebook runs end-to-end"
```

import json
import sys
from pathlib import Path

from dotenv import load_dotenv

# Load env vars before importing pipeline modules because UMAP and HDBSCAN
# transitively import numba, which reads NUMBA_NUM_THREADS at import time to
# configure its thread pool. Once numba initialises, the env var is ignored.
load_dotenv("config/.env.local")

import numpy as np  # noqa: E402

from pipeline.preprocess import load_csv, load_and_clean  # noqa: E402
from pipeline.embed import embed_comments  # noqa: E402
from pipeline.cluster import cluster_embeddings, select_representative_comments  # noqa: E402
from pipeline.evaluate import compute_validity_index  # noqa: E402
from pipeline.label import label_cluster  # noqa: E402


def run_pipeline(csv_path: str, output_path: str = "output/themes.json") -> None:
    """Run the full theme extraction pipeline."""

    print(f"Loading data from {csv_path}...")
    df = load_csv(csv_path)
    comments = load_and_clean(df)
    print(f"  {len(comments)} comments after cleaning (from {len(df)} rows)")

    print("Generating embeddings...")
    embeddings = embed_comments(comments)

    print("Clustering...")
    labels, reduced = cluster_embeddings(embeddings)
    cluster_ids = sorted(set(labels) - {-1})
    noise_count = int(np.sum(labels == -1))
    print(f"  Found {len(cluster_ids)} clusters, {noise_count} noise comments")

    print("Evaluating clusters...")
    validity = compute_validity_index(reduced, labels)
    print(f"  DBCV validity index: {validity:.4f}")

    print("Labeling themes...")
    themes = []
    for cluster_id in cluster_ids:
        cluster_comments = [c for c, label in zip(comments, labels) if label == cluster_id]
        theme = label_cluster(cluster_comments)
        representative = select_representative_comments(reduced, labels, comments, cluster_id, n=3)

        themes.append({
            "label": theme.label,
            "description": theme.description,
            "comment_count": len(cluster_comments),
            "representative_comments": representative,
        })
        print(f"  [{cluster_id}] {theme.label} ({len(cluster_comments)} comments)")

    output = {
        "metadata": {
            "total_comments": len(comments),
            "clustered_comments": len(comments) - noise_count,
            "noise_comments": noise_count,
            "num_themes": len(themes),
            "validity_index": validity,
            "embedding_model": "text-embedding-3-small",
            "llm_model": "gpt-4o-mini",
        },
        "themes": themes,
    }

    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    output_file.write_text(json.dumps(output, indent=2))
    print(f"\nOutput written to {output_path}")


def main():
    csv_path = sys.argv[1] if len(sys.argv) > 1 else "sample_data/survey_comments.csv"
    output_path = sys.argv[2] if len(sys.argv) > 2 else "output/themes.json"
    run_pipeline(csv_path, output_path)


if __name__ == "__main__":
    main()

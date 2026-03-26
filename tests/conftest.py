import os

# Ensure reproducible UMAP/numba behavior in tests
os.environ["NUMBA_NUM_THREADS"] = "1"

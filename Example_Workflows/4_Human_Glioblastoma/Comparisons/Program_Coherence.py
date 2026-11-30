"""Definitions shared by the glioblastoma metric scripts: the spaces compared, the spots scored and
the UMAP density weights.

SPACES. Four neighbourhood spaces, each the space its own workflow builds its neighbour graph in:

    ESFS_ES_GSS    the 894 ES-GSS genes, log2(X+1)          correlation  (the ESFS embedding)
    ESFS_Top6000   the 6000 batch-filtered HVGs ES-GSS       correlation  (before gene clustering)
                   clustered, log2(X+1)
    Seurat         PCs 1-10 of the default workflow          euclidean    (FindNeighbors' dims)
    Scanpy         PCs 1-50 of the default workflow          euclidean    (neighbors' n_pcs=None)

valid_spots()     the spots every comparison is scored on
load_umap()       each space's 2D embedding
density_alpha()   each spot's local density in a 2D embedding, used as a spot weight

This file is imported by Batch_ASW.py, Program_Autocorrelation.py, GeneCluster_Autocorrelation.py
and Figure_Scripts/Plot_Ravi_Figure_Panels.py. It is not run on its own.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from workflow_paths import data, result, out
import numpy as np
import pandas as pd

SPACES = [("ESFS_ES_GSS",  "ESFS_Space_ES_GSS.npy",      None, "correlation"),
          ("ESFS_Top6000", "ESFS_Space_Top6000_ESS.npy", None, "correlation"),
          ("Seurat",       "Seurat_PCA.csv",             10,   "euclidean"),
          ("Scanpy",       "Scanpy_PCA.npy",             50,   "euclidean")]


def valid_spots():
    """Spots every comparison is scored on: those holding counts AND detecting at least one gene
    in both ESFS spaces. A spot with no detected ES-GSS gene has no correlation with anything --
    its profile is constant -- and standardising it gives a zero vector, which sits at the
    euclidean distance of a correlation-0.5 neighbour from EVERY spot. Left in, the 23 such spots
    became the nearest neighbours of 99% of all spots in the ESFS space. ESFS's own kNN
    (_precompute_knn_correlation) places them at correlation 0, so the ESFS embedding is not
    affected; they are simply excluded here, from every method, so all arms share one spot set.
    Cached as valid_spots.npy."""
    f = result("valid_spots.npy")
    if os.path.exists(f):
        return np.load(f)
    v = pd.read_csv(result("Spots.csv"))["total_counts"].values > 0
    for name in ["ESFS_Space_ES_GSS.npy", "ESFS_Space_Top6000_ESS.npy"]:
        X = np.load(result(name), mmap_mode="r")
        v &= np.asarray(X.max(1) > X.min(1)).ravel()
    np.save(out("valid_spots.npy"), v)
    print(f"valid spots: {int(v.sum())} of {len(v)}", flush=True)
    return v


UMAPS = {"ESFS_ES_GSS": "ES_UMAP_Embedding.npy", "ESFS_Top6000": "ES_UMAP_Embedding_Top6000.npy",
         "Seurat": "Seurat_umap_coordinates.csv", "Scanpy": "Scanpy_UMAP.npy"}


def load_umap(name, spots):
    path = result(UMAPS[name])
    if path.endswith(".csv"):
        df = pd.read_csv(path)
        assert np.array_equal(df["cell"].astype(str).values, spots), f"{path}: spot order differs"
        return df[["umap_1", "umap_2"]].values
    E = np.load(path)
    assert E.shape == (len(spots), 2), f"{path}: {E.shape}"
    return E


def density_alpha(E, bins=256, sigma=2.0, floor=0.03):
    """Each point's local density in a 2D embedding: a bins x bins histogram over the embedding's extent, Gaussian-smoothed (sigma in
    bins), read off at each point, divided by the 99th-percentile density, clipped to [floor, 1]."""
    from scipy.ndimage import gaussian_filter
    H, xe, ye = np.histogram2d(E[:, 0], E[:, 1], bins=bins)
    H = gaussian_filter(H, sigma)
    ix = np.clip(np.searchsorted(xe, E[:, 0], side="right") - 1, 0, bins - 1)
    iy = np.clip(np.searchsorted(ye, E[:, 1], side="right") - 1, 0, bins - 1)
    d = H[ix, iy]
    return np.clip(d / np.percentile(d, 99), floor, 1.0)



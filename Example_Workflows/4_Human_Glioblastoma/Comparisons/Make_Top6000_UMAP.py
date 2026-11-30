"""The cell UMAP of the 6000 batch-filtered HVGs, before ES-GSS gene clustering.

The counterpart of the saved ESFS embedding (ES_UMAP_Embedding.npy, the 894 ES-GSS genes),
built exactly as get_gene_cluster_cell_UMAPs builds it on CPU, with only the gene set changed:
log2(X+1) of the workflow's normalised matrix, an exact correlation kNN from ESFS's own
_precompute_knn_correlation (with a 2 GB working chunk, which changes memory but not the exact
kNN), then umap.UMAP(n_neighbors=50, min_dist=0.1, metric="correlation"). The workflow runs that
call with random_state=None. A seed is fixed here so this embedding is reproducible.

Program_Autocorrelation.py --merge reads this embedding for the density weights of the
ESFS_Top6000 space.

Reads:  ESFS_Space_Top6000_ESS.npy   (written by Prep_Inputs.py)
Writes: Outputs/ES_UMAP_Embedding_Top6000.npy
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from workflow_paths import data, result, out
import numpy as np


def main():
    import umap
    from esfs.plotting import _precompute_knn_correlation
    X = np.load(result("ESFS_Space_Top6000_ESS.npy"))
    print("input", X.shape, flush=True)
    knn = _precompute_knn_correlation(X, 50, memory_limit_gb=2.0)
    E = umap.UMAP(n_neighbors=50, metric="correlation", min_dist=0.1, n_components=2,
                  random_state=42, precomputed_knn=knn).fit(X).embedding_
    np.save(out("ES_UMAP_Embedding_Top6000.npy"), np.asarray(E, np.float32))
    print("wrote ES_UMAP_Embedding_Top6000.npy", E.shape, flush=True)


if __name__ == "__main__":
    main()

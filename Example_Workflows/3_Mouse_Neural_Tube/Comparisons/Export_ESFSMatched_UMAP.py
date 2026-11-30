"""Run the default Scanpy workflow's UMAP with the ESFS workflow's neighbour count and min_dist.
This is the Scanpy embedding that is drawn in the paper.

Everything in Delile2019_Scanpy_Workflow.py is left at its library default except the two
parameters being matched:

    sc.pp.neighbors   n_neighbors   15  ->  50      (ESFS get_gene_cluster_cell_UMAPs)
    sc.tl.umap        min_dist     0.5  ->  0.3     (ESFS get_gene_cluster_cell_UMAPs)

Everything else is untouched: n_pcs=None (all 50 default PCs), euclidean, random_state=0.

It starts from Scanpy_PCA.npy rather than re-running normalisation, HVG selection, scaling and
PCA. That export is the default workflow's own PCA space, and feeding it back through
neighbors() + umap() at the default settings reproduces Scanpy_UMAP.npy exactly (max abs diff
0.0), so the only thing that differs between the default embedding and the one written here is
the two parameters above.

sc.pp.neighbors only auto-selects X_pca when n_vars > 50, so use_rep must be passed explicitly
on the one-column placeholder used here; in the workflow the object had 2072 genes and
selected X_pca by itself.

Output: Outputs/Scanpy_UMAP_ESFSMatched.npy
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from workflow_paths import data, result, out
import numpy as np
import anndata as ad
import scanpy as sc
import scipy.sparse as sp

N_NEIGHBORS, MIN_DIST = 50, 0.3

PCA = np.load(result("Scanpy_PCA.npy"))
a = ad.AnnData(X=sp.csr_matrix((PCA.shape[0], 1), dtype=np.float32))
a.obsm["X_pca"] = PCA

sc.pp.neighbors(a, n_neighbors=N_NEIGHBORS, use_rep="X_pca")
sc.tl.umap(a, min_dist=MIN_DIST)

U = np.asarray(a.obsm["X_umap"])
np.save(out("Scanpy_UMAP_ESFSMatched.npy"), U)
print(f"wrote Scanpy_UMAP_ESFSMatched.npy {U.shape}  "
      f"n_neighbors={N_NEIGHBORS} min_dist={MIN_DIST}")
print("drift from the default-parameter embedding:",
      float(np.abs(U - np.load(result("Scanpy_UMAP.npy"))).max()))

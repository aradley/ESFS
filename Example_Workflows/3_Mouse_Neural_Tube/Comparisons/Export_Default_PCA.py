"""Export the PCA space of the default Scanpy workflow.

The neighbourhood purity comparison scores each workflow's own neighbour graph, which lives
in that workflow's PCA space -- not in its UMAP, which is a stochastic 2D projection that would
add its own distortion to the quantity being compared.

This repeats Delile2019_Scanpy_Workflow.py exactly up to sc.tl.pca() and stops there, so the
space exported here is the one that workflow's sc.pp.neighbors() call would have used.

Output: Outputs/Scanpy_PCA.npy   (n_cells x 50, the default n_comps)
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from workflow_paths import data, result, out
import numpy as np
import scanpy as sc

adata = sc.read_h5ad(data("Delile2019_Raw_Counts.h5ad"))
Cell_Names = np.asarray(adata.obs_names)

sc.pp.normalize_total(adata)
sc.pp.log1p(adata)
sc.pp.highly_variable_genes(adata)
sub_adata = adata[:, adata.var["highly_variable"]].copy()
sc.pp.scale(sub_adata)
sc.tl.pca(sub_adata)

PCA = np.asarray(sub_adata.obsm["X_pca"])
assert np.array_equal(Cell_Names, np.asarray(np.load(result("Scanpy_Cell_Names.npy"),
                                                     allow_pickle=True)))
np.save(out("Scanpy_PCA.npy"), PCA)
print("Wrote Scanpy_PCA.npy", PCA.shape, flush=True)

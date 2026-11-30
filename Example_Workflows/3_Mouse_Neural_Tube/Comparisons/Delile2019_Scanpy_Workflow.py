"""Scanpy comparison workflow - Delile et al. 2019 mouse neural tube scRNA-seq.

This is the DEFAULT Scanpy clustering workflow: every parameter is left at its library
default. No argument is supplied to any call. The workflow stops at the UMAP.

Its PCA space (Export_Default_PCA.py) is the starting point of the Scanpy embedding that is
drawn in the paper (Export_ESFSMatched_UMAP.py) and of the neighbourhood purity comparison.

Input : Data/Delile2019_Raw_Counts.h5ad   (raw integer counts, 25135 x 19179)
Output: Outputs/Scanpy_UMAP.npy                the default-parameter UMAP
        Outputs/Scanpy_HVG_Ranking.csv         every gene, most variable first
        Outputs/Scanpy_Cell_Names.npy          cell order, so arrays can be checked not assumed

Run with:
    python Delile2019_Scanpy_Workflow.py
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from workflow_paths import data, result, out

import numpy as np
import pandas as pd
import scanpy as sc

# -----------------------------------------------------------------------------
# The same counts the ESFS workflow starts from, so all three gene selection
# methods see an identical gene universe.
# -----------------------------------------------------------------------------
print("Reading Delile2019_Raw_Counts.h5ad", flush=True)
adata = sc.read_h5ad(data("Delile2019_Raw_Counts.h5ad"))
print("adata:", adata.shape, flush=True)
print("scanpy", sc.__version__, flush=True)

Cell_Names = np.asarray(adata.obs_names)

# -----------------------------------------------------------------------------
# Default Scanpy workflow
#
# normalize_total()        target_sum=None  -> median library size
# highly_variable_genes()  flavor="seurat", min_mean=0.0125, max_mean=3, min_disp=0.5
# scale()                  zero_center=True, max_value=None
# pca()                    n_comps=50, random_state=0
# neighbors()              n_neighbors=15, n_pcs=None, metric="euclidean", random_state=0
# umap()                   min_dist=0.5, spread=1.0, random_state=0
# -----------------------------------------------------------------------------
sc.pp.normalize_total(adata)
sc.pp.log1p(adata)
sc.pp.highly_variable_genes(adata)

print("highly variable genes selected:", int(adata.var["highly_variable"].sum()), flush=True)

# dispersions_norm is returned for EVERY gene whether or not it passes the default
# cutoffs, so the full ranking below is read off the same call the workflow uses - it is a
# record of that call, not an alteration of it. The ranking is what allows the Scanpy gene
# set to be size-matched to whatever number of genes ESFS selects.
Dispersion = np.nan_to_num(adata.var["dispersions_norm"].values.astype(float), nan=-np.inf)
Order = np.argsort(-Dispersion)

HVG_Ranking = pd.DataFrame({
    "gene": np.asarray(adata.var_names)[Order],
    "dispersions_norm": Dispersion[Order],
    "dispersions": adata.var["dispersions"].values[Order],
    "means": adata.var["means"].values[Order],
    "highly_variable": adata.var["highly_variable"].values[Order],
    "rank": np.arange(1, adata.shape[1] + 1),
})
HVG_Ranking.to_csv(out("Scanpy_HVG_Ranking.csv"), index=False)
print("Wrote Scanpy_HVG_Ranking.csv (" + str(HVG_Ranking.shape[0]) + " genes)", flush=True)

sub_adata = adata[:, adata.var["highly_variable"]].copy()
sc.pp.scale(sub_adata)
sc.tl.pca(sub_adata)
sc.pp.neighbors(sub_adata)
sc.tl.umap(sub_adata)

np.save(out("Scanpy_UMAP.npy"), sub_adata.obsm["X_umap"])
np.save(out("Scanpy_Cell_Names.npy"), Cell_Names)
print("Wrote Scanpy_UMAP.npy", sub_adata.obsm["X_umap"].shape, flush=True)

print("Done.", flush=True)

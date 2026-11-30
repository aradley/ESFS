"""Scanpy comparison workflow - Ravi et al. 2022 glioblastoma spatial transcriptomics.

The DEFAULT Scanpy workflow: every parameter is left at its library default and no argument is
supplied to any call. It is the Scanpy arm of the batch average silhouette width comparison
and of the program Moran's I comparison.

The PCA space is saved as well as the UMAP, because neighbourhoods are scored in the space the
workflow's own sc.pp.neighbors() call uses, not in the stochastic 2D projection of it.

Reads:  Data/Ravi2022_Combined.h5ad   (raw counts, 47999 spots x 33538 genes, 15 tumours)
Writes: Outputs/Scanpy_PCA.npy         (n_spots x 50, the default n_comps)
        Outputs/Scanpy_UMAP.npy
        Outputs/Scanpy_HVG_Ranking.csv every gene, most variable first
        Outputs/Scanpy_Cell_Names.npy  spot order, so arrays can be checked not assumed

    python Comparisons/Ravi2022_Scanpy_Workflow.py
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from workflow_paths import data, result, out
import numpy as np
import pandas as pd


def main():
    import scanpy as sc
    adata = sc.read_h5ad(data("Ravi2022_Combined.h5ad"))
    print("adata:", adata.shape, flush=True)
    Cell_Names = np.asarray(adata.obs_names).astype(str)

    # -------------------------------------------------------------------------
    # normalize_total()        target_sum=None  -> median library size
    # highly_variable_genes()  flavor="seurat", min_mean=0.0125, max_mean=3, min_disp=0.5
    # scale()                  zero_center=True, max_value=None
    # pca()                    n_comps=50
    # neighbors()              n_neighbors=15, n_pcs=None (all 50 PCs), metric="euclidean"
    # umap()                   min_dist=0.5
    # -------------------------------------------------------------------------
    sc.pp.normalize_total(adata)
    sc.pp.log1p(adata)
    sc.pp.highly_variable_genes(adata)
    print("highly variable genes selected:", int(adata.var["highly_variable"].sum()), flush=True)

    ### dispersions_norm is returned for every gene, so the ranking is a record of the same call
    Dispersion = np.nan_to_num(adata.var["dispersions_norm"].values.astype(float), nan=-np.inf)
    Order = np.argsort(-Dispersion)
    pd.DataFrame({"gene": np.asarray(adata.var_names)[Order],
                  "dispersions_norm": Dispersion[Order],
                  "highly_variable": adata.var["highly_variable"].values[Order],
                  "rank": np.arange(1, adata.shape[1] + 1)}).to_csv(
        out("Scanpy_HVG_Ranking.csv"), index=False)

    sub = adata[:, adata.var["highly_variable"]].copy()
    del adata
    sc.pp.scale(sub)
    sc.tl.pca(sub)
    sc.pp.neighbors(sub)
    sc.tl.umap(sub)

    np.save(out("Scanpy_PCA.npy"), np.asarray(sub.obsm["X_pca"], np.float32))
    np.save(out("Scanpy_UMAP.npy"), np.asarray(sub.obsm["X_umap"], np.float32))
    np.save(out("Scanpy_Cell_Names.npy"), Cell_Names)
    print("wrote Scanpy_PCA.npy", sub.obsm["X_pca"].shape, "and Scanpy_UMAP.npy", flush=True)


if __name__ == "__main__":
    main()

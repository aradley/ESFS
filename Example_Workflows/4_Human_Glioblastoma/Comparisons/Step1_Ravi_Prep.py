"""The counts object that Hotspot and cNMF read on the Ravi et al. 2022 glioblastoma data.

Both methods are given the gene universe the ESFS workflow uses: all genes that survive
sc.pp.filter_genes(min_cells=100). The counts are kept raw: Hotspot's DANB model and cNMF both
expect counts and do their own normalisation internally.

Reads:  Data/Ravi2022_Combined.h5ad
Writes: Outputs/ravi_counts.h5ad   raw counts after the min_cells filter, with spatial coordinates
                                   and the tumour sample in obs/obsm
        Outputs/ravi_obs.csv       sample labels and spatial coordinates

    python Comparisons/Step1_Ravi_Prep.py
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from workflow_paths import data, result, out
import anndata as ad, scanpy as sc

MIN_CELLS = 100

print("loading raw counts...", flush=True)
A = ad.read_h5ad(data("Ravi2022_Combined.h5ad"))
print(f"  {A.shape}", flush=True)
sc.pp.filter_genes(A, min_cells=MIN_CELLS)
print(f"  after filter_genes(min_cells={MIN_CELLS}): {A.shape}", flush=True)

A.obs[["sample"]].assign(x=A.obsm["spatial"][:, 0],
                         y=A.obsm["spatial"][:, 1]).to_csv(out("ravi_obs.csv"))
A.write_h5ad(out("ravi_counts.h5ad"), compression="gzip")
print(f"wrote ravi_counts.h5ad {A.shape}", flush=True)
print(f"samples: {A.obs['sample'].nunique()}", flush=True)

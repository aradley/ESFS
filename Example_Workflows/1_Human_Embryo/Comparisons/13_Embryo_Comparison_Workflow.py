"""The Seurat and Scanpy embeddings that the ESFS cell embedding is compared with.

    Seurat                    (3000 vst HVGs,       20 PCs)
    Scanpy                    (3000 seurat_v3 HVGs, 40 PCs)
    Seurat with IntegrateData (SCT anchors, 30 integrated PCs)
    Scanpy with Harmony       (Harmony on 40 PCs)

Distance metric. Every embedding uses Euclidean distance on principal components, the default of
both Scanpy and Seurat.

Candidate gene pool. All conditions select from the 16,527 genes that pass
esfs.create_scaled_matrix, rather than all 17,348. The 821 excluded genes are each
detected in <=50 of 7,732 cells. This keeps these panels comparable with the ESFS
embedding, which is itself built from that pool.

The Seurat workflow is emulated in Scanpy (LogNormalize + ScaleData + PCA on 20 PCs) so that one
script produces every embedding; the vst HVG ranking is the one written by
01_Embryo_Seurat_Workflow.R. The exception is Seurat with IntegrateData, which cannot be emulated:
SCT anchor integration is run by 04_Seurat_IntegrateData.R and its 30-dimension integrated PCA is read
back here.

Reads   Data/Compiled_Embryo_Data.h5ad, ES_adata.h5ad (gene names), Seurat_HVG_Ranking.csv,
        Cond10_Seurat_Integrated_PCA.csv
Writes  Comparison_Embeddings.npz (the latent spaces and the UMAPs)
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from workflow_paths import data, result, out
import os, warnings
import numpy as np, pandas as pd, scanpy as sc, anndata as ad, h5py, scipy.sparse as sp
warnings.filterwarnings("ignore")

SEED, N_HVG = 42, 3000

adata = sc.read_h5ad(data("Compiled_Embryo_Data.h5ad"))
cells = np.asarray(adata.obs_names).astype(str)
print(f"raw counts {adata.shape}")

# candidate pool: genes surviving esfs.create_scaled_matrix
with h5py.File(result("ES_adata.h5ad"), "r") as f:
    POOL = set(f["var"]["_index"][:].astype(str).tolist())
print(f"candidate pool {len(POOL)} genes")

# --- Scanpy HVGs: seurat_v3 on raw counts, as the ESFS workflow uses ---
tmp = adata.copy()
sc.pp.highly_variable_genes(tmp, flavor="seurat_v3", n_top_genes=4000)
score = np.nan_to_num(tmp.var["variances_norm"].values.astype(float), nan=-np.inf)
sc_rank = np.asarray(tmp.var_names).astype(str)[np.argsort(-score)]
del tmp
# --- Seurat HVGs: the vst ranking written by 01_Embryo_Seurat_Workflow.R ---
se = pd.read_csv(result("Seurat_HVG_Ranking.csv"))
col = "variance.standardized" if "variance.standardized" in se.columns else se.columns[1]
se_rank = se.sort_values(col, ascending=False).gene.astype(str).values
take = lambda r: [g for g in r if g in POOL][:N_HVG]
GENES = {"scanpy": take(sc_rank), "seurat": take(se_rank)}
print(f"HVG overlap between the two rankings: "
      f"{len(set(GENES['scanpy']) & set(GENES['seurat']))}/{N_HVG}")


def embed(genes, npcs, nnb, harmony=False):
    a = adata[:, list(genes)].copy()
    sc.pp.normalize_total(a, target_sum=1e4); sc.pp.log1p(a); sc.pp.scale(a, max_value=10)
    sc.tl.pca(a, svd_solver="arpack", random_state=SEED, n_comps=max(npcs, 50))
    X = np.asarray(a.obsm["X_pca"])
    if harmony:
        import harmonypy
        a.obs["Dataset"] = adata.obs["Dataset"].values
        ho = harmonypy.run_harmony(X, a.obs, ["Dataset"], random_state=SEED)
        Z = np.asarray(ho.Z_corr); X = Z.T if Z.shape[0] != len(cells) else Z
    X = X[:, :npcs]
    u = ad.AnnData(X); u.obs_names = cells
    sc.pp.neighbors(u, n_neighbors=nnb, n_pcs=0, metric="euclidean", random_state=SEED)
    sc.tl.umap(u, min_dist=0.1, random_state=SEED)
    return X, np.asarray(u.obsm["X_umap"])


RES = {}
print("\nSeurat");            RES["Seurat"] = embed(GENES["seurat"], 20, 30)
print("Scanpy");              RES["Scanpy"] = embed(GENES["scanpy"], 40, 50)
print("Scanpy with Harmony");            RES["Scanpy_Integrated"] = embed(GENES["scanpy"], 40, 50, harmony=True)

# Seurat with IntegrateData: read back the SCT anchor integration written by 04_Seurat_IntegrateData.R
f = result("Cond10_Seurat_Integrated_PCA.csv")
if os.path.exists(f):
    d = pd.read_csv(f)
    order = {c: i for i, c in enumerate(cells)}
    dashed = {c.replace("_", "-"): i for i, c in enumerate(cells)}
    idx = [order.get(c, dashed.get(c)) for c in d["cell"].astype(str)]
    assert None not in idx and len(set(idx)) == len(cells), "Seurat cell names did not map 1:1"
    X = np.zeros((len(cells), 30)); X[np.array(idx)] = d[[f"PC_{i}" for i in range(1, 31)]].values
    u = ad.AnnData(X); u.obs_names = cells
    sc.pp.neighbors(u, n_neighbors=30, n_pcs=0, metric="euclidean", random_state=SEED)
    sc.tl.umap(u, min_dist=0.1, random_state=SEED)
    RES["Seurat_Integrated"] = (X, np.asarray(u.obsm["X_umap"]))
    print("Seurat with IntegrateData: read from the output of 04_Seurat_IntegrateData.R")
else:
    print("Seurat with IntegrateData skipped: run 04_Seurat_IntegrateData.R first, so that "
          "Cond10_Seurat_Integrated_PCA.csv exists")

np.savez_compressed(out("Comparison_Embeddings.npz"), cells=cells,
                    dataset=adata.obs["Dataset"].astype(str).values,
                    timepoint=adata.obs["Timepoint"].astype(str).values,
                    **{f"latent_{k}": v[0] for k, v in RES.items()},
                    **{f"umap_{k}": v[1] for k, v in RES.items()})
print("\nwrote Comparison_Embeddings.npz:",
      ", ".join(f"{k} {v[0].shape[1]}D" for k, v in RES.items()))

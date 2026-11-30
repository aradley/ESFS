"""Gene sets for the embedding conditions that ESFS is compared with.

The choices follow Human_Embryo_Workflow.ipynb:

  N_Top        = 750
  HVG_Flavor   = "seurat_v3", fitted on raw counts, n_top_genes=4000, statistic variances_norm
  batch filter = genes with Dataset_Secondary_Features_ESSs > 0.01 against the dataset one-hot labels.
                 That varm is (genes x datasets), so a gene is excluded if any dataset exceeds the
                 threshold.
  gene set     = the first 750 of the ranking after removing the batch genes

The Seurat-flavoured conditions use the vst ranking written by 01_Embryo_Seurat_Workflow.R. Its
overlap with the seurat_v3 ranking is printed.

Reads   Data/Compiled_Embryo_Data.h5ad, ES_adata.h5ad (gene names and the dataset ESS matrix),
        ES_GSS_Genes.npy, Seurat_HVG_Ranking.csv
Writes  HVG_Scanpy_seurat_v3.csv, Gene_Sets.npz
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from workflow_paths import data, result, out
import os, warnings
import numpy as np, pandas as pd, scanpy as sc, h5py, scipy.sparse as sp
warnings.filterwarnings("ignore")

N_TOP, N_DEFAULT = 750, 3000

adata = sc.read_h5ad(data("Compiled_Embryo_Data.h5ad"))
var_raw = np.asarray(adata.var_names).astype(str)
print(f"raw counts: {adata.shape}")

# ---- ES batch gene filtering, as the workflow notebook derives it ----
with h5py.File(result("ES_adata.h5ad"), "r") as f:
    es_var = f["var"]["_index"][:].astype(str)
    g = f["varm"]["Dataset_Secondary_Features_ESSs"]
    if isinstance(g, h5py.Group):
        shape = tuple(g.attrs["shape"])
        M = sp.csc_matrix((g["data"][:], g["indices"][:], g["indptr"][:]), shape=shape).toarray()
    else:
        M = np.asarray(g[:])
        if M.ndim == 1:
            M = M.reshape(len(es_var), -1)
print(f"Dataset ESS matrix: {M.shape}  (genes x datasets)")
excl = set(es_var[(M > 0.01).any(axis=1)].tolist())
# the candidate pool every condition draws from: genes surviving create_scaled_matrix
var = es_var.copy()
print(f"batch-effect genes (any dataset ESS > 0.01): {len(excl)}")
print(f"candidate pool: {len(var)} genes "
      f"({len(var_raw) - len(var)} dropped by create_scaled_matrix, all detected in <=50 cells)")

# ---- Scanpy seurat_v3 ranking on raw counts ----
tmp = adata.copy()
sc.pp.highly_variable_genes(tmp, flavor="seurat_v3", n_top_genes=4000)
score = np.nan_to_num(tmp.var["variances_norm"].values.astype(float), nan=-np.inf)
sc_rank = np.asarray(tmp.var_names).astype(str)[np.argsort(-score)]
pd.DataFrame({"gene": sc_rank, "rank": np.arange(1, len(sc_rank) + 1)}).to_csv(
    out("HVG_Scanpy_seurat_v3.csv"), index=False)
del tmp
print(f"seurat_v3 ranking: top 5 {list(sc_rank[:5])}")

# ---- Seurat vst ranking from 01_Embryo_Seurat_Workflow.R ----
se = pd.read_csv(result("Seurat_HVG_Ranking.csv"))
col = "variance.standardized" if "variance.standardized" in se.columns else se.columns[1]
se_rank = se.sort_values(col, ascending=False).gene.astype(str).values
print(f"Seurat vst ranking: top 5 {list(se_rank[:5])}")
ov = len(set(sc_rank[:750]) & set(se_rank[:750]))
print(f"seurat_v3 vs Seurat-vst top-750 overlap: {ov}/750 ({100*ov/750:.1f}%)")


def take(rank, n, filt):
    g = rank[np.isin(rank, var)]
    if filt:
        g = g[~np.isin(g, list(excl))]
    return g[:n]


SETS = {
    "scanpy750_ESS":  take(sc_rank, N_TOP, True),      # cond 1, 4
    "scanpy750_raw":  take(sc_rank, N_TOP, False),     # cond 2, 3
    "seurat750_ESS":  take(se_rank, N_TOP, True),      # cond 6
    "seurat750_raw":  take(se_rank, N_TOP, False),     # cond 5
    "scanpy3000_raw": take(sc_rank, N_DEFAULT, False), # cond 7
    "seurat3000_raw": take(se_rank, N_DEFAULT, False), # cond 8
}
np.savez_compressed(out("Gene_Sets.npz"),
                    ess_batch_genes=np.array(sorted(excl & set(var.tolist()))), **SETS)
print("\ngene sets:")
for k, v in SETS.items():
    print(f"  {k:<16} {len(v):5d}")
a, b = set(SETS["scanpy750_ESS"]), set(SETS["scanpy750_raw"])
print(f"\nESS filter changes the scanpy top-750 by {len(b-a)} genes; overlap {len(a&b)}")
gss = set(np.load(result("ES_GSS_Genes.npy"), allow_pickle=True).astype(str).tolist())
print(f"overlap with published ES_GSS_Genes (n={len(gss)}): "
      f"scanpy750_ESS {len(gss & a)}/750, scanpy750_raw {len(gss & b)}/750")
assert set(SETS["scanpy750_ESS"]) == gss, "condition 1 must reproduce ES_GSS_Genes exactly"
print("CHECK PASSED: condition 1 reproduces ES_GSS_Genes exactly")

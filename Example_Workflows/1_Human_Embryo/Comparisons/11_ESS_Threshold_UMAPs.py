"""UMAPs of the ESFS embedding at five thresholds of ES batch gene filtering.

Five thresholds evenly spaced on a log axis, a factor of ~sqrt(10) apart, anchored on the workflow's
value: 0.001, 0.003, 0.01, 0.03, 0.1. All five are points of the sweep of
10_ESS_Threshold_Sweep.py.

The loosest of the five stands in for no filtering at all: at t = 0.1 only 426 of the 16,527
genes are excluded and its top-750 set shares all but a handful of genes with the unfiltered
set. The exact overlap is computed and printed.

Pipeline identical to condition 1 of 03_Run_Conditions.py: the same latent space, the same
correlation metric, n_neighbors=50, min_dist=0.1, random_state=42. The self-check is that
t = 0.01 reproduces UMAPs.npz["1_scanpy750_ESS_corr"].

UMAP axes carry no units and each run picks its own orientation, so for display every embedding
is rotated and reflected onto the t = 0.01 one by orthogonal Procrustes. That is a rigid
transform: it cannot move a cell relative to its neighbours. Both the raw and the aligned
coordinates are saved.

Reads   Data/Compiled_Embryo_Data.h5ad, ES_adata.h5ad (gene names and the dataset ESS matrix),
        HVG_Scanpy_seurat_v3.csv, UMAPs.npz
Writes  ESS_Threshold_UMAPs.npz
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from workflow_paths import data, result, out
import os, warnings
import numpy as np, pandas as pd, scanpy as sc, anndata as ad, h5py, scipy.sparse as sp
from scipy.linalg import orthogonal_procrustes
warnings.filterwarnings("ignore")

SEED, N_TOP, NNB = 42, 750, 50
THRESHOLDS = [0.001, 0.003, 0.01, 0.03, 0.1]
REF = 0.01

with h5py.File(result("ES_adata.h5ad"), "r") as f:
    es_var = f["var"]["_index"][:].astype(str)
    g = f["varm"]["Dataset_Secondary_Features_ESSs"]
    M = np.asarray(g[:]) if not isinstance(g, h5py.Group) else sp.csc_matrix(
        (g["data"][:], g["indices"][:], g["indptr"][:]), shape=tuple(g.attrs["shape"])).toarray()
ess_max = M.max(1)
rank = pd.read_csv(result("HVG_Scanpy_seurat_v3.csv")).gene.astype(str).values
rank = rank[np.isin(rank, es_var)]
rank_ess = np.array([dict(zip(es_var.tolist(), ess_max.tolist()))[g] for g in rank])

base = sc.read_h5ad(data("Compiled_Embryo_Data.h5ad"))
cells = np.asarray(base.obs_names).astype(str)
ds = base.obs["Dataset"].astype(str).values
tp = base.obs["Timepoint"].astype(str).values

nofilter = set(rank[:N_TOP].tolist())
ov = len(set(rank[rank_ess <= 0.1][:N_TOP].tolist()) & nofilter)
print(f"t = 0.1 shares {ov}/{N_TOP} genes with the unfiltered top 750 "
      f"({N_TOP - ov} differ), and removes {int((ess_max > 0.1).sum())} of {len(es_var)} genes")

UM = {}
for t in THRESHOLDS:
    genes = rank[rank_ess <= t][:N_TOP]
    assert len(genes) == N_TOP
    a = base[:, list(genes)].copy()
    sc.pp.normalize_total(a, target_sum=1e4, exclude_highly_expressed=True)
    sc.pp.scale(a, max_value=10, zero_center=False)
    X = a.X.toarray() if sp.issparse(a.X) else np.asarray(a.X)
    au = ad.AnnData(np.log2(X + 1)); au.obs_names = cells
    sc.pp.neighbors(au, n_neighbors=NNB, n_pcs=0, metric="correlation", random_state=SEED)
    sc.tl.umap(au, min_dist=0.1, random_state=SEED)
    UM[f"{t:g}"] = np.asarray(au.obsm["X_umap"], np.float32)
    print(f"  t = {t:<7g} umap done", flush=True)

ref = np.load(result("UMAPs.npz"), allow_pickle=True)["1_scanpy750_ESS_corr"]
assert np.allclose(UM[f"{REF:g}"], ref, atol=1e-4), \
    "t = 0.01 does not reproduce the stored condition-1 UMAP"
print(f"CHECK PASSED: t = {REF:g} reproduces UMAPs.npz['1_scanpy750_ESS_corr']")

# rigid alignment onto the reference panel, for display only
A = {}
C0 = UM[f"{REF:g}"] - UM[f"{REF:g}"].mean(0)
for k, V in UM.items():
    Vc = V - V.mean(0)
    Rm, _ = orthogonal_procrustes(Vc, C0)
    A[k] = (Vc @ Rm).astype(np.float32)
    assert abs(abs(np.linalg.det(Rm)) - 1) < 1e-6, "Procrustes matrix is not orthogonal"

np.savez_compressed(out("ESS_Threshold_UMAPs.npz"), cells=cells, dataset=ds, timepoint=tp,
                    thresholds=np.array(THRESHOLDS),
                    **{f"raw_{k}": v for k, v in UM.items()},
                    **{f"aligned_{k}": v for k, v in A.items()})
print("wrote ESS_Threshold_UMAPs.npz")

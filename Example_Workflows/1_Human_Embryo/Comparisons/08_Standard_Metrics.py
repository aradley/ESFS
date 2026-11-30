"""Standard batch-mixing metrics for every condition, alongside the bounded score of 07_Score_Mixing.py.

  iLISI        harmonypy's Local Inverse Simpson's Index on the Dataset label. This is the
               inverse-Simpson (Gini-Simpson family) measure: the effective number of datasets
               represented in each cell's neighbourhood. Ranges 1 (only its own study nearby)
               to n_batches = 8 (all studies equally represented). Higher is better.
  batch ASW    scib's batch silhouette: 1 - |silhouette(batch labels)|, averaged. A cell whose
               batch forms no cluster scores near 1. Higher is better.
  kBET-like    per-cell chi-square of the k=30 batch composition against the expected
               composition; reported as the acceptance rate (fraction of cells not rejected at
               alpha=0.05). Higher is better.

Each is computed twice: on all cells, and within timepoint (expectations taken from the cells
sharing that timepoint, and for ASW/kBET restricted to same-timepoint comparisons). The studies
here sampled different developmental windows, so the unconditioned versions are expected to
penalise stage separation as though it were batch effect.

The latent spaces are saved to Latents.npz. If Latents.npz already exists it is read and no latent
space is recomputed.

Reads   Data/Compiled_Embryo_Data.h5ad, Gene_Sets.npz, Cond10_Seurat_Integrated_PCA.csv, Latents.npz (if present)
Writes  Latents.npz, Standard_Metrics.csv
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from workflow_paths import data, result, out
import os, warnings
import numpy as np, pandas as pd, scanpy as sc, anndata as ad, scipy.sparse as sp
from sklearn.metrics import silhouette_samples
from scipy.stats import chi2
warnings.filterwarnings("ignore")

SEED, KMIX = 42, 30
GS = np.load(result("Gene_Sets.npz"), allow_pickle=True)
base = sc.read_h5ad(data("Compiled_Embryo_Data.h5ad"))
cells = np.asarray(base.obs_names).astype(str)
ds = base.obs["Dataset"].astype(str).values
tp = base.obs["Timepoint"].astype(str).values
N = len(cells)
CONDS = [("1_scanpy750_ESS_corr","scanpy750_ESS","esfs",None),
         ("2_scanpy750_raw_corr","scanpy750_raw","esfs",None),
         ("3_scanpy750_raw_pca","scanpy750_raw","scanpy",40),
         ("4_scanpy750_ESS_pca","scanpy750_ESS","scanpy",40),
         ("5_seurat750_raw_pca","seurat750_raw","seurat",20),
         ("6_seurat750_ESS_pca","seurat750_ESS","seurat",20),
         ("7_scanpy3000_default","scanpy3000_raw","scanpy",40),
         ("8_seurat3000_default","seurat3000_raw","seurat",20),
         ("9_scanpy3000_harmony","scanpy3000_raw","harmony",40)]

def latent(genes, style, npcs):
    a = base[:, list(genes)].copy()
    if style == "esfs":
        sc.pp.normalize_total(a, target_sum=1e4, exclude_highly_expressed=True)
        sc.pp.scale(a, max_value=10, zero_center=False)
        X = a.X.toarray() if sp.issparse(a.X) else np.asarray(a.X)
        return np.log2(X + 1)
    sc.pp.normalize_total(a, target_sum=1e4); sc.pp.log1p(a); sc.pp.scale(a, max_value=10)
    sc.tl.pca(a, svd_solver="arpack", random_state=SEED, n_comps=max(npcs, 50))
    X = np.asarray(a.obsm["X_pca"])
    if style == "harmony":
        import harmonypy
        a.obs["Dataset"] = ds
        ho = harmonypy.run_harmony(X, a.obs, ["Dataset"], random_state=SEED)
        Z = np.asarray(ho.Z_corr); X = Z.T if Z.shape[0] != N else Z
    return X[:, :npcs]

if os.path.exists(result("Latents.npz")):
    _Z = np.load(result("Latents.npz"), allow_pickle=True)
    L = {k: _Z[k] for k in _Z.files if k not in ("cells", "dataset", "timepoint")}
    print(f"reusing Latents.npz ({len(L)} conditions)")
    CONDS = []
else:
    L = {}
for tag, gk, style, npcs in CONDS:
    L[tag] = np.asarray(latent(GS[gk].astype(str), style, npcs), np.float32)
    print(f"  latent {tag} {L[tag].shape}", flush=True)
if "10_seurat3000_integrated" not in L:
  d = pd.read_csv(result("Cond10_Seurat_Integrated_PCA.csv"))
  order = {c: i for i, c in enumerate(cells)}; dashed = {c.replace("_","-"): i for i,c in enumerate(cells)}
  idx = np.array([order.get(c, dashed.get(c)) for c in d["cell"].astype(str)])
  X10 = np.zeros((N, 30), np.float32); X10[idx] = d[[f"PC_{i}" for i in range(1,31)]].values
  L["10_seurat3000_integrated"] = X10
  np.savez_compressed(out("Latents.npz"), cells=cells, dataset=ds, timepoint=tp, **L)
  print("saved Latents.npz")

from harmonypy.lisi import compute_lisi
meta = pd.DataFrame({"Dataset": ds, "Timepoint": tp})
rows = []
# Conditions 1 and 2 use CORRELATION distance, but compute_lisi has no metric argument and
# silhouette defaults to Euclidean. For row-standardised vectors squared Euclidean distance is
# a monotone function of correlation distance (d^2 = 2d(1-r)), so z-scoring each CELL makes the
# Euclidean geometry these functions assume equivalent to the correlation geometry the
# embedding was actually built with. Without this the two ESFS-style conditions would be scored
# in a metric they never used.
CORR_CONDS = {"1_scanpy750_ESS_corr", "2_scanpy750_raw_corr"}
for tag in sorted(L, key=lambda t: int(t.split("_")[0])):
    X = np.asarray(L[tag], np.float64)
    if tag in CORR_CONDS:
        X = X - X.mean(1, keepdims=True)
        X = X / np.maximum(X.std(1, keepdims=True), 1e-9)
    il = compute_lisi(X, meta, ["Dataset"], perplexity=KMIX)[:, 0]
    sil = silhouette_samples(X, ds)
    asw = float(np.mean(1 - np.abs(sil)))
    # kBET-like acceptance against the global batch frequencies
    from sklearn.neighbors import NearestNeighbors
    ind = NearestNeighbors(n_neighbors=KMIX+1).fit(X).kneighbors(X, return_distance=False)[:,1:]
    uds = sorted(set(ds)); gfreq = np.array([ (ds==u).mean() for u in uds])
    obs = np.stack([(ds[ind]==u).sum(1) for u in uds], 1)
    exp = gfreq*KMIX
    stat = ((obs-exp)**2/np.maximum(exp,1e-9)).sum(1)
    acc = float(np.mean(stat < chi2.ppf(0.95, len(uds)-1)))
    # within-timepoint versions
    il_t, asw_t, acc_t = [], [], []
    for t in sorted(set(tp)):
        m = tp == t
        if m.sum() < KMIX+2 or len(set(ds[m])) < 2: continue
        Xt = X[m]
        il_t.append(compute_lisi(Xt, pd.DataFrame({"Dataset": ds[m]}), ["Dataset"],
                                 perplexity=min(KMIX, (m.sum()-2)//3))[:,0].mean())
        asw_t.append(np.mean(1-np.abs(silhouette_samples(Xt, ds[m]))))
        k = min(KMIX, m.sum()-1)
        it = NearestNeighbors(n_neighbors=k+1).fit(Xt).kneighbors(Xt, return_distance=False)[:,1:]
        u2 = sorted(set(ds[m])); gf = np.array([(ds[m]==u).mean() for u in u2])
        ob = np.stack([(ds[m][it]==u).sum(1) for u in u2],1); ex = gf*k
        st = ((ob-ex)**2/np.maximum(ex,1e-9)).sum(1)
        acc_t.append(float(np.mean(st < chi2.ppf(0.95, len(u2)-1))))
    rows.append(dict(condition=tag, iLISI=float(il.mean()), batch_ASW=asw, kBET_acceptance=acc,
                     iLISI_within_tp=float(np.mean(il_t)), batch_ASW_within_tp=float(np.mean(asw_t)),
                     kBET_within_tp=float(np.mean(acc_t))))
    print(f"  {tag:<26} iLISI {il.mean():.3f}  ASW {asw:.3f}  kBET {acc:.3f}", flush=True)
R = pd.DataFrame(rows).sort_values("condition", key=lambda s: s.str.split("_").str[0].astype(int))
R.to_csv(out("Standard_Metrics.csv"), index=False)
print("\n" + R.round(3).to_string(index=False))

"""Embed the cells under nine conditions, save the UMAPs and kNN indices, and score dataset mixing two ways.

The conditions cross the gene set (750 or 3000 highly variable genes, with or without ES batch gene
filtering, ranked by Scanpy seurat_v3 or by Seurat vst) with the latent space (ESFS: correlation
distance on the log-transformed scaled counts; Scanpy and Seurat: principal components and Euclidean
distance; Scanpy with Harmony). The tenth condition, Seurat with IntegrateData, is added by
05_Add_Seurat_IntegrateData.py.

Why two scores. The global score assumes every dataset could in principle neighbour every other, i.e.
that its floor is (n_d - 1)/(N - 1). That is wrong here, because the studies sampled different
developmental windows. Petropoulos2016 covers only E3-E7 and is 86.4% of all E3 cells, 83.4%
of E4 and 59.7% of E5; Zhou2019 covers E6-E14 and is 97.2% of E8 and 94.9% of E10. A
Petropoulos cell at E3 has only 13.6% non-Petropoulos cells at its stage anywhere in the data,
so ~86% same-dataset neighbours there is perfect mixing, yet the global score calls it 0.90.
The global metric therefore charges developmental-stage separation to batch effect.

  segregation_global       floor (n_d - 1)/(N - 1)
  segregation_conditioned  floor (n_{d,t} - 1)/(N_t - 1) per cell, using that cell's timepoint
                           -- asks only whether studies that sampled the same stage mix

Both use the same fixed k=30 and the same ceiling min(k, n-1)/k, so they differ only in the
baseline they are measured against.

Reads   Data/Compiled_Embryo_Data.h5ad, Gene_Sets.npz
Writes  UMAPs.npz, KNN_Indices.npz, Mixing_Scores.csv, Conditions.csv
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from workflow_paths import data, result, out
import os, warnings
import numpy as np, pandas as pd, scanpy as sc, anndata as ad
import scanpy.external as sce, scipy.sparse as sp
from sklearn.neighbors import NearestNeighbors
warnings.filterwarnings("ignore")

SEED, KMIX = 42, 30
GS = np.load(result("Gene_Sets.npz"), allow_pickle=True)
base = sc.read_h5ad(data("Compiled_Embryo_Data.h5ad"))
cells = np.asarray(base.obs_names).astype(str)
ds = base.obs["Dataset"].astype(str).values
tp = base.obs["Timepoint"].astype(str).values
N = len(cells)

CONDITIONS = [
    ("1_scanpy750_ESS_corr",   "scanpy750_ESS",  "esfs",   None, 50),
    ("2_scanpy750_raw_corr",   "scanpy750_raw",  "esfs",   None, 50),
    ("3_scanpy750_raw_pca",    "scanpy750_raw",  "scanpy", 40,   50),
    ("4_scanpy750_ESS_pca",    "scanpy750_ESS",  "scanpy", 40,   50),
    ("5_seurat750_raw_pca",    "seurat750_raw",  "seurat", 20,   30),
    ("6_seurat750_ESS_pca",    "seurat750_ESS",  "seurat", 20,   30),
    ("7_scanpy3000_default",   "scanpy3000_raw", "scanpy", 40,   50),
    ("8_seurat3000_default",   "seurat3000_raw", "seurat", 20,   30),
    ("9_scanpy3000_harmony",   "scanpy3000_raw", "harmony", 40,  50),
]


def latent(genes, style, npcs):
    a = base[:, list(genes)].copy()
    if style == "esfs":
        sc.pp.normalize_total(a, target_sum=1e4, exclude_highly_expressed=True)
        sc.pp.scale(a, max_value=10, zero_center=False)
        X = a.X.toarray() if sp.issparse(a.X) else np.asarray(a.X)
        return np.log2(X + 1), "correlation"
    sc.pp.normalize_total(a, target_sum=1e4); sc.pp.log1p(a); sc.pp.scale(a, max_value=10)
    sc.tl.pca(a, svd_solver="arpack", random_state=SEED, n_comps=max(npcs, 50))
    if style == "harmony":
        a.obs["Dataset"] = ds
        # scanpy.external.pp.harmony_integrate is a thin wrapper over harmonypy.run_harmony;
        # this installed combination mis-shapes the result, so call harmonypy directly and
        # orient the output explicitly, which is what the wrapper is supposed to do.
        import harmonypy
        ho = harmonypy.run_harmony(np.asarray(a.obsm["X_pca"]), a.obs, ["Dataset"],
                                   random_state=SEED)
        Z = np.asarray(ho.Z_corr)
        Z = Z.T if Z.shape[0] != N else Z
        assert Z.shape[0] == N, f"harmony output {Z.shape} does not have {N} rows"
        return Z[:, :npcs], "euclidean"
    return np.asarray(a.obsm["X_pca"][:, :npcs]), "euclidean"


def score(ind, k=KMIX):
    """Both metrics from one neighbour-index array."""
    same = np.array([(ds[ind[i]] == ds[i]).mean() for i in range(N)])
    nd = pd.Series(ds).value_counts().to_dict()
    fl_g = np.array([(nd[ds[i]] - 1) / (N - 1) for i in range(N)])
    ct = pd.crosstab(pd.Series(ds), pd.Series(tp))
    nt = pd.Series(tp).value_counts().to_dict()
    fl_c = np.array([(ct.loc[ds[i], tp[i]] - 1) / max(nt[tp[i]] - 1, 1) for i in range(N)])
    ce_g = np.array([min(k, nd[ds[i]] - 1) / k for i in range(N)])
    ce_c = np.array([min(k, ct.loc[ds[i], tp[i]] - 1) / k for i in range(N)])
    rows = []
    for d in sorted(set(ds)):
        m = ds == d
        rows.append(dict(dataset=d, n_cells=int(m.sum()), same_frac=float(same[m].mean()),
                         segregation_global=float(((same[m] - fl_g[m]) /
                                                   np.maximum(ce_g[m] - fl_g[m], 1e-9)).mean()),
                         segregation_conditioned=float(((same[m] - fl_c[m]) /
                                                        np.maximum(ce_c[m] - fl_c[m], 1e-9)).mean())))
    rows.append(dict(dataset="__ALL__", n_cells=N, same_frac=float(same.mean()),
                     segregation_global=float(((same - fl_g) / np.maximum(ce_g - fl_g, 1e-9)).mean()),
                     segregation_conditioned=float(((same - fl_c) / np.maximum(ce_c - fl_c, 1e-9)).mean())))
    return pd.DataFrame(rows)


UM, NB, MIX, META = {}, {}, [], []
for tag, gkey, style, npcs, nnb in CONDITIONS:
    genes = GS[gkey].astype(str)
    print(f"\n[{tag}] {len(genes)} genes, {style}, n_pcs={npcs}", flush=True)
    X, metric = latent(genes, style, npcs)
    print(f"    latent {X.shape} metric={metric}", flush=True)
    nn = NearestNeighbors(n_neighbors=KMIX + 1, metric=metric).fit(X)
    ind = nn.kneighbors(X, return_distance=False)[:, 1:]
    NB[tag] = ind.astype(np.int32)
    au = ad.AnnData(X); au.obs_names = cells
    sc.pp.neighbors(au, n_neighbors=nnb, n_pcs=0, metric=metric, random_state=SEED)
    sc.tl.umap(au, min_dist=0.1, random_state=SEED)
    UM[tag] = np.asarray(au.obsm["X_umap"])
    m = score(ind); m.insert(0, "condition", tag); MIX.append(m)
    r = m[m.dataset == "__ALL__"].iloc[0]
    META.append(dict(condition=tag, gene_set=gkey, n_genes=len(genes), style=style,
                     n_pcs=npcs or 0, metric=metric, n_neighbors=nnb,
                     segregation_global=r.segregation_global,
                     segregation_conditioned=r.segregation_conditioned))
    print(f"    global {r.segregation_global:.4f}   timepoint-conditioned "
          f"{r.segregation_conditioned:.4f}", flush=True)

np.savez_compressed(out("UMAPs.npz"), cells=cells, dataset=ds, timepoint=tp, **UM)
np.savez_compressed(out("KNN_Indices.npz"), cells=cells, dataset=ds, timepoint=tp, **NB)
pd.concat(MIX, ignore_index=True).to_csv(out("Mixing_Scores.csv"), index=False)
pd.DataFrame(META).to_csv(out("Conditions.csv"), index=False)
print("\n" + pd.DataFrame(META)[["condition", "n_genes", "style",
                                 "segregation_global", "segregation_conditioned"]]
      .round(4).to_string(index=False))

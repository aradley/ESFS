"""Add condition 10 (Seurat with IntegrateData, computed by 04_Seurat_IntegrateData.R) to UMAPs.npz and KNN_Indices.npz.

Reads   UMAPs.npz, KNN_Indices.npz, Cond10_Seurat_Integrated_PCA.csv
Writes  UMAPs.npz, KNN_Indices.npz (with the tenth condition added)
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from workflow_paths import data, result, out
import os, warnings
import numpy as np, pandas as pd, scanpy as sc, anndata as ad
from sklearn.neighbors import NearestNeighbors
warnings.filterwarnings("ignore")

SEED, KMIX = 42, 30
U = dict(np.load(result("UMAPs.npz"), allow_pickle=True))
K = dict(np.load(result("KNN_Indices.npz"), allow_pickle=True))
cells = U["cells"].astype(str); N = len(cells)

d = pd.read_csv(result("Cond10_Seurat_Integrated_PCA.csv"))
# Seurat substitutes '-' for '_' in some name slots and 5931 of 7732 cell names contain an
# underscore, so match exactly first, then the dashed form, rather than silently reordering.
order = {c: i for i, c in enumerate(cells)}
dashed = {c.replace("_", "-"): i for i, c in enumerate(cells)}
idx, bad = [], []
for c in d["cell"].astype(str):
    if c in order: idx.append(order[c])
    elif c in dashed: idx.append(dashed[c])
    else: bad.append(c)
if bad: raise SystemExit(f"{len(bad)} unmatched cell names, e.g. {bad[:3]}")
idx = np.array(idx)
assert len(set(idx.tolist())) == N, "cell names did not map 1:1"
X = np.zeros((N, 30)); X[idx] = d[[f"PC_{i}" for i in range(1, 31)]].values
print(f"condition 10 latent {X.shape}, matched {len(idx)}/{N} cells")

nn = NearestNeighbors(n_neighbors=KMIX + 1, metric="euclidean").fit(X)
K["10_seurat3000_integrated"] = nn.kneighbors(X, return_distance=False)[:, 1:].astype(np.int32)
au = ad.AnnData(X); au.obs_names = cells
sc.pp.neighbors(au, n_neighbors=30, n_pcs=0, metric="euclidean", random_state=SEED)
sc.tl.umap(au, min_dist=0.1, random_state=SEED)
U["10_seurat3000_integrated"] = np.asarray(au.obsm["X_umap"])
np.savez_compressed(out("UMAPs.npz"), **U)
np.savez_compressed(out("KNN_Indices.npz"), **K)
print("added condition 10 to UMAPs.npz and KNN_Indices.npz")

"""Tumour-centred Moran's I of the five Ravi programs at every threshold, built exactly as
Program_Autocorrelation.py builds it. One job, after 01_Prepare_Sweep.py.

Why this exists next to 02_Score_Threshold.py: the k = 50 fuzzy graph, and with it I_tc, moves by
up to 0.004 with the numerical construction (log2 taken in float32 or float64, kNN queried to 50
or to 200, the BLAS library), while the construction Program_Autocorrelation.py uses, run on the
machine that wrote program_autocorrelation.csv, reproduces that file to the last digit. So the
program-structure series is computed here, with that construction verbatim, and the values of
02_Score_Threshold.py are kept only as a record of the numerical difference (04_Merge_Sweep.py
reports the largest).

  space   np.log2(M + 1) in float32, M = adata.X over the gene set (Prep_Inputs.py)
  kNN     each spot centred and scaled to unit norm in float32, exact brute kNN to K_MAX + 1 =
          201, distance d^2 / 2 = correlation distance (Program_Autocorrelation.knn)
  graph   Program_Autocorrelation.fuzzy_graph on the first 50 columns (k = 50, the spot itself
          counted, UMAP's convention)
  I_tc    Program_Autocorrelation.moran on scores centred within each tumour, count-weighted,
          plus 20 permutations of each score (seed 0) for the null

Scored for the ES-GSS space and the all-6000-gene space of every threshold on the spots common
to the whole sweep, and at t = 0.01 also on the workflow's own spots, for the check in 04.

Reads:  ESS_Threshold_Sweep/Sweep_Gene_Sets.npz and Sweep_Spots.npz, ES_adata.h5ad, Program_Scores.csv
Writes: Outputs/ESS_Threshold_Sweep/Program_Structure_Local.csv (one row per threshold, space, spot
        set and program)

    python Comparisons/ESS_Threshold_Sweep/02b_Program_Structure_Local.py
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from workflow_paths import data, result, out
import time
import numpy as np, pandas as pd, scipy.sparse as sp, h5py
from sklearn.neighbors import NearestNeighbors
try:
    from anndata.io import read_elem
except ImportError:
    from anndata.experimental import read_elem
SW = "ESS_Threshold_Sweep"          # sub-folder that holds the sweep's files
from Program_Autocorrelation import fuzzy_graph, moran      # noqa: E402  (unchanged definitions)
from Prep_Inputs import PROGRAMS                            # noqa: E402
K, K_MAX, NPERM, WORKFLOW_T = 50, 200, 20, 0.01

GS = np.load(result(SW, "Sweep_Gene_Sets.npz"), allow_pickle=True)
SP = np.load(result(SW, "Sweep_Spots.npz"), allow_pickle=True)
T = [float(v) for v in GS["thresholds"]]
union = sorted({g for t in T for g in GS[f"top_{t:g}"].astype(str)})
with h5py.File(result("ES_adata.h5ad"), "r") as h5:
    var = h5["var/_index"][:].astype(str)
    X = read_elem(h5["X"]).tocsc()
    ranking = h5["uns/ESFS_HVG_Ranking"][:].astype(str)
# Column order changes float32 summation order and so can flip near-tied neighbours: the ES-GSS
# space is in var order (ES_GSS_Genes.npy) and the 6000-gene space in ranking order, as
# Prep_Inputs.py writes them
rank_pos = {g: i for i, g in enumerate(ranking)}
pos = {g: i for i, g in enumerate(var)}
XU = X[:, [pos[g] for g in union]].tocsc()
del X
upos = {g: i for i, g in enumerate(union)}
Lab = pd.read_csv(result("Program_Scores.csv"))
assert np.array_equal(Lab["spot"].astype(str).values, SP["spots"].astype(str))
tumour = SP["tumour"].astype(str)
counts = SP["total_counts"].astype(float)


def structure(genes, keep):
    M = XU[:, [upos[g] for g in genes]].toarray()
    Z = np.log2(M + 1).astype(np.float32)[keep]                  # Prep_Inputs.py
    del M
    Z -= Z.mean(1, keepdims=True)                                # Program_Autocorrelation.knn
    norm = np.linalg.norm(Z, axis=1, keepdims=True)
    assert (norm > 1e-6).all()
    Z /= norm
    d, idx = NearestNeighbors(n_neighbors=K_MAX + 1, algorithm="brute").fit(Z).kneighbors(Z)
    d = d ** 2 / 2
    del Z
    assert (idx[:, 0] == np.arange(len(idx))).mean() > 0.99
    G = fuzzy_graph(idx, d, K).tocoo()                           # Program_Autocorrelation.merge
    _, Tc = np.unique(tumour[keep], return_inverse=True)
    a = counts[keep]
    cross = Tc[G.row] != Tc[G.col]
    n = G.shape[0]
    Gc = sp.csr_matrix((G.data * cross, (G.row, G.col)), shape=(n, n))
    Gw = sp.csr_matrix((G.data * ~cross, (G.row, G.col)), shape=(n, n))
    share = np.sum(a * np.asarray(Gc.sum(1)).ravel()) / np.sum(a * np.asarray((Gc + Gw).sum(1)).ravel())
    rng = np.random.default_rng(0)
    PERM = [rng.permutation(n) for _ in range(NPERM)]
    out = []
    for p in PROGRAMS:
        s = Lab[p].values.astype(float)[keep]
        Iw, Ic = moran(Gw, Gc, s, a)
        tm = np.bincount(Tc, weights=a * s) / np.bincount(Tc, weights=a)
        s_tc = s - tm[Tc]
        Iw_tc, Ic_tc = moran(Gw, Gc, s_tc, a)
        null = np.array([moran(Gw, Gc, s_tc[q], a) for q in PERM]).sum(1)
        out.append(dict(program=p, I=Iw + Ic, I_cross=Ic, I_tc=Iw_tc + Ic_tc, cross_share=share,
                        null_tc_mean=null.mean(), null_tc_sd=null.std(), n_spots=int(keep.sum())))
    return out


rows = []
for t in T:
    t0 = time.time()
    sets = [("common", SP["valid_common"])] + ([("workflow", SP["valid_workflow"])] if t == WORKFLOW_T else [])
    for spots, keep in sets:
        for space, key in (("ES_GSS", "gss"), ("Top6000", "top")):
            genes = GS[f"{key}_{t:g}"].astype(str)
            if key == "top":
                genes = np.array(sorted(genes, key=rank_pos.get))
            for r in structure(genes, keep):
                rows.append(dict(threshold=t, space=space, spots=spots, **r))
    m = [r["I_tc"] for r in rows if r["threshold"] == t and r["spots"] == "common" and r["space"] == "ES_GSS"]
    print(f"  t = {t:<7g} mean I_tc (ES-GSS) {np.mean(m):.4f}  [{time.time()-t0:.0f}s]", flush=True)
pd.DataFrame(rows).to_csv(out(SW, "Program_Structure_Local.csv"), index=False)
print("wrote Program_Structure_Local.csv")

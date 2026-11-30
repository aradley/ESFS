"""How strongly is each Ravi et al. 2022 program score shared between neighbours, and how much of
that sharing crosses tumours? Threshold-free and label-free.

THE SCORES are the five continuous program scores of Prep_Inputs.py, on every spot that holds
counts and detects a gene in both ESFS spaces (Program_Coherence.valid_spots).

THE GRAPH is the fuzzy neighbour graph UMAP builds, computed identically for every method in that
method's own space: an exact kNN, then umap's fuzzy_simplicial_set, which gives each spot its own
distance scale and weights its neighbours by a smoothly decaying function of distance. It is the
construction behind every UMAP in these figures. Distances follow each workflow's metric:
correlation over log2(X+1) for the two ESFS spaces, euclidean over PCs 1-10 (Seurat) and 1-50
(Scanpy). A distance-weighted graph still has a scale, so it is swept rather than chosen:
n_neighbors = 15, 30, 50, 100, 200 (UMAP's convention, counting the spot itself). The figures use
n_neighbors = 50.

THE STATISTIC is Moran's I of each program score on that graph,

    I = sum_i a_i z_i sum_j w_ij z_j  /  sum_i a_i sum_j w_ij  /  (sum_i a_i z_i^2 / sum_i a_i)

with w the graph weights, z the score centred on its (weighted) mean, and a_i the spot weight:
the spot's total counts ("count"); its density in that method's OWN UMAP
(Program_Coherence.density_alpha, "density"); or 1 ("none"). The density weights differ by
method, so each method's I is weighted by the picture of that method. I is about 0
when scores are unrelated to the graph and approaches 1 when neighbours share their score.
Splitting the sum over j into edges within a tumour and edges between tumours splits I exactly:

    I = I_within + I_cross

I_cross is positive only when edges that link two tumours preferentially link spots with similar
program levels. A method that never links tumours scores 0, and so does one that links them at
random. cross_share, the fraction of edge weight that links tumours, is reported alongside so the
two ingredients can be told apart.

TUMOUR IDENTITY. With scores centred on the global mean, I rewards a graph that keeps tumours
apart: a spot's tumour-level offset is shared by every edge inside that tumour. Measured with a
control graph of random same-tumour links (no structure inside tumours at all), I equals each
program's between-tumour share of variance, 0.18-0.45 here. So I itself is not reported as the
headline. It is reported alongside I_tc, the same statistic on scores centred within each tumour
(z = score minus its tumour's mean), which removes the tumour-level offset: the same control graph
scores 0. I_tc = I_within_tc + I_cross_tc, split the same way.

    I_tc      program structure on the graph beyond tumour identity
    I_cross   cross-tumour sharing of the program level itself (global centring)

NULL. Each program score is permuted across spots 20 times (seed 0) and I, I_cross and I_tc are
recomputed on the same graph. All must sit at about 0.

    python Comparisons/Program_Autocorrelation.py --knn --space X   one space's kNN to K_MAX
                                                                    (X: a name in Program_Coherence.SPACES)
    python Comparisons/Program_Autocorrelation.py --merge           graphs, Moran decomposition, nulls, CSV

Reads:  Spots.csv, Program_Scores.csv and ESFS_Space_*.npy (Prep_Inputs.py), Seurat_PCA.csv,
        Scanpy_PCA.npy, and for --merge the four UMAPs named in Program_Coherence.UMAPS
Writes: Outputs/knn/<space>.npz, Outputs/program_autocorrelation.csv
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from workflow_paths import data, result, out
import argparse
import numpy as np
import pandas as pd

K_MAX, SCALES, NPERM = 200, [15, 30, 50, 100, 200], 20


def kept_spots():
    from Program_Coherence import valid_spots
    return pd.read_csv(result("Spots.csv")), valid_spots()


def knn(name):
    from sklearn.neighbors import NearestNeighbors
    from Program_Coherence import SPACES
    _, file, dims, metric = next(s for s in SPACES if s[0] == name)
    Spots, keep = kept_spots()
    path = result(file)
    if file.endswith(".csv"):
        df = pd.read_csv(path)
        assert np.array_equal(df["cell"].astype(str).values, Spots["spot"].astype(str).values)
        X = df.drop(columns="cell").values
    else:
        X = np.load(path)
    Z = np.asarray((X if dims is None else X[:, :dims])[keep], np.float32)
    del X
    if metric == "correlation":
        Z -= Z.mean(1, keepdims=True)
        norm = np.linalg.norm(Z, axis=1, keepdims=True)
        assert (norm > 1e-6).all(), f"{int((norm <= 1e-6).sum())} constant rows reached a correlation kNN"
        Z /= norm
    ### K_MAX + 1 so the spot itself is the first neighbour, as UMAP's own kNN returns it
    d, idx = NearestNeighbors(n_neighbors=K_MAX + 1, algorithm="brute").fit(Z).kneighbors(Z)
    if metric == "correlation":
        d = d ** 2 / 2          # unit-norm centred rows: 1 - r = |a - b|^2 / 2
    assert (idx[:, 0] == np.arange(len(idx))).mean() > 0.99, "self is not the first neighbour"
    np.savez_compressed(out("knn", name + ".npz"), idx=idx.astype(np.int32),
                        dist=d.astype(np.float32), keep=keep)
    print(f"{name}: kNN to {K_MAX} over {Z.shape} ({metric})", flush=True)


def fuzzy_graph(idx, dist, k):
    from umap.umap_ import fuzzy_simplicial_set
    G, _, _ = fuzzy_simplicial_set(np.empty((idx.shape[0], 1)), k, None, "euclidean",
                                   knn_indices=idx[:, :k], knn_dists=dist[:, :k])
    return G.tocsr()


def moran(G_within, G_cross, s, a):
    z = s - np.sum(a * s) / np.sum(a)
    m2 = np.sum(a * z * z) / np.sum(a)
    S0 = np.sum(a * (np.asarray(G_within.sum(1)).ravel() + np.asarray(G_cross.sum(1)).ravel()))
    Iw = np.sum(a * z * (G_within @ z)) / S0 / m2
    Ic = np.sum(a * z * (G_cross @ z)) / S0 / m2
    return Iw, Ic


def merge():
    import scipy.sparse as sp
    from Prep_Inputs import PROGRAMS
    from Program_Coherence import SPACES
    Spots, keep = kept_spots()
    Scores = pd.read_csv(result("Program_Scores.csv"))
    assert np.array_equal(Scores["spot"].astype(str).values, Spots["spot"].astype(str).values)
    T = np.asarray(Spots["sample"]).astype(str)[keep]
    _, Tc = np.unique(T, return_inverse=True)
    WEIGHTS = {"count": Spots["total_counts"].values.astype(float)[keep], "none": np.ones(int(keep.sum()))}
    from Program_Coherence import density_alpha, load_umap
    spots_all = Spots["spot"].astype(str).values
    S = {p: Scores[p].values.astype(float)[keep] for p in PROGRAMS}
    rng = np.random.default_rng(0)
    PERM = [rng.permutation(int(keep.sum())) for _ in range(NPERM)]
    rows = []
    for name, *_ in SPACES:
        K = np.load(result("knn", name + ".npz"))
        assert np.array_equal(K["keep"], keep)
        for k in SCALES:
            G = fuzzy_graph(K["idx"], K["dist"], k).tocoo()
            cross = Tc[G.row] != Tc[G.col]
            n = G.shape[0]
            Gc = sp.csr_matrix((G.data * cross, (G.row, G.col)), shape=(n, n))
            Gw = sp.csr_matrix((G.data * ~cross, (G.row, G.col)), shape=(n, n))
            ### the density weights are the method's own UMAP density over ALL spots, as the figure
            ### computes it, then restricted to the scored spots
            W_here = dict(WEIGHTS, density=density_alpha(load_umap(name, spots_all))[keep])
            for wname, a in W_here.items():
                share = np.sum(a * np.asarray(Gc.sum(1)).ravel()) / np.sum(a * np.asarray((Gc + Gw).sum(1)).ravel())
                for p in PROGRAMS:
                    Iw, Ic = moran(Gw, Gc, S[p], a)
                    null = np.array([moran(Gw, Gc, S[p][perm], a) for perm in PERM])
                    ### tumour-centred: each spot's score minus its tumour's (weighted) mean
                    tm = np.bincount(Tc, weights=a * S[p]) / np.bincount(Tc, weights=a)
                    s_tc = S[p] - tm[Tc]
                    Iw_tc, Ic_tc = moran(Gw, Gc, s_tc, a)
                    null_tc = np.array([moran(Gw, Gc, s_tc[perm], a) for perm in PERM]).sum(1)
                    rows.append(dict(space=name, k=k, weighting=wname, program=p,
                                     I=Iw + Ic, I_within=Iw, I_cross=Ic, cross_share=share,
                                     I_tc=Iw_tc + Ic_tc, I_within_tc=Iw_tc, I_cross_tc=Ic_tc,
                                     null_I_mean=null.sum(1).mean(), null_I_sd=null.sum(1).std(),
                                     null_cross_mean=null[:, 1].mean(), null_cross_sd=null[:, 1].std(),
                                     null_tc_mean=null_tc.mean(), null_tc_sd=null_tc.std()))
            print(f"{name} k={k}: cross_share {rows[-1]['cross_share']:.3f}", flush=True)
    R = pd.DataFrame(rows)
    R.to_csv(out("program_autocorrelation.csv"), index=False)
    C = R[R.weighting == "count"]
    print("\nnull check (count-weighted), largest |mean| and sd over all rows: "
          f"I {C.null_I_mean.abs().max():.4f} +/- {C.null_I_sd.max():.4f}, "
          f"I_cross {C.null_cross_mean.abs().max():.4f} +/- {C.null_cross_sd.max():.4f}, "
          f"I_tc {C.null_tc_mean.abs().max():.4f} +/- {C.null_tc_sd.max():.4f}")
    for col in ["I", "I_tc", "I_cross"]:
        print(f"\n{col}, count-weighted, k=50:")
        print(C[C.k == 50].pivot(index="program", columns="space", values=col)
              .loc[list(PROGRAMS)].round(3).to_string())
    print("\ncross_share (count-weighted) by k:")
    print(C.drop_duplicates(["space", "k"]).pivot(index="k", columns="space", values="cross_share")
          .round(3).to_string())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--knn", action="store_true")
    ap.add_argument("--space")
    ap.add_argument("--merge", action="store_true")
    a = ap.parse_args()
    if a.merge:
        merge()
    else:
        knn(a.space)


if __name__ == "__main__":
    main()

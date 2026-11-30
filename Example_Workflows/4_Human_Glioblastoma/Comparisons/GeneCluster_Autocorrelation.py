"""Program sharing between neighbouring spots for each of the four ES-GSS gene clusters taken on its
own, and the per-gene table behind the gene clustering panels.

ES-GSS clusters the 6000 batch-filtered HVGs into four gene clusters and keeps cluster 2 (894
genes). This builds one ESFS space per cluster -- log2(X+1) over that cluster's genes, the columns
of ESFS_Space_Top6000_ESS.npy -- and scores each exactly as Program_Autocorrelation.py scores the
method spaces: exact correlation kNN, umap's fuzzy graph at n_neighbors 15-200, Moran's I of each
program score split into within- and cross-tumour parts, tumour-centred I, 20-permutation nulls.

SPOTS. A spot that detects none of a cluster's genes has no correlation in that space. Cluster 1
is sparse (median 18 of its 1,936 genes detected per spot), so the comparison uses the spots that
are valid in Program_Coherence.valid_spots AND detect at least one gene in every cluster: 46,102 of
47,999. All four clusters are scored on that one set.

    python Comparisons/GeneCluster_Autocorrelation.py --prep               cluster spaces, spot mask, and
                                                                           gene_clusters.csv (per gene: cluster,
                                                                           share of valid spots detecting it,
                                                                           mean log2 expression)
    python Comparisons/GeneCluster_Autocorrelation.py --knn --cluster C    one cluster's kNN to K_MAX (C = 0..3)
    python Comparisons/GeneCluster_Autocorrelation.py --merge              -> program_autocorrelation_geneclusters.csv

Reads:  ESFS_Top_ESS_Genes.npy, ESFS_Gene_Clust_Labels.npy and ES_GSS_Genes.npy (workflow notebook);
        GeneSet_Top6000_ESS.txt, ESFS_Space_Top6000_ESS.npy, Spots.csv and Program_Scores.csv (Prep_Inputs.py)
Writes: Outputs/geneclusters/, Outputs/gene_clusters.csv, Outputs/program_autocorrelation_geneclusters.csv
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from workflow_paths import data, result, out
import argparse
import numpy as np
import pandas as pd

GC = "geneclusters"          # sub-folder that holds the cluster spaces, the spot mask and the kNNs


def clusters():
    Top = np.load(result("ESFS_Top_ESS_Genes.npy"), allow_pickle=True).astype(str)
    Lab = np.asarray(np.load(result("ESFS_Gene_Clust_Labels.npy"), allow_pickle=True)).astype(int)
    return Top, Lab


def prep():
    from Program_Coherence import valid_spots
    Top, Lab = clusters()
    F = np.loadtxt(result("GeneSet_Top6000_ESS.txt"), dtype=str)
    pos = {g: i for i, g in enumerate(F)}
    X = np.load(result("ESFS_Space_Top6000_ESS.npy"), mmap_mode="r")
    mask = valid_spots().copy()
    cols = np.array([pos[g] for g in Top])
    v = valid_spots()
    det = np.zeros(len(Top)); mean = np.zeros(len(Top))
    for a in range(0, len(cols), 500):
        B = np.asarray(X[:, cols[a:a + 500]])[v]
        det[a:a + 500] = (B > 0).mean(0)
        mean[a:a + 500] = B.mean(0)
    pd.DataFrame({"gene": Top, "cluster": Lab, "kept": np.isin(Top, np.load(result(
        "ES_GSS_Genes.npy"), allow_pickle=True).astype(str)), "detection": det,
                  "mean_log2": mean}).to_csv(out("gene_clusters.csv"), index=False)
    for c in sorted(set(Lab.tolist())):
        Xc = np.asarray(X[:, sorted(pos[g] for g in Top[Lab == c])], np.float32)
        mask &= Xc.max(1) > Xc.min(1)
        np.save(out(GC, f"space_{c}.npy"), Xc)
        print(f"cluster {c}: {Xc.shape[1]} genes", flush=True)
    np.save(out(GC, "mask.npy"), mask)
    print(f"spots scored: {int(mask.sum())} of {len(mask)}", flush=True)


def knn(c):
    from sklearn.neighbors import NearestNeighbors
    from Program_Autocorrelation import K_MAX
    mask = np.load(result(GC, "mask.npy"))
    Z = np.load(result(GC, f"space_{c}.npy"))[mask]
    Z -= Z.mean(1, keepdims=True)
    norm = np.linalg.norm(Z, axis=1, keepdims=True)
    assert (norm > 1e-6).all(), "a constant row reached a correlation kNN"
    Z /= norm
    d, idx = NearestNeighbors(n_neighbors=K_MAX + 1, algorithm="brute").fit(Z).kneighbors(Z)
    np.savez_compressed(out(GC, f"knn_{c}.npz"), idx=idx.astype(np.int32),
                        dist=(d ** 2 / 2).astype(np.float32))
    print(f"cluster {c}: kNN to {K_MAX} over {Z.shape}", flush=True)


def merge():
    import scipy.sparse as sp
    from Prep_Inputs import PROGRAMS
    from Program_Autocorrelation import fuzzy_graph, moran, SCALES, NPERM
    _, Lab = clusters()
    mask = np.load(result(GC, "mask.npy"))
    Spots = pd.read_csv(result("Spots.csv"))
    Scores = pd.read_csv(result("Program_Scores.csv"))
    assert np.array_equal(Scores["spot"].astype(str).values, Spots["spot"].astype(str).values)
    _, Tc = np.unique(np.asarray(Spots["sample"]).astype(str)[mask], return_inverse=True)
    W = {"count": Spots["total_counts"].values.astype(float)[mask], "none": np.ones(int(mask.sum()))}
    S = {p: Scores[p].values.astype(float)[mask] for p in PROGRAMS}
    rng = np.random.default_rng(0)
    PERM = [rng.permutation(int(mask.sum())) for _ in range(NPERM)]
    rows = []
    for c in sorted(set(Lab.tolist())):
        K = np.load(result(GC, f"knn_{c}.npz"))
        for k in SCALES:
            G = fuzzy_graph(K["idx"], K["dist"], k).tocoo()
            cross = Tc[G.row] != Tc[G.col]
            n = G.shape[0]
            Gc = sp.csr_matrix((G.data * cross, (G.row, G.col)), shape=(n, n))
            Gw = sp.csr_matrix((G.data * ~cross, (G.row, G.col)), shape=(n, n))
            for wname, a in W.items():
                share = np.sum(a * np.asarray(Gc.sum(1)).ravel()) / np.sum(a * np.asarray((Gc + Gw).sum(1)).ravel())
                for p in PROGRAMS:
                    Iw, Ic = moran(Gw, Gc, S[p], a)
                    null = np.array([moran(Gw, Gc, S[p][perm], a) for perm in PERM])
                    tm = np.bincount(Tc, weights=a * S[p]) / np.bincount(Tc, weights=a)
                    Iw_tc, Ic_tc = moran(Gw, Gc, S[p] - tm[Tc], a)
                    rows.append(dict(space=f"Cluster {c}", n_genes=int((Lab == c).sum()), k=k,
                                     weighting=wname, program=p, I=Iw + Ic, I_cross=Ic,
                                     I_tc=Iw_tc + Ic_tc, cross_share=share,
                                     null_cross_mean=null[:, 1].mean(), null_cross_sd=null[:, 1].std()))
        print(f"cluster {c} done", flush=True)
    R = pd.DataFrame(rows)
    R.to_csv(out("program_autocorrelation_geneclusters.csv"), index=False)
    C = R[R.weighting == "count"]
    print(f"\nnull, largest |mean| / sd: {C.null_cross_mean.abs().max():.4f} / {C.null_cross_sd.max():.4f}")
    for col in ["I_cross", "I_tc"]:
        print(f"\n{col}, count-weighted, k=50:")
        print(C[C.k == 50].pivot(index="program", columns="space", values=col)
              .loc[list(PROGRAMS)].round(3).to_string())
    print("\ncross_share by k:")
    print(C.drop_duplicates(["space", "k"]).pivot(index="k", columns="space", values="cross_share")
          .round(3).to_string())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prep", action="store_true")
    ap.add_argument("--knn", action="store_true")
    ap.add_argument("--cluster", type=int)
    ap.add_argument("--merge", action="store_true")
    a = ap.parse_args()
    if a.prep:
        prep()
    elif a.merge:
        merge()
    else:
        knn(a.cluster)


if __name__ == "__main__":
    main()

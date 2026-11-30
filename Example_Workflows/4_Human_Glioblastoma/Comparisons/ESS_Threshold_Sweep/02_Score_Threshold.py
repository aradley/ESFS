"""Score one threshold of the glioblastoma sweep: tumour mixing and retained program structure.

One run per threshold (15 thresholds, index 0-14), independent of each other, so they can run as a
job array. Reads what 01_Prepare_Sweep.py wrote. Every statistic is one the comparison scripts
already define, applied to the space the threshold produces:

  batch_ASW            Batch_ASW.py, verbatim: mean over spots of 1 - |silhouette(tumour)|, in
                       the ES-GSS space under correlation distance (log2(X+1) over the kept
                       genes, each spot centred and scaled so Euclidean silhouette scores the
                       correlation geometry). 1 = tumours form no separate clusters.
  batch_ASW_within_label
                       the same, computed separately inside each of the five program labels of
                       Prep_Inputs.py (a spot's highest-percentile Ravi program) and averaged
                       over the five. Tumours differ in program composition, which is biology;
                       conditioning on the label removes that part of the separation.
  I_tc                 Program_Autocorrelation.py, verbatim (its fuzzy_graph and moran are
                       imported): Moran's I of each Ravi program score, centred within each
                       tumour, on the k = 50 UMAP fuzzy neighbour graph built in the same ES-GSS
                       space (exact correlation kNN), spots weighted by total counts. Tumour
                       identity alone earns 0. This is the retained-biology series: the program
                       structure the embedding's neighbourhoods still carry beyond tumour.
                       Reported per program and as the mean of the five.
  ..._top6000          batch_ASW and I_tc again in the space of all 6000 genes ES-GSS clustered
                       (Program_Coherence's ESFS_Top6000 space). No cluster is chosen there, so
                       it checks that the trend does not come from the cluster-matching rule of
                       01_Prepare_Sweep.py.

WHICH VALUES THE FIGURE USES. The batch ASW values written here are the ones the figure draws (at
t = 0.01 they reproduce batch_asw.csv to 1e-8). The Moran's I values written here differ from
those of Program_Autocorrelation.py by up to 0.004, because here the graph is built with log2 in
float64 and a kNN to 50, and the result also moves with the BLAS library. The figure's Moran's I
therefore comes from 02b_Program_Structure_Local.py, which builds the graph exactly as
Program_Autocorrelation.py does, and the values written here are kept as a record of that
numerical difference (04_Merge_Sweep.py prints the largest).

All arms are scored on one spot set, the spots that hold counts and detect a gene in every
threshold's two spaces (Program_Coherence.valid_spots, extended to the whole sweep). At the
workflow's t = 0.01 the same numbers are also computed on the workflow's own scored spots, so
04_Merge_Sweep.py can check them against batch_asw.csv and program_autocorrelation.csv.

NULL. Each program score is permuted across spots 20 times (seed 0) and I_tc recomputed on the
same graph, as Program_Autocorrelation.py does.

    python Comparisons/ESS_Threshold_Sweep/02_Score_Threshold.py              threshold picked by SLURM_ARRAY_TASK_ID
    python Comparisons/ESS_Threshold_Sweep/02_Score_Threshold.py --index i

Reads:  ESS_Threshold_Sweep/Sweep_Gene_Sets.npz, Sweep_Spots.npz and X_union.npz
        (01_Prepare_Sweep.py), Program_Scores.csv (Prep_Inputs.py)
Writes: Outputs/ESS_Threshold_Sweep/cluster_scores/score_<t>.json
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from workflow_paths import data, result, out
import json, time, argparse
import numpy as np, pandas as pd, scipy.sparse as sp

SW = "ESS_Threshold_Sweep"          # sub-folder that holds the sweep's files
from Program_Autocorrelation import fuzzy_graph, moran      # noqa: E402  (unchanged definitions)
from Prep_Inputs import PROGRAMS                            # noqa: E402
K, NPERM, WORKFLOW_T = 50, 20, 0.01


def log_space(XU, upos, genes, rows):
    cols = [upos[g] for g in genes]
    return np.log2(XU[:, cols].toarray()[rows].astype(np.float64) + 1)


def asw(X, batch):
    """Batch_ASW.score for a correlation space."""
    from sklearn.metrics import silhouette_samples
    Z = X - X.mean(1, keepdims=True)
    Z = Z / np.maximum(Z.std(1, keepdims=True), 1e-12)
    s = silhouette_samples(Z, batch)
    return Z, float(np.mean(1 - np.abs(s))), float(np.mean(s))


def asw_within(Z, batch, label):
    from sklearn.metrics import silhouette_samples
    out = {}
    for L in sorted(set(label)):
        m = label == L
        out[L] = float(np.mean(1 - np.abs(silhouette_samples(Z[m], batch[m]))))
    return out


def knn(X):
    """Program_Autocorrelation.knn for a correlation space, to K instead of K_MAX."""
    from sklearn.neighbors import NearestNeighbors
    Z = np.asarray(X, np.float32)
    Z -= Z.mean(1, keepdims=True)
    norm = np.linalg.norm(Z, axis=1, keepdims=True)
    assert (norm > 1e-6).all(), f"{int((norm <= 1e-6).sum())} constant rows reached a correlation kNN"
    Z /= norm
    d, idx = NearestNeighbors(n_neighbors=K + 1, algorithm="brute").fit(Z).kneighbors(Z)
    d = d ** 2 / 2
    assert (idx[:, 0] == np.arange(len(idx))).mean() > 0.99, "self is not the first neighbour"
    return idx, d


def program_structure(X, Tc, a, S):
    """Program_Autocorrelation.merge for one space, k = K, one weighting."""
    idx, d = knn(X)
    G = fuzzy_graph(idx, d, K).tocoo()
    cross = Tc[G.row] != Tc[G.col]
    n = G.shape[0]
    Gc = sp.csr_matrix((G.data * cross, (G.row, G.col)), shape=(n, n))
    Gw = sp.csr_matrix((G.data * ~cross, (G.row, G.col)), shape=(n, n))
    share = float(np.sum(a * np.asarray(Gc.sum(1)).ravel()) /
                  np.sum(a * np.asarray((Gc + Gw).sum(1)).ravel()))
    rng = np.random.default_rng(0)
    PERM = [rng.permutation(n) for _ in range(NPERM)]
    res = {}
    for p, s in S.items():
        Iw, Ic = moran(Gw, Gc, s, a)
        tm = np.bincount(Tc, weights=a * s) / np.bincount(Tc, weights=a)
        s_tc = s - tm[Tc]
        Iw_tc, Ic_tc = moran(Gw, Gc, s_tc, a)
        null_tc = np.array([moran(Gw, Gc, s_tc[q], a) for q in PERM]).sum(1)
        res[p] = dict(I=float(Iw + Ic), I_cross=float(Ic), I_tc=float(Iw_tc + Ic_tc),
                      null_tc_mean=float(null_tc.mean()), null_tc_sd=float(null_tc.std()))
    return res, share


def score_spots(XU, upos, genes6000, gss, rows, tumour, label, counts, scores):
    _, Tc = np.unique(tumour[rows], return_inverse=True)
    S = {p: scores[p][rows] for p in PROGRAMS}
    out = {}
    for tag, genes in (("", gss), ("_top6000", genes6000)):
        t1 = time.time()
        X = log_space(XU, upos, genes, rows)
        Z, a1, ms = asw(X, tumour[rows])
        out["batch_ASW" + tag] = a1
        out["mean_silhouette" + tag] = ms
        if tag == "":
            w = asw_within(Z, tumour[rows], label[rows])
            out["batch_ASW_within_label"] = float(np.mean(list(w.values())))
            out["batch_ASW_per_label"] = w
        del Z
        ps, share = program_structure(X, Tc, counts[rows].astype(float), S)
        out["I_tc" + tag] = float(np.mean([ps[p]["I_tc"] for p in PROGRAMS]))
        out["per_program" + tag] = ps
        out["cross_share" + tag] = share
        print(f"    space{tag or '_ES_GSS'} ({len(genes)} genes): batch ASW {a1:.4f}, "
              f"mean I_tc {out['I_tc' + tag]:.4f}, cross-tumour edge share {share:.3f} "
              f"[{time.time()-t1:.0f}s]", flush=True)
        del X
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", type=int)
    a = ap.parse_args()
    i = a.index if a.index is not None else int(os.environ["SLURM_ARRAY_TASK_ID"])
    GS = np.load(result(SW, "Sweep_Gene_Sets.npz"), allow_pickle=True)
    t = float(GS["thresholds"][i])
    gss, top = GS[f"gss_{t:g}"].astype(str), GS[f"top_{t:g}"].astype(str)
    SP = np.load(result(SW, "Sweep_Spots.npz"), allow_pickle=True)
    U = np.load(result(SW, "X_union.npz"), allow_pickle=True)
    XU = sp.csc_matrix((U["data"], U["indices"], U["indptr"]), shape=tuple(U["shape"]))
    upos = {g: j for j, g in enumerate(U["genes"].astype(str))}
    Lab = pd.read_csv(result("Program_Scores.csv"))
    spots = SP["spots"].astype(str)
    assert np.array_equal(Lab["spot"].astype(str).values, spots), "Program_Scores.csv spot order"
    tumour, label = SP["tumour"].astype(str), Lab["label"].astype(str).values
    scores = {p: Lab[p].values.astype(float) for p in PROGRAMS}
    counts = SP["total_counts"].astype(float)
    print(f"t = {t:g}: ES-GSS {len(gss)} genes, top {len(top)}", flush=True)
    res = dict(threshold=t, n_gss=int(len(gss)),
               n_spots=int(SP["valid_common"].sum()),
               **score_spots(XU, upos, top, gss, SP["valid_common"], tumour, label, counts, scores))
    if t == WORKFLOW_T:
        same = np.array_equal(SP["valid_common"], SP["valid_workflow"])
        res["workflow_spots_identical"] = bool(same)
        res["check"] = dict(res) if same else score_spots(
            XU, upos, top, gss, SP["valid_workflow"], tumour, label, counts, scores)
        res["check"] = {k: v for k, v in res["check"].items() if k != "check"}
        res["check"]["n_spots"] = int(SP["valid_workflow"].sum())
    json.dump(res, open(out(SW, "cluster_scores", f"score_{t:g}.json"), "w"), indent=1)
    print(f"wrote score_{t:g}.json", flush=True)


if __name__ == "__main__":
    main()

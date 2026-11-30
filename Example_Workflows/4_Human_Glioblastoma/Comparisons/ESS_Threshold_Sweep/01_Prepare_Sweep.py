"""Rebuild the glioblastoma ESFS gene set at every threshold of ES batch gene filtering. Run first.

Human_Glioblastoma_Workflow.ipynb excludes a gene when its Dataset_Secondary_Features_ESSs exceeds
0.01 against ANY of the 15 tumour one-hots, then takes the first 6000 genes of the remaining
"seurat" dispersion ranking, embeds those 6000 genes by their pairwise Self ESS
(plot_top_ranked_genes_UMAP: UMAP n_neighbors=20, min_dist=0.1, random_state=42) and splits the
embedding with KMeans(4, random_state=42). Gene cluster 2, 894 genes, is the ES-GSS set the cell
embedding is built from. Here every step is repeated exactly at each threshold t, with only the
exclusion threshold changed.

THE ESS AGAINST A BATCH. For gene g and tumour b, Dataset_Secondary_Features_ESSs[g, b] is the
Entropy Sort Score that esfs.parallel_calc_es_matrices computes between the gene's scaled
expression (Scaled_Counts, from esfs.create_scaled_matrix) and the tumour's one-hot column
(obsm["Dataset_Secondary_Features"]). A gene is excluded at t when max_b ESS[g, b] > t.

ES-GSS IS RE-RUN, NOT PROXIED. The pairwise Self ESS matrix is stored over every gene in
ES_adata.h5ad, so the gene UMAP and its clustering cost about 20 s per threshold. What cannot be
re-run is the manual step: the workflow keeps cluster 2 after inspecting the four clusters' cell
embeddings, and KMeans labels are arbitrary between runs. The rule used here in its place: at
each t, keep the KMeans cluster that holds the most of the workflow's 894 ES-GSS genes, the
cluster that inherits the workflow's choice. At t = 0.01 this is cluster 2 by construction
(checked). anchor_share, the fraction of the surviving published genes that land in the kept
cluster, is recorded so the rule can be read: it is 444/505 = 0.88 at t = 0.005 and >= 0.98 at
every other threshold, so the surviving published genes never split between clusters.

DOMAIN. t >= 0.003. Below it fewer than 6000 genes survive the filter (5087 at t = 0.002), so
the 6000-gene cut stops being a free choice and the comparison stops being like-for-like. The
top of the sweep (t = 0.6 > max ESS 0.594) excludes nothing.

Outputs (Outputs/ESS_Threshold_Sweep/)
  Sweep_Gene_Sets.npz   per threshold: the kept ES-GSS genes, the 6000 genes it was cut from, and
                        the KMeans bookkeeping
  Sweep_Gene_Sets.csv   one row per threshold
  Sweep_Spots.npz       spot order, tumour, total counts, the workflow's scored spots and the spot
                        set common to every threshold
  X_union.npz           adata.X (normalize_total + scale) over the union of every threshold's 6000
                        genes, for 02_Score_Threshold.py. Large.

Self-checks (all must pass):
  - at t = 0.01 the exclusion set is the workflow's 4,778 genes, the 6000 genes equal
    ESFS_Top_ESS_Genes.npy in order, the KMeans labels equal ESFS_Gene_Clust_Labels.npy, and the
    kept cluster is label 2 and equals ES_GSS_Genes.npy in order
  - at t = 0.6 nothing is excluded

Reads:  ES_adata.h5ad, ES_GSS_Genes.npy, ESFS_Top_ESS_Genes.npy, ESFS_Gene_Clust_Labels.npy
        (workflow notebook), Spots.csv (Prep_Inputs.py)

    python Comparisons/ESS_Threshold_Sweep/01_Prepare_Sweep.py
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from workflow_paths import data, result, out
import json, time, warnings
import numpy as np, pandas as pd, h5py
warnings.filterwarnings("ignore")
import umap
from sklearn.cluster import KMeans
try:
    from anndata.io import read_elem
except ImportError:
    from anndata.experimental import read_elem

SW = "ESS_Threshold_Sweep"          # sub-folder that holds the sweep's files
N_TOP, K_CLUST, WORKFLOW_T, WORKFLOW_LABEL = 6000, 4, 0.01, 2
THRESHOLDS = [0.003, 0.004, 0.005, 0.0075, 0.01, 0.015, 0.02, 0.03, 0.05, 0.075, 0.1,
              0.15, 0.2, 0.3, 0.6]

t0 = time.time()
with h5py.File(result("ES_adata.h5ad"), "r") as h5:
    var = h5["var/_index"][:].astype(str)
    obs = h5["obs/_index"][:].astype(str)
    cats = h5["obs/sample/categories"][:].astype(str)
    tumour = cats[h5["obs/sample/codes"][:]]
    M = h5["varm/Dataset_Secondary_Features_ESSs"][:]
    ranking = h5["uns/ESFS_HVG_Ranking"][:].astype(str)
    es_rank = h5["var/ES_Rank"][:]
    SELF = h5["varm/Self_ESSs"][:]
print(f"read ES_adata pieces in {time.time()-t0:.0f}s: {len(obs)} spots x {len(var)} genes, "
      f"tumour ESS {M.shape}", flush=True)
assert M.shape == (len(var), 15) and not np.isnan(M).any()
ess_max = M.max(1)                                    # the quantity "> t" is applied to
POOL = len(var)
pos = {g: i for i, g in enumerate(var)}
present = set(var)
ranked_pool = [g for g in ranking if g in present]
ranked_ess = np.array([ess_max[pos[g]] for g in ranked_pool])
GSS = np.load(result("ES_GSS_Genes.npy"), allow_pickle=True).astype(str)
GSS_SET = set(GSS)
TOP0 = np.load(result("ESFS_Top_ESS_Genes.npy"), allow_pickle=True).astype(str)
LAB0 = np.load(result("ESFS_Gene_Clust_Labels.npy"))


def gene_sets(t):
    """The workflow's batch gene exclusion, top-ranked gene cut and gene clustering at threshold t."""
    excluded = set(var[np.where(M > t)[0]])          # the workflow's exclusion, verbatim apart from t
    kept = [g for g in ranked_pool if g not in excluded]
    assert len(kept) >= N_TOP, f"t={t}: only {len(kept)} genes ranked"
    rank_of = {g: r for r, g in enumerate(kept)}
    es_rank_t = np.array([rank_of.get(g, np.nan) for g in var], float)
    idx = np.where(es_rank_t < N_TOP)[0]              # var order, as plot_top_ranked_genes_UMAP
    top = var[idx]
    emb = umap.UMAP(n_neighbors=20, min_dist=0.1, n_components=2,
                    random_state=42).fit_transform(SELF[np.ix_(idx, idx)])
    lab = KMeans(n_clusters=K_CLUST, random_state=42, n_init="auto").fit(emb).labels_
    over = np.array([len(set(top[lab == c]) & GSS_SET) for c in range(K_CLUST)])
    keep_lab = int(np.argmax(over))
    return dict(excluded=excluded, kept=kept, es_rank=es_rank_t, top=top, emb=emb, lab=lab,
                over=over, keep_lab=keep_lab, gss=top[lab == keep_lab])


rows, store = [], {}
for t in THRESHOLDS:
    t1 = time.time()
    r = gene_sets(t)
    n_pub_top = len(set(r["top"]) & GSS_SET)
    if t == WORKFLOW_T:
        assert len(r["excluded"]) == 4778, "t=0.01 must exclude the workflow's 4,778 genes"
        ok = np.isfinite(es_rank)
        assert np.array_equal(np.isfinite(r["es_rank"]), ok) and \
            np.array_equal(r["es_rank"][ok], es_rank[ok]), "ES_Rank differs from the workflow's"
        assert np.array_equal(r["top"], TOP0), "t=0.01 does not rebuild ESFS_Top_ESS_Genes"
        assert np.array_equal(r["lab"], LAB0), "t=0.01 does not rebuild ESFS_Gene_Clust_Labels"
        assert r["keep_lab"] == WORKFLOW_LABEL and np.array_equal(r["gss"], GSS), \
            "t=0.01 does not rebuild ES_GSS_Genes as cluster 2"
    rows.append(dict(threshold=t, n_excluded_pool=len(r["excluded"]),
                     pct_excluded_pool=100 * len(r["excluded"]) / POOL,
                     n_available=len(r["kept"]), n_top=len(r["top"]),
                     n_gss=len(r["gss"]), kept_label=r["keep_lab"],
                     cluster_sizes="|".join(str(int((r["lab"] == c).sum())) for c in range(K_CLUST)),
                     n_published_in_top=n_pub_top, n_published_in_gss=int(r["over"][r["keep_lab"]]),
                     anchor_share=float(r["over"][r["keep_lab"]] / max(n_pub_top, 1)),
                     jaccard_with_published=len(set(r["gss"]) & GSS_SET) / len(set(r["gss"]) | GSS_SET)))
    store[f"gss_{t:g}"] = r["gss"]
    store[f"top_{t:g}"] = r["top"]
    store[f"labels_{t:g}"] = r["lab"]
    store[f"gene_embedding_{t:g}"] = r["emb"].astype(np.float32)
    print(f"  t={t:<7g} excl {len(r['excluded']):5d} ({rows[-1]['pct_excluded_pool']:4.1f}%)  "
          f"ES-GSS {len(r['gss']):4d} genes (KMeans label {r['keep_lab']}, holds "
          f"{r['over'][r['keep_lab']]}/{n_pub_top} of the surviving published genes)  "
          f"[{time.time()-t1:.0f}s]", flush=True)
del SELF
R = pd.DataFrame(rows)
assert int(R.loc[R.threshold == 0.6, "n_excluded_pool"].iloc[0]) == 0, "t=0.6 must exclude nothing"
assert R.anchor_share.min() >= 0.87, "a kept cluster holds under 87% of the surviving published genes"
assert (R.anchor_share >= 0.98).sum() >= len(R) - 1, "more than one threshold splits the published genes"
R.to_csv(out(SW, "Sweep_Gene_Sets.csv"), index=False)
np.savez_compressed(out(SW, "Sweep_Gene_Sets.npz"), thresholds=np.array(THRESHOLDS),
                    var=var, ess_max=ess_max, pool=POOL, **store)
print("wrote Sweep_Gene_Sets.{csv,npz}", flush=True)

# ---------------------------------------------------------------- the expression matrix
t1 = time.time()
with h5py.File(result("ES_adata.h5ad"), "r") as h5:
    X = read_elem(h5["X"]).tocsc()                   # normalize_total + scale, as the workflow
print(f"read X {X.shape}, nnz {X.nnz} in {time.time()-t1:.0f}s", flush=True)
union = sorted({g for t in THRESHOLDS for g in store[f"top_{t:g}"]}, key=pos.get)
XU = X[:, [pos[g] for g in union]].tocsc()
del X
XU.sort_indices()


def nonconstant(genes):
    """A spot whose profile over `genes` is constant has no correlation with anything
    (Program_Coherence.valid_spots). log2(X+1) is monotone, so X decides it."""
    upos = {g: i for i, g in enumerate(union)}
    S = XU[:, [upos[g] for g in genes]].tocsr()
    return np.asarray(S.max(1).todense()).ravel() > np.asarray(S.min(1).todense()).ravel()


Spots = pd.read_csv(result("Spots.csv"))
assert np.array_equal(Spots["spot"].astype(str).values, obs), "Spots.csv is not in ES_adata order"
assert np.array_equal(Spots["sample"].astype(str).values, tumour)
valid_workflow = (Spots["total_counts"].values > 0) & nonconstant(GSS) & nonconstant(TOP0)
valid_common = valid_workflow.copy()
for t in THRESHOLDS:
    valid_common &= nonconstant(store[f"gss_{t:g}"]) & nonconstant(store[f"top_{t:g}"])
print(f"scored spots: workflow set {int(valid_workflow.sum())} (Batch_ASW.py scored 47976), "
      f"common to every threshold {int(valid_common.sum())}", flush=True)
assert int(valid_workflow.sum()) == 47976, "the workflow's scored-spot set is not reproduced"
np.savez_compressed(out(SW, "Sweep_Spots.npz"), spots=obs, tumour=tumour,
                    total_counts=Spots["total_counts"].values,
                    valid_workflow=valid_workflow, valid_common=valid_common)
np.savez(out(SW, "X_union.npz"), data=XU.data.astype(np.float32), indices=XU.indices,
         indptr=XU.indptr, shape=np.array(XU.shape), genes=np.array(union))
print(f"wrote X_union.npz: {XU.shape[1]} genes, nnz {XU.nnz}", flush=True)
print("\nCHECKS PASSED: t=0.01 rebuilds the workflow's exclusion set, Top 6000, KMeans labels "
      "and ES-GSS cluster 2 exactly; t=0.6 excludes nothing")
print(R.drop(columns=["cluster_sizes"]).round(3).to_string(index=False))

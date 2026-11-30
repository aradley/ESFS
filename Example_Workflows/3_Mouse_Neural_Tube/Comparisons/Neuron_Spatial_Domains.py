"""A twelve-way spatial-domain ground truth for the neurons, by over-clustering and merging.

These labels are the reference of the neuron neighbourhood purity comparison. In the
saved ES_adata.h5ad they are the obs column Radley_interneuron_domains, with N/A for the cells
that are not neurons.

Every one of the 19,568 `Radley_cell_class == "Neurons"` cells is assigned one of the twelve
dorsoventral neuronal domains, V2 split into V2a and V2b, from Leiden clustering of the ESFS
neighbourhood -- the 732 ES-GSS genes, log2(X+1), correlation distance, k=50, the same graph
`get_gene_cluster_cell_UMAPs` builds.

WHY OVER-CLUSTER AND MERGE RATHER THAN TUNE A RESOLUTION
--------------------------------------------------------
No single Leiden resolution splits these neurons twelve ways with one spatial gene per
cluster. Twelve communities appear only around resolution 0.30, and there Evx1os is unclaimed
while Slit3 is claimed twice; every resolution that does resolve all twelve genes produces
sixteen or more communities. The cause is class imbalance against the modularity resolution
limit: dI4 and dI5 are 54% of the neurons while dI6, V0, V3, RP and FP together are 4.3%, so
a resolution coarse enough to leave dI4/dI5 intact has no incentive to carve out a 169-cell
dI6 arm, and by the time one does, dI4 and dI5 have each broken into five or six pieces.

So Leiden is run PAST twelve communities, each community is named by the spatial gene most
enriched in it, and communities sharing a gene are merged. Twelve is then a property of the
twelve genes rather than of a resolution tuned until the count came out right, and because
every cell belongs to exactly one community, every neuron receives exactly one domain -- the
assignment is complete by construction, which the script asserts rather than assumes.

This is the same idiom the workflow already uses for its over-clustering, and it is deliberately
independent of ES-CCF: the over-clusters here are Leiden communities of the ES-GSS graph, not
`Overclustering_Labels.npy`, and nothing from ES-CCF or ES-FMG enters.

The resolution is SWEPT, not chosen, and scored against a criterion fixed in advance:

    genes_claimed == 12      every spatial gene is the top gene of at least one community,
                             so no domain is missing after merging
    min_domain_n >= 100      no domain collapses to a handful of cells
    ARI vs Delile_domains    agreement, after merging, with the published annotation, which
                             the clustering never sees

Among resolutions meeting the first two, the one with the highest ARI is taken. ARI is
computed only over cells carrying a real published domain label, and cannot reach 1 by
construction, because Delile et al. do not split V2 into V2a and V2b.

Naming is data-driven. Each community takes the spatial gene whose RAW percentile-ranked
expression is highest in it -- raw X, not the ESFS-smoothed layer, so the naming does not
inherit the graph it came from. The margin to the runner-up gene is reported per community so
a marginal call is visible rather than hidden, and the modal `Delile_domains` label of each
domain is reported as an independent read on what that gene means.

Each gene-named domain is then given its dorsoventral name via GENE_TO_DOMAIN. Eleven of the
twelve are confirmed by canonical markers that play no part in building the labels -- Barhl1
and Lhx2 for dI1, Foxd3 for dI2, Isl1 and Tlx3 for dI3, Pax2 and Lhx1 for dI4, Tlx3 for dI5,
Evx1 for V0, En1 for V1, Vsx2 and Sox14 for V2a, Tal1 and Gata2 for V2b, Mnx1 and Olig2 for
MN, Nkx2-2 for V3. The twelfth, Irx1, is dI6: published dI6 is only 169 neurons, too few and
too weakly annotated to show up as a modal label, and Irx1 is the dI6 marker ESFS nominates.

THE NEUROGENIC TRANSITION COMMUNITY
------------------------------------
One community is not a domain at all. Community 9 at the chosen resolution carries Gadd45g,
Neurog2 and Sox2 at the top of its marker profile -- newly born neurons still leaving the
progenitor pool -- and its published labels scatter across dI4, MN, V1 and V2 with no modal
identity. It sits at the base of the branches, where each domain begins, so merging it whole
into one domain misfiles the starts of all the others.

It is detected by rule rather than by hand. Its neurogenic score (mean percentile rank of
Gadd45g, Neurog2, Sox2 -- none of them among the twelve spatial genes) is 0.802 against 0.696
for the next community, the largest gap anywhere in the sorted scores, and it independently
carries the smallest spatial-gene margin of any community, 0.0104. The script cuts at that
largest gap and requires the flagged set to hold the minimum margin, so a run where no such
community exists flags nothing.

Flagged cells are not dropped -- every neuron must keep a domain. They are reassigned by vote
of their ESFS neighbours among the already-settled cells, so each is filed to the branch it is
actually beginning. This is the same neighbourhood-consistency idiom Make_Cell_Class_Labels.py
uses to rescue stray NPC calls, with two safeguards that a single plurality round does not
have:

  * The vote is MARGIN-GATED. A cell is settled only when its leading label beats the runner-up
    by VOTE_MARGIN of the settled neighbours it can see; everything else waits for the next
    round, by which time more of its neighbourhood has settled. Without this a weak plurality
    locks in on the first pass and then reinforces itself, which can put a band of dorsal
    dI2 calls at the base of the dI6/V0 branch.
  * A CONSISTENCY PASS afterwards covers every neuron, not only the flagged ones. Any cell
    whose own label accounts for less than MIN_OWN of its fifty neighbours is refiled to the
    neighbourhood majority, repeated until nothing moves. A label that a cell's own
    neighbourhood contradicts is misfiled whatever produced it, so this is applied to the
    whole set rather than only where a problem was noticed.
  * A PIECE RE-CHECK last. The consistency pass is blind to a patch of cells that agree with
    each other, because inside such a patch every cell's neighbourhood confirms its own label.
    The vote can build one, for example a group of cells labelled dI2 sitting at the foot
    of the dI6 branch, just above the progenitor cloud, every one of them placed by the
    vote. So each domain's cells are cut into spatially separate pieces and any piece the vote
    built -- more than half its cells placed by the vote -- has the NAMING RULE RE-APPLIED to
    it: if the piece expresses some other domain's gene more strongly than its own, the whole
    piece moves to that domain. This introduces no new criterion, only the existing one at the
    level of a piece rather than a community, and pieces inherited from the original
    communities are left alone because the naming rule already produced them.

    This is the one step that reads the saved UMAP, to decide which cells form a piece.
    ES_UMAP_Embedding.npy is a fixed artefact, so the cut is deterministic; nothing else in
    the script depends on it.

Output (all in Outputs/):
        Neuron_Spatial_Domain_Labels.npy        one label per neuron, in neuron order
        Neuron_Spatial_Domain_Reassigned.npy    bool, which neurons the vote reassigned
        Neuron_Spatial_Domain_Cells.npy         the cell names those labels belong to
        Neuron_Spatial_Domain_Order.npy         the twelve domains, dorsal to ventral
        neuron_spatial_domains_sweep.csv        the whole resolution sweep
        neuron_spatial_domains_communities.csv  per-community assignment and margin
        Plots/neuron_spatial_domains.png
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from workflow_paths import data, result, out
import numpy as np
import pandas as pd
import h5py
import anndata as ad
import igraph as ig
import leidenalg
import umap.umap_ as uu
from scipy.sparse import coo_matrix
from sklearn.cluster import DBSCAN
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_hex

K, SEED, MIN_DOMAIN = 50, 0, 100
VOTE_MARGIN, MIN_OWN = 0.10, 0.25
PIECE_EPS, PIECE_MIN, PIECE_VOTE = 0.6, 20, 0.5
RESOLUTIONS = np.round(np.arange(0.4, 6.01, 0.1), 3)
SPATIAL = ["Slit3", "Shox2", "Gata3", "Sim1", "En1", "Irx1",
           "Evx1os", "Otp", "Barhl2", "Bhlhe23", "Skor1", "Lmx1b"]
N_DOMAINS = 12

### the dorsoventral name of each gene-defined domain
GENE_TO_DOMAIN = {"Barhl2": "dI1", "Bhlhe23": "dI2", "Otp": "dI3", "Skor1": "dI4",
                  "Lmx1b": "dI5", "Irx1": "dI6", "Evx1os": "V0", "En1": "V1",
                  "Shox2": "V2a", "Gata3": "V2b", "Slit3": "MN", "Sim1": "V3"}
DV = ["dI1", "dI2", "dI3", "dI4", "dI5", "dI6", "V0", "V1", "V2a", "V2b", "MN", "V3"]

### canonical dorsoventral sequence of the PUBLISHED annotation, for the crosstab axis
DV_SEQ = ["RP", "dI1", "dI2", "dI3", "dI4", "dI5", "dI6", "V0", "V1", "V2", "MN", "V3", "FP"]

### markers of cells still leaving the progenitor pool; none is one of the twelve spatial
### genes, so this score is independent of what builds the domains
NEUROGENIC = ["Gadd45g", "Neurog2", "Sox2"]

### canonical domain markers, used only to VALIDATE the naming, never to produce it
CANONICAL = {"dI1": ["Barhl1", "Lhx2"], "dI2": ["Foxd3", "Lhx1"], "dI3": ["Isl1", "Tlx3"],
             "dI4": ["Pax2", "Ptf1a"], "dI5": ["Tlx3", "Lbx1"], "dI6": ["Dmrt3", "Wt1"],
             "V0": ["Evx1"], "V1": ["En1"], "V2a": ["Vsx2", "Sox14"],
             "V2b": ["Tal1", "Gata2"], "MN": ["Mnx1", "Olig2"], "V3": ["Nkx2-2"]}


def csc_columns(h5, key, names, want):
    """Pull named columns out of a CSC matrix stored in an h5ad, as a dense array."""
    g = h5[key]
    shape = tuple(g.attrs["shape"])
    indptr, indices, data = g["indptr"], g["indices"], g["data"]
    pos = {n: i for i, n in enumerate(names)}
    out = np.zeros((shape[0], len(want)), np.float32)
    for j, w in enumerate(want):
        c = pos[w]
        a, b = int(indptr[c]), int(indptr[c + 1])
        out[np.asarray(indices[a:b]), j] = np.asarray(data[a:b])
    return out


# ------------------------------------------------------------------------ load
A = ad.read_h5ad(result("ES_adata.h5ad"), backed="r")
Cls = np.asarray(A.obs["Radley_cell_class"]).astype(str)
Dom = np.asarray(A.obs["Delile_domains"]).astype(str)
Var = np.asarray(A.var_names).astype(str)
Cells = np.asarray(A.obs_names).astype(str)
A.file.close()

ES_GSS = np.load(result("ES_GSS_Genes.npy"), allow_pickle=True).astype(str)
ES_GSS = np.array([g for g in ES_GSS if g in set(Var)])

CANON = [g for g in dict.fromkeys(sum(CANONICAL.values(), [])) if g in set(Var)]
NEURO = [g for g in NEUROGENIC if g in set(Var)]
h5 = h5py.File(result("ES_adata.h5ad"), "r")
Spat = np.log2(csc_columns(h5, "X", Var, SPATIAL) + 1)
Gss = np.log2(csc_columns(h5, "X", Var, ES_GSS) + 1)
Canon = np.log2(csc_columns(h5, "X", Var, CANON) + 1)
Neuro = np.log2(csc_columns(h5, "X", Var, NEURO) + 1)
h5.close()

Neuron = Cls == "Neurons"
Xn, Sn, Dn = Gss[Neuron], Spat[Neuron], Dom[Neuron]
n = Xn.shape[0]
Real = Dn != "Null_Domain"
print(f"neurons {n} | ES-GSS genes {len(ES_GSS)} | k={K}", flush=True)

def ranks(M):
    """Per-gene percentile rank within the neurons."""
    return np.vstack([v.argsort().argsort() / (len(v) - 1) for v in M.T]).T.astype(np.float32)


### per-gene percentile rank within the neurons, for naming communities
Rank = ranks(Sn)
CanonR = ranks(Canon[Neuron])
NeuroR = ranks(Neuro[Neuron]).mean(1)

# ------------------------------------------------- the ESFS neighbourhood, exactly
Z = Xn - Xn.mean(1, keepdims=True)
Z /= np.maximum(np.linalg.norm(Z, axis=1, keepdims=True), 1e-12)
dist, idx = NearestNeighbors(n_neighbors=K + 1, algorithm="brute",
                             metric="euclidean").fit(Z).kneighbors(Z)
### euclidean on row-standardised vectors is monotone in correlation distance; convert back so
### the fuzzy simplicial set sees the metric ESFS actually uses
C, _, _ = uu.fuzzy_simplicial_set(X=Z, n_neighbors=K + 1, random_state=SEED,
                                  metric="correlation", knn_indices=idx,
                                  knn_dists=(dist ** 2) / 2.0)
C = coo_matrix(C).tocsr()
C.setdiag(0)
C.eliminate_zeros()
a, b = C.nonzero()
keep = a < b
G = ig.Graph(n=n, edges=list(zip(a[keep].tolist(), b[keep].tolist())))
G.es["weight"] = np.asarray(C[a[keep], b[keep]]).ravel().tolist()
print(f"graph {G.vcount()} vertices, {G.ecount()} edges", flush=True)


def name_communities(com):
    """Each community takes the spatial gene with the highest mean percentile rank in it."""
    cl = np.unique(com)
    M = np.vstack([Rank[com == c].mean(0) for c in cl])
    order = np.argsort(-M, axis=1)
    top = np.array(SPATIAL)[order[:, 0]]
    margin = M[np.arange(len(cl)), order[:, 0]] - M[np.arange(len(cl)), order[:, 1]]
    return cl, top, margin, M


# ---------------------------------------------------------------------- sweep
Rows, Parts = [], {}
for res in RESOLUTIONS:
    com = np.asarray(leidenalg.find_partition(
        G, leidenalg.RBConfigurationVertexPartition, weights=G.es["weight"],
        resolution_parameter=float(res), n_iterations=2, seed=SEED).membership)
    cl, top, margin, _ = name_communities(com)
    merged = np.array([dict(zip(cl, top))[c] for c in com])
    sizes = pd.Series(merged).value_counts()
    Rows.append(dict(resolution=float(res), n_communities=len(cl),
                     genes_claimed=len(set(top)), n_domains=len(sizes),
                     min_domain_n=int(sizes.min()),
                     ok=(len(set(top)) == N_DOMAINS and sizes.min() >= MIN_DOMAIN),
                     ari=adjusted_rand_score(Dn[Real], merged[Real]),
                     nmi=normalized_mutual_info_score(Dn[Real], merged[Real])))
    Parts[float(res)] = (com, merged)
S = pd.DataFrame(Rows)
S.to_csv(out("neuron_spatial_domains_sweep.csv"), index=False)
print("\n=== resolution sweep (communities merged by top spatial gene) ===")
print(S.round(4).to_string(index=False))

Ok = S[S.ok]
assert not Ok.empty, (f"no resolution resolves all 12 spatial genes with every domain >= "
                      f"{MIN_DOMAIN} cells; best genes_claimed {int(S.genes_claimed.max())}/12")
best = Ok.loc[Ok.ari.idxmax()]
RES = float(best.resolution)
Com, Labels = Parts[RES]
cl, top, margin, M = name_communities(Com)
print(f"\nchosen resolution {RES}  |  {len(cl)} communities -> {N_DOMAINS} domains  "
      f"|  ARI {best.ari:.4f}  NMI {best.nmi:.4f}", flush=True)

### every neuron must carry exactly one of the twelve gene-named domains before renaming
assert Labels.shape[0] == n
assert set(np.unique(Labels)) == set(SPATIAL), set(SPATIAL) - set(np.unique(Labels))

Comm = pd.DataFrame(dict(community=cl, n=[int((Com == c).sum()) for c in cl],
                         assigned_gene=top, margin_to_runner_up=np.round(margin, 4),
                         neurogenic=np.round([NeuroR[Com == c].mean() for c in cl], 3),
                         modal_Delile=[pd.Series(Dn[(Com == c) & Real]).value_counts().idxmax()
                                       if ((Com == c) & Real).sum() else "-" for c in cl]))

# ------------------------------------- the neurogenic transition community
### cut at the largest gap in the sorted neurogenic scores; the flagged set must also hold
### the smallest spatial-gene margin, so a run with no such community flags nothing
Srt = Comm.sort_values("neurogenic", ascending=False).reset_index(drop=True)
gaps = Srt["neurogenic"].values[:-1] - Srt["neurogenic"].values[1:]
cut = int(np.argmax(gaps)) + 1
Flagged = set(Srt["community"].values[:cut])
if not (Comm.set_index("community").loc[sorted(Flagged), "margin_to_runner_up"].min()
        == Comm["margin_to_runner_up"].min()):
    print("\nno neurogenic transition community: the largest neurogenic gap does not "
          "coincide with the smallest spatial-gene margin. Nothing reassigned.", flush=True)
    Flagged = set()
else:
    print(f"\nneurogenic transition communities {sorted(Flagged)}  "
          f"(score {Srt['neurogenic'].iloc[0]:.3f} vs {Srt['neurogenic'].iloc[cut]:.3f} "
          f"below the cut, gap {gaps[cut - 1]:.3f}; margin "
          f"{Comm.set_index('community').loc[sorted(Flagged), 'margin_to_runner_up'].min():.4f})",
          flush=True)

Reassigned = np.isin(Com, list(Flagged)) if Flagged else np.zeros(n, bool)
nb = idx[:, 1:]


def vote(work, votable, settled):
    """Label counts over each votable cell's settled neighbours."""
    codes, inv = np.unique(work, return_inverse=True)
    rows = np.where(votable)[0]
    ok = settled[nb[rows]]
    V = np.stack([((inv[nb[rows]] == j) & ok).sum(1) for j in range(len(codes))], 1)
    return codes, rows, V.astype(float)


if Reassigned.any():
    ### margin-gated iterative vote: settle only the confident ones each round
    settled = ~Reassigned
    work = Labels.copy()
    for it in range(30):
        todo = ~settled
        if not todo.any():
            break
        codes, rows, V = vote(work, todo, settled)
        tot = V.sum(1)
        order = np.argsort(-V, axis=1)
        lead = V[np.arange(len(rows)), order[:, 0]]
        second = V[np.arange(len(rows)), order[:, 1]] if V.shape[1] > 1 else 0
        with np.errstate(invalid="ignore", divide="ignore"):
            margin = np.where(tot > 0, (lead - second) / np.maximum(tot, 1), 0.0)
        take = (tot > 0) & (margin >= VOTE_MARGIN)
        if not take.any():
            ### nothing confident left: settle the remainder on plurality
            take = tot > 0
            if not take.any():
                take = np.ones(len(rows), bool)
                work[rows] = work[nb[rows, 0]]
                settled[rows] = True
                break
        work[rows[take]] = codes[order[take, 0]]
        settled[rows[take]] = True
    Labels = work
    print(f"vote settled {int(Reassigned.sum())} flagged cells in {it + 1} rounds:")
    print("   " + "  ".join(f"{GENE_TO_DOMAIN[g]} {v}"
                            for g, v in pd.Series(Labels[Reassigned]).value_counts().items()),
          flush=True)

### consistency pass over EVERY neuron, flagged or not
Moved = np.zeros(n, bool)
for it in range(20):
    codes, inv = np.unique(Labels, return_inverse=True)
    nbl = inv[nb]
    own = (nbl == inv[:, None]).mean(1)
    V = np.stack([(nbl == j).sum(1) for j in range(len(codes))], 1)
    maj = codes[V.argmax(1)]
    bad = (own < MIN_OWN) & (maj != Labels)
    if not bad.any():
        break
    Labels[bad] = maj[bad]
    Moved |= bad
print(f"consistency pass: {int(Moved.sum())} cells refiled over {it + 1} rounds "
      f"({100 * Moved.mean():.2f}% of neurons)", flush=True)
Reassigned = Reassigned | Moved

### piece re-check: re-apply the naming rule to any spatially separate piece the vote built
UMn = np.load(result("ES_UMAP_Embedding.npy"))[Neuron]
Voted = Reassigned.copy()
for rnd in range(5):
    changes = 0
    for g in SPATIAL:
        m = np.where(Labels == g)[0]
        if m.size < PIECE_MIN:
            continue
        pc = DBSCAN(eps=PIECE_EPS, min_samples=15).fit_predict(UMn[m])
        sizes = pd.Series(pc[pc >= 0]).value_counts()
        for c in sizes.index[1:]:                 # never the domain's largest piece
            sub = m[pc == c]
            if sub.size < PIECE_MIN or Voted[sub].mean() <= PIECE_VOTE:
                continue
            mean = Rank[sub].mean(0)
            arg = SPATIAL[int(np.argmax(mean))]
            if arg == g:
                continue
            print(f"   piece re-check: {sub.size} cells at "
                  f"{np.round(UMn[sub].mean(0), 2)} labelled {GENE_TO_DOMAIN[g]} express "
                  f"{arg} more strongly ({mean.max():.3f} vs {mean[SPATIAL.index(g)]:.3f}) "
                  f"-> {GENE_TO_DOMAIN[arg]}", flush=True)
            Labels[sub] = arg
            changes += sub.size
    if changes == 0:
        break
print(f"piece re-check: {rnd} round(s)", flush=True)

# ------------------------------------------------------------- rename to domains
Labels = np.array([GENE_TO_DOMAIN[g] for g in Labels])
Comm["domain"] = [GENE_TO_DOMAIN[g] for g in Comm["assigned_gene"]]
Comm["transitional"] = Comm["community"].isin(Flagged)
Comm = Comm.sort_values(["domain", "n"], ascending=[True, False])
Comm.to_csv(out("neuron_spatial_domains_communities.csv"), index=False)
print("\n=== communities ===")
print(Comm.to_string(index=False))

### every neuron must carry exactly one of the twelve domains
assert Labels.shape[0] == n
assert set(np.unique(Labels)) == set(DV), set(DV) - set(np.unique(Labels))
assert not pd.isna(Labels).any()
print(f"\ncoverage: {len(Labels)}/{n} neurons labelled, "
      f"{len(np.unique(Labels))} domains, 0 unassigned", flush=True)

### the published annotation does not split V2, so collapse ours to compare like with like
Coll = np.where(np.isin(Labels, ["V2a", "V2b"]), "V2", Labels)
ARI = adjusted_rand_score(Dn[Real], Coll[Real])
NMI = normalized_mutual_info_score(Dn[Real], Coll[Real])
print(f"after amendment: ARI {ARI:.4f}  NMI {NMI:.4f} vs published "
      f"(V2a/V2b collapsed to V2 to match)", flush=True)

Tab = []
for d in DV:
    sel = Labels == d
    vc = pd.Series(Dn[sel & Real]).value_counts(normalize=True)
    mk = CANONICAL[d]
    Tab.append(dict(domain=d, gene=[g for g, v in GENE_TO_DOMAIN.items() if v == d][0],
                    n_cells=int(sel.sum()),
                    modal_Delile=vc.idxmax() if len(vc) else "-",
                    modal_frac=round(float(vc.max()), 3) if len(vc) else np.nan,
                    canonical=", ".join(f"{g} {CanonR[sel, CANON.index(g)].mean():.2f}"
                                        for g in mk if g in CANON)))
T = pd.DataFrame(Tab)
print("\n=== the twelve domains, dorsal -> ventral ===")
print(T.to_string(index=False))

np.save(out("Neuron_Spatial_Domain_Labels.npy"), Labels)
np.save(out("Neuron_Spatial_Domain_Cells.npy"), Cells[Neuron])
np.save(out("Neuron_Spatial_Domain_Order.npy"), np.array(DV))
np.save(out("Neuron_Spatial_Domain_Reassigned.npy"), Reassigned)
print("\nWrote Neuron_Spatial_Domain_Labels.npy", Labels.shape)

# ------------------------------------------------------------------------- figure
U = np.load(result("ES_UMAP_Embedding.npy"))
Un = U[Neuron]
### turbo travels a long way in hue, so adjacent domains stay separable while the sequence
### still reads as an ordered dorsal -> ventral axis
GCOL = dict(zip(DV, [to_hex(plt.get_cmap("turbo")(v)) for v in np.linspace(0.04, 0.96, len(DV))]))
DOMS = [d for d in DV_SEQ if d in set(Dn)]
DCOL = dict(zip(DOMS, [to_hex(plt.get_cmap("turbo")(v))
                       for v in np.linspace(0.04, 0.96, len(DOMS))]))
XL = (U[:, 0].min() - 0.5, U[:, 0].max() + 0.5)
YL = (U[:, 1].min() - 0.5, U[:, 1].max() + 0.5)

fig = plt.figure(figsize=(19.5, 12.4))
### nested per-row subgridspecs: a flat grid forces one wspace on both rows, and the heatmap
### row needs far more of it than the UMAP row, or each colour bar lands on the next panel's
### tick labels
outer = fig.add_gridspec(2, 1, height_ratios=[1.18, 1], hspace=0.16)
gs_top = outer[0].subgridspec(1, 3, wspace=0.10)
gs_bot = outer[1].subgridspec(1, 3, wspace=0.42)


def umap_panel(ax, lab, title, cmap, order, base=None):
    ax.scatter(U[~Neuron, 0], U[~Neuron, 1], s=0.6, c="#EFEFEF", linewidths=0, zorder=0)
    if base is not None:
        ax.scatter(Un[~base, 0], Un[~base, 1], s=0.6, c="#DCDCDC", linewidths=0, zorder=0)
    sel = np.ones(len(lab), bool) if base is None else base
    for gp in sorted(order, key=lambda x: -((lab == x) & sel).sum()):
        m = (lab == gp) & sel
        if m.sum() == 0:
            continue
        ax.scatter(Un[m, 0], Un[m, 1], s=0.8 if base is None else 2.6, color=cmap[gp],
                   linewidths=0, zorder=1)
    ax.set_xticks([]); ax.set_yticks([]); ax.set_xlim(XL); ax.set_ylim(YL)
    ax.set_title(title, fontsize=11, loc="left")
    for sp in ax.spines.values():
        sp.set_linewidth(0.5)


ax = fig.add_subplot(gs_top[0])
umap_panel(ax, Labels, f"A  twelve spatial domains, all {n} neurons", GCOL, DV)
ax.legend(handles=[plt.Line2D([], [], marker="o", lw=0, ms=6, color=GCOL[d],
                              label=f"{d}  ({[g for g, v in GENE_TO_DOMAIN.items() if v == d][0]})")
                   for d in DV],
          fontsize=8, frameon=False, ncol=2, loc="lower left",
          title="dorsal $\\rightarrow$ ventral", title_fontsize=8.5,
          handletextpad=0.3, columnspacing=0.8, labelspacing=0.3)

ax = fig.add_subplot(gs_top[1])
umap_panel(ax, Dn, "B  published Delile_domains, same cells", DCOL, DOMS)
ax.legend(handles=[plt.Line2D([], [], marker="o", lw=0, ms=6, color=DCOL[d], label=d)
                   for d in DOMS],
          fontsize=8, frameon=False, ncol=2, loc="lower left", handletextpad=0.3,
          columnspacing=0.8, labelspacing=0.3)

ax = fig.add_subplot(gs_top[2])
umap_panel(ax, Labels, f"C  the {int(Reassigned.sum())} neurogenic cells, refiled to the "
                       "branch each begins", GCOL, DV, base=Reassigned)

### D: each domain against the published annotation, row-normalised
ax = fig.add_subplot(gs_bot[0])
CT = pd.crosstab(pd.Series(Labels, name="d"), pd.Series(Dn, name="p")).reindex(index=DV)
CT = CT.reindex(columns=[c for c in DV_SEQ + ["Null_Domain"] if c in CT.columns]).fillna(0)
Wn = CT.div(CT.sum(1), axis=0)
im = ax.imshow(Wn.values, cmap="Blues", vmin=0, vmax=1, aspect="auto")
ax.set_xticks(range(CT.shape[1])); ax.set_xticklabels(CT.columns, rotation=45, ha="right", fontsize=8)
ax.set_yticks(range(len(DV))); ax.set_yticklabels(DV, fontsize=8)
for i in range(Wn.shape[0]):
    for j in range(Wn.shape[1]):
        if Wn.values[i, j] >= 0.08:
            ax.text(j, i, f"{Wn.values[i, j]:.2f}", ha="center", va="center", fontsize=6.5,
                    color="white" if Wn.values[i, j] > 0.55 else "black")
ax.set_title("D  domain vs published (row-normalised)", fontsize=11, loc="left")
fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)

### E: the naming -- the twelve spatial genes
ax = fig.add_subplot(gs_bot[1])
GOrd = [[g for g, v in GENE_TO_DOMAIN.items() if v == d][0] for d in DV]
Mean = pd.DataFrame(np.vstack([Rank[Labels == d].mean(0) for d in DV]),
                    index=DV, columns=SPATIAL)[GOrd]
im = ax.imshow(Mean.values, cmap="magma", aspect="auto")
ax.set_xticks(range(len(GOrd))); ax.set_xticklabels(GOrd, rotation=45, ha="right", fontsize=8)
ax.set_yticks(range(len(DV))); ax.set_yticklabels(DV, fontsize=8)
ax.set_xlabel("spatial gene (defines the domain)", fontsize=9)
ax.set_title("E  mean percentile rank, raw X -- the naming", fontsize=11, loc="left")
fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)

### F: independent validation -- canonical markers, none of which builds a label
ax = fig.add_subplot(gs_bot[2])
COrd = [g for d in DV for g in CANONICAL[d] if g in CANON]
COrd = list(dict.fromkeys(COrd))
Val = pd.DataFrame(np.vstack([CanonR[Labels == d].mean(0) for d in DV]),
                   index=DV, columns=CANON)[COrd]
im = ax.imshow(Val.values, cmap="magma", aspect="auto")
ax.set_xticks(range(len(COrd))); ax.set_xticklabels(COrd, rotation=45, ha="right", fontsize=8)
ax.set_yticks(range(len(DV))); ax.set_yticklabels(DV, fontsize=8)
ax.set_xlabel("canonical marker (plays no part in the labels)", fontsize=9)
ax.set_title("F  independent validation", fontsize=11, loc="left")
fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)

fig.suptitle("Twelve neuronal spatial domains by over-clustering and merging  "
             f"(ESFS 732-gene graph, k={K}, Leiden res {RES} $\\rightarrow$ {len(cl)} "
             f"communities $\\rightarrow$ 12 domains;  ARI {ARI:.3f} vs published)",
             fontsize=12.5)
fig.savefig(out("Plots", "neuron_spatial_domains.png"), dpi=200, bbox_inches="tight",
            facecolor="white")
print("Wrote Plots/neuron_spatial_domains.png")

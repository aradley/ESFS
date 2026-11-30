"""The broad Leiden cluster panels of the glioblastoma supplement.

  Broad_Leiden_UMAP.png            The broad Leiden clusters: the workflow's neighbour graph recomputed
                                   -- sc.pp.neighbors(n_neighbors=50, n_pcs=0, metric="correlation") on
                                   X over the 894 ES-GSS genes -- then sc.tl.leiden(resolution=BROAD_RES).
                                   The published panels use resolution 1, set with the environment
                                   variable BROAD_RES (the default is 0.6). The same graph at resolution
                                   5 is compared with the saved over-clustering
                                   (Overclustering_Labels.npy), which checks that the graph is the
                                   workflow's. The legend gives each cluster's top-ranked gene.
                                   In broad_clusters.csv each cluster is also named by the Ravi et al.
                                   2022 program with the highest mean score in it (scores standardised
                                   across spots) when that mean is at least NAME_Z; "low transcript" when
                                   its median read depth is under a quarter of the overall median;
                                   otherwise "unassigned".
  Broad_Leiden_Composition.png     Each broad cluster's tumour composition, with its Shannon entropy
                                   (bits)
  Broad_Cluster_Program_Genes.png  (program_gene_sheet) The broad clusters that carry the radial glia or
                                   reactive hypoxia program: each cluster's top-ranked gene (* = one of
                                   the 300 ES-FMG genes) and, where that is not an ES-FMG gene, its
                                   best-ranked ES-FMG gene with its rank. Genes are ranked by ESS against
                                   the cluster's one-hot, from esfs.parallel_calc_es_matrices on
                                   Scaled_Counts.
  Spatial_<gene>.png               VEGFA, PCOLCE2 and PCDHB4 across #UKF269, #UKF243, #UKF334, #UKF313
                                   (log2(X + 1), clipped at the 97.5th percentile, bwr from 0)
  Radial_Glia_Program_UKF275.png   The radial glia program score in #UKF275 with 11 radial glia program
                                   genes

Also written, not in the published figures: Broad_Cluster_Top_Genes.png (each cluster's top-ranked
gene) and Broad_Cluster_ESFMG_Genes.png (each cluster's highest-ranked ES-FMG gene, with its rank).

Tables: broad_leiden_labels.csv, broad_clusters.csv (name, size, entropy, top gene, best ES-FMG gene and
its rank), broad_cluster_rankings.csv (top 100 genes per cluster), program_split_gene_ranks.csv (the
rank of each program split gene in its closest broad cluster), program_gene_sheet.csv and
spatial_genes_morans_I.csv (Moran's I of VEGFA, PCOLCE2 and PCDHB4 in each tumour).

Reads:  ES_adata.h5ad (X, Scaled_Counts, spatial coordinates), ES_GSS_Genes.npy, ES_FMG_Marker_Genes.npy,
        ES_UMAP_Embedding.npy, Overclustering_Labels.npy, Spots.csv, Program_Scores.csv
Writes: Outputs/Figure_Panels/Broad_Leiden_res<BROAD_RES>/ (panels) and
        Outputs/Broad_Leiden_res<BROAD_RES>/ (tables). With BROAD_RES=0.6 the folder is Broad_Leiden/.

    BROAD_RES=1 python Figure_Scripts/Plot_Broad_Leiden_Clusters.py
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from workflow_paths import data, result, out
import numpy as np
import pandas as pd
import h5py
import scipy.sparse as sp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from PIL import Image
import Plot_Ravi_Figure_Panels as F
import Plot_Factor_Oversmoothing as PO
try:
    from anndata.io import read_elem
except ImportError:
    from anndata.experimental import read_elem

BROAD_RES = float(os.environ.get("BROAD_RES", "0.6"))
SUB = "Broad_Leiden" if BROAD_RES == 0.6 else f"Broad_Leiden_res{BROAD_RES:g}"
SPATIAL_TUMOURS = ["#UKF269_T_ST", "#UKF243_T_ST", "#UKF334_T_ST", "#UKF313_T_ST"]
SPATIAL_GENES = ["VEGFA", "PCOLCE2", "PCDHB4"]
PROGRAM_TUMOUR = "#UKF275_T_ST"
PROGRAM_GENES = ["PSPH", "LANCL2", "S100A8", "PTPRZ1", "EGFR", "PTN", "SPP1", "C1QB", "B2M", "HOPX", "TUBB2B"]
SPLIT_GENES = ["PTN", "LINC01445", "GUSB", "VEGFA", "PCOLCE2", "PCDHB4"]


NAME_Z = 0.4


def gene_umap(g, v, E, lims, label, path, panel="split_genes"):
    """One gene on the UMAP (Scaled_Counts, bwr, low first), in the style of
    the main figure's ES-FMG gene panels (Plot_Ravi_Figure_Panels.program_split_genes): spots faded by read
    depth, the marker size and label size used there."""
    fig, ax, _ = F.umap_canvas(lims, band=False)
    o = np.argsort(v)
    ax.scatter(E[o, 0], E[o, 1], c=v[o], s=F.page_matched_s(panel), alpha=F.depth_alpha()[o], linewidths=0,
               cmap="bwr", rasterized=True)
    ax.text(0.03, 0.97, label, transform=ax.transAxes, ha="left", va="top", fontsize=13)
    fig.savefig(path, dpi=600, facecolor="white"); plt.close(fig)
    return Image.open(path).convert("RGB")


def sheet(tiles, path, ncol=5):
    w, h = tiles[0].size
    nrow = int(np.ceil(len(tiles) / ncol))
    out = Image.new("RGB", (ncol * w, nrow * h), "white")
    for k, im in enumerate(tiles):
        out.paste(im, ((k % ncol) * w, (k // ncol) * h))
    out.save(path)


def spatial_row(values, titles, xy_list, path, suptitle, clip_from_min=True, s=15):
    """A black row of spatial panels, one hexagon per spot, bwr."""
    n = len(values)
    fig, axs = plt.subplots(1, n, figsize=(5 * n, 5), squeeze=False)
    fig.patch.set_facecolor("black")
    for ax, v, ttl, xy in zip(axs[0], values, titles, xy_list):
        lo = np.min(v) if clip_from_min else 0
        v = np.clip(v, lo, np.percentile(v, 97.5))
        vmax = v.max() if v.max() > 0 else 1
        x, y = xy[:, 1], xy[:, 0]
        sc_ = ax.scatter(x, y, c=v, cmap="bwr", vmin=0 if clip_from_min else v.min(), vmax=vmax, s=s, marker="h",
                         edgecolor="none")
        ax.set_xlim(x.min(), x.max()); ax.set_ylim(y.min(), y.max()); ax.invert_yaxis()
        ax.set_aspect("equal", adjustable="box"); ax.axis("off"); ax.set_facecolor("black")
        ax.set_title(ttl, color="white", fontsize=16)
        cb = fig.colorbar(sc_, ax=ax, orientation="vertical", fraction=0.046, pad=0.02)
        cb.ax.yaxis.set_tick_params(color="white")
        plt.setp(cb.ax.yaxis.get_ticklabels(), color="white", fontsize=8)
    plt.suptitle(suptitle, fontsize=30, color="white")
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(path, dpi=200, facecolor="black"); plt.close(fig)


def broad_umap(E, lims, broad, K, top, path):
    """The broad clusters on the spot UMAP, faded by read depth like the main figure's UMAPs. Legend: each
    cluster's number and top-ranked gene (the comparison the text makes); numbers on the plot only for
    clusters holding at least 2% of spots (small ones are diffuse and their labels would pile up)."""
    alpha = F.depth_alpha()
    fig, ax, band = F.umap_canvas(lims)
    for i, k in enumerate(K):
        m = broad == k
        ax.scatter(E[m, 0], E[m, 1], s=F.page_matched_s("broad_clusters"), alpha=alpha[m], linewidths=0,
                   color=F.COLOURS[i % len(F.COLOURS)], rasterized=True)
    for k in K:
        m = broad == k
        if m.mean() >= 0.02:
            ax.text(np.median(E[m, 0]), np.median(E[m, 1]), k, fontsize=6, fontweight="bold", ha="center", va="center",
                    bbox=dict(boxstyle="circle,pad=0.15", fc="white", ec="none", alpha=0.85))
    fig.legend(handles=[Line2D([], [], marker="o", lw=0, markersize=3, color=F.COLOURS[i % len(F.COLOURS)],
                               label=f"{k}: {top[k]}") for i, k in enumerate(K)],
               loc="upper center", bbox_to_anchor=(band[0] + band[2] / 2, band[1] + band[3]), ncol=3, fontsize=5.5,
               frameon=False, handletextpad=0.1, columnspacing=0.8, labelspacing=0.3)
    fig.savefig(path, dpi=600, facecolor="white"); plt.close(fig)


PROGRAM_Z = 0.3       # a broad cluster "carries" the program it is most enriched for, if its mean score is >= this
GROUP_PROGRAMS = ["Radial glia", "Reactive hypoxia"]


def program_gene_sheet(sub, E, lims):
    """The broad clusters that carry the radial glia or reactive hypoxia program (each
    cluster's highest mean standardised program score, if >= PROGRAM_Z), grouped by program; for each its
    top-ranked gene (* = ES-FMG gene) and, where that is not an ES-FMG gene, its best-ranked ES-FMG gene
    with its rank. One row, a wider gap between the program groups. -> Broad_Cluster_Program_Genes.png
    and program_gene_sheet.csv"""
    from PIL import Image
    BC = pd.read_csv(result(sub, "broad_clusters.csv")).drop(columns=F.PROGRAMS, errors="ignore")
    fset = set(np.load(result("ES_FMG_Marker_Genes.npy"), allow_pickle=True).astype(str))
    ### each cluster's mean standardised program scores, from the saved labels
    lab = pd.read_csv(result(sub, "broad_leiden_labels.csv")).broad_cluster.values
    Prog = pd.read_csv(result("Program_Scores.csv"))[F.PROGRAMS]
    Zm = ((Prog - Prog.mean()) / Prog.std()).groupby(lab).mean()
    BC = BC.join(Zm, on="cluster")
    Zc = BC[F.PROGRAMS]
    BC["program"] = np.where(Zc.max(1) >= PROGRAM_Z, Zc.idxmax(1), "")
    groups, rows = [], []
    for p in GROUP_PROGRAMS:
        spec = []
        for r in BC[BC.program == p].sort_values(p, ascending=False).itertuples():
            spec.append((f"{r.cluster}: {r.top_gene}{'*' if r.top_gene in fset else ''}", r.top_gene, f"top_{r.cluster}"))
            if r.best_esfmg_gene != r.top_gene:
                spec.append((f"{r.cluster}: {r.best_esfmg_gene}*\nES-FMG, rank {r.best_esfmg_rank}", r.best_esfmg_gene, f"esfmg_{r.cluster}"))
            rows.append(dict(program=p, cluster=r.cluster, mean_z=round(BC.loc[BC.cluster == r.cluster, p].iloc[0], 2),
                             top_gene=r.top_gene, top_is_esfmg=r.top_gene in fset, best_esfmg_gene=r.best_esfmg_gene,
                             best_esfmg_rank=r.best_esfmg_rank))
        groups.append(spec)
    pd.DataFrame(rows).to_csv(out(sub, "program_gene_sheet.csv"), index=False)
    genes = list(dict.fromkeys(g for spec in groups for _, g, _ in spec))
    X = F.h5_columns(F.H5_FULL, genes, layer="Scaled_Counts")
    tiles = [[gene_umap(g, X[g], E, lims, lab, out("Figure_Panels", sub, "genes", f"program_{tag}_{g}.png"), panel="broad_cluster_genes")
              for lab, g, tag in spec]
             for spec in groups]
    w, h = tiles[0][0].size
    gap, ggap = int(0.055 * w), int(0.19 * w)           # ~4 pt between tiles, ~14 pt between groups, at 74 pt tiles
    n = sum(len(t) for t in tiles)
    W = n * w + (n - len(tiles)) * gap + (len(tiles) - 1) * ggap
    sheet_ = Image.new("RGB", (W, h), "white"); x = 0
    for gi, t in enumerate(tiles):
        for k, im in enumerate(t):
            sheet_.paste(im, (x, 0)); x += w + (gap if k < len(t) - 1 else 0)
        x += ggap
    sheet_.save(out("Figure_Panels", sub, "Broad_Cluster_Program_Genes.png"))
    print(f"program sheet: {n} tiles, {W} x {h} px, one tile = {w / W:.4f} of the width", flush=True)
    print(pd.DataFrame(rows).to_string(index=False), flush=True)


def main():
    import anndata as ad
    import scanpy as sc
    import esfs
    S = pd.read_csv(result("Spots.csv"))
    sample = S["sample"].astype(str).values
    E = np.load(result("ES_UMAP_Embedding.npy"))
    lims = F.umap_limits(E)
    fmg = list(np.load(result("ES_FMG_Marker_Genes.npy"), allow_pickle=True).astype(str))
    gss = list(np.load(result("ES_GSS_Genes.npy"), allow_pickle=True).astype(str))

    # ------------------------------------------------------------------ the broad Leiden clustering
    Xg = F.h5_columns(F.H5_X, gss)
    sub = ad.AnnData(X=np.column_stack([Xg[g] for g in gss]).astype(np.float32))
    sc.pp.neighbors(sub, n_neighbors=50, n_pcs=0, metric="correlation")
    sc.tl.leiden(sub, resolution=5, key_added="res5")
    saved = np.load(result("Overclustering_Labels.npy"), allow_pickle=True).astype(str)
    from sklearn.metrics import adjusted_rand_score
    same = np.array_equal(np.asarray(sub.obs["res5"]).astype(str), saved)
    print(f"graph check: resolution 5 reproduces the saved over-clustering exactly: {same} "
          f"(ARI {adjusted_rand_score(saved, sub.obs['res5']):.4f})", flush=True)
    sc.tl.leiden(sub, resolution=BROAD_RES, key_added="broad")
    broad = np.asarray(sub.obs["broad"]).astype(str)
    K = sorted(set(broad), key=int)
    pd.DataFrame({"spot": S.spot, "broad_cluster": broad}).to_csv(out(SUB, "broad_leiden_labels.csv"), index=False)

    ### names: the program highest on average (standardised scores), or low transcript
    Prog = pd.read_csv(result("Program_Scores.csv"))
    Z = (Prog[F.PROGRAMS] - Prog[F.PROGRAMS].mean()) / Prog[F.PROGRAMS].std()
    depth = S.total_counts.values
    raw = {}
    for k in K:
        m = broad == k
        zm = Z[m].mean()
        raw[k] = ("Low transcript" if np.median(depth[m]) < 0.25 * np.median(depth) else
                  zm.idxmax() if zm.max() >= NAME_Z else "Unassigned")   # a suggestion only: see broad_clusters.csv
    count = {}
    for k in K:
        count[raw[k]] = count.get(raw[k], 0) + 1
    seen, names = {}, {}
    for k in K:
        seen[raw[k]] = seen.get(raw[k], 0) + 1
        names[k] = raw[k] + (f" {seen[raw[k]]}" if count[raw[k]] > 1 else "")

    # ------------------------------------------------------------------ tumour composition
    from scipy.stats import entropy
    samples = np.unique(sample)
    comp = pd.crosstab(pd.Series(broad, name="cluster"), pd.Series(sample, name="sample")).reindex(index=K, columns=samples)
    prop = comp.div(comp.sum(1), axis=0)
    ent = prop.apply(lambda r: entropy(r[r > 0], base=2), axis=1)
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    bottom = np.zeros(len(K))
    for i, s_ in enumerate(samples):
        ax.bar(range(len(K)), 100 * prop[s_].values, bottom=bottom, color=F.COLOURS[i % len(F.COLOURS)], width=0.8,
               label=s_.strip("#").replace("_TI_ST", " (TI)").replace("_T_ST", ""))
        bottom += 100 * prop[s_].values
    for x, e in enumerate(ent.values):
        ax.text(x, 50, f"entropy {e:.2f}", ha="center", va="center", rotation=90, fontsize=7.5, color="white",
                fontweight="bold")
    ax.set_xticks(range(len(K))); ax.set_xticklabels(K, fontsize=8)
    ax.set_xlabel("broad Leiden cluster", fontsize=9); ax.set_ylabel("% of the cluster's spots", fontsize=9)
    ax.set_title(f"Tumour composition of each broad cluster (entropy in bits; {len(samples)} equal tumours would "
                 f"give {np.log2(len(samples)):.2f})", fontsize=9, loc="left")
    ax.legend(fontsize=6.5, frameon=False, bbox_to_anchor=(1.01, 1), loc="upper left")
    for s_ in ["top", "right"]:
        ax.spines[s_].set_visible(False)
    fig.tight_layout(); fig.savefig(out("Figure_Panels", SUB, "Broad_Leiden_Composition.png"), dpi=400, facecolor="white"); plt.close(fig)

    # ------------------------------------------------------------------ ESS ranking per broad cluster
    with h5py.File(F.H5_FULL, "r") as f:
        var = np.asarray(f["var"][f["var"].attrs["_index"]]).astype(str)
        SCL = read_elem(f["layers"]["Scaled_Counts"]).tocsc()
    A = ad.AnnData(obs=pd.DataFrame(index=S.spot.astype(str).values), var=pd.DataFrame(index=var))
    A.layers["Scaled_Counts"] = SCL
    A.obsm["Broad"] = sp.csc_matrix(pd.get_dummies(pd.Categorical(broad, categories=K)).values.astype("f"))
    A = esfs.parallel_calc_es_matrices(A, secondary_features_label="Broad", save_matrices=np.array(["ESSs"]), use_cores=6)
    ESS = np.asarray(A.varm["Broad_ESSs"])
    del SCL, A
    order = {k: np.argsort(-ESS[:, j]) for j, k in enumerate(K)}
    rank = {k: pd.Series(np.arange(1, len(var) + 1), index=var[order[k]]) for k in K}
    pd.DataFrame({f"cluster {k}": var[order[k]][:100] for k in K}).to_csv(out(SUB, "broad_cluster_rankings.csv"), index=False)
    fset = set(fmg)
    rows = []
    for j, k in enumerate(K):
        top = var[order[k]][0]
        best = next(g for g in var[order[k]] if g in fset)
        rows.append(dict(cluster=k, name=names[k], n_spots=int((broad == k).sum()), entropy=round(float(ent[k]), 2),
                         top_gene=top, best_esfmg_gene=best, best_esfmg_rank=int(rank[k][best])))
    BC = pd.DataFrame(rows)
    ### each cluster's mean standardised program scores, to annotate the clusters by hand
    BC = BC.join(Z.groupby(broad).mean().reindex(K).round(2).reset_index(drop=True))
    BC.to_csv(out(SUB, "broad_clusters.csv"), index=False)
    broad_umap(E, lims, broad, K, dict(zip(BC.cluster, BC.top_gene)), out("Figure_Panels", SUB, "Broad_Leiden_UMAP.png"))
    pd.set_option("display.width", 200)
    print(BC.to_string(index=False), flush=True)
    r4 = []
    for g in SPLIT_GENES:
        j = int(np.argmax(ESS[list(var).index(g)])); k = K[j]
        r4.append(dict(gene=g, closest_cluster=k, cluster_name=names[k], rank=int(rank[k][g]), ESS=round(float(ESS[list(var).index(g), j]), 3)))
    R4 = pd.DataFrame(r4); R4.to_csv(out(SUB, "program_split_gene_ranks.csv"), index=False)
    print(R4.to_string(index=False), flush=True)

    need = list(dict.fromkeys(list(BC.top_gene) + list(BC.best_esfmg_gene)))
    Xs = F.h5_columns(F.H5_FULL, need, layer="Scaled_Counts")
    sheet([gene_umap(r.top_gene, Xs[r.top_gene], E, lims, f"{r.cluster}: {r.top_gene}",
                     out("Figure_Panels", SUB, "genes", f"top_{r.cluster}_{r.top_gene}.png"))
           for r in BC.itertuples()], out("Figure_Panels", SUB, "Broad_Cluster_Top_Genes.png"))
    sheet([gene_umap(r.best_esfmg_gene, Xs[r.best_esfmg_gene], E, lims,
                     f"{r.cluster}: {r.best_esfmg_gene} (rank {r.best_esfmg_rank})",
                     out("Figure_Panels", SUB, "genes", f"esfmg_{r.cluster}_{r.best_esfmg_gene}.png")) for r in BC.itertuples()],
          out("Figure_Panels", SUB, "Broad_Cluster_ESFMG_Genes.png"))

    # ------------------------------------------------------------------ spatial panels
    with h5py.File(F.H5_X, "r") as f:
        spatial = f["obsm"]["spatial"][:]
    Xx = F.h5_columns(F.H5_X, SPATIAL_GENES + PROGRAM_GENES)
    mI = []
    for g in SPATIAL_GENES:
        vals, xys = [], []
        for t in SPATIAL_TUMOURS:
            m = sample == t
            v = np.log2(Xx[g][m] + 1); vals.append(v); xys.append(spatial[m])
            W, _ = PO.ring(spatial[m][:, ::-1].astype(float))
            mI.append(dict(gene=g, tumour=t, morans_I=round(PO.morans_I(v, W), 3), detected=round(float((v > 0).mean()), 3)))
        spatial_row(vals, SPATIAL_TUMOURS, xys, out("Figure_Panels", SUB, f"Spatial_{g}.png"), f"Spatial Expression of {g}")
    MI = pd.DataFrame(mI); MI.to_csv(out(SUB, "spatial_genes_morans_I.csv"), index=False)
    print(MI.pivot(index="gene", columns="tumour", values="morans_I").to_string(), flush=True)
    m = sample == PROGRAM_TUMOUR
    vals = [Prog.loc[m, "Radial glia"].values] + [np.log2(Xx[g][m] + 1) for g in PROGRAM_GENES]
    spatial_row(vals, ["Radial glia program"] + PROGRAM_GENES, [spatial[m]] * len(vals), out("Figure_Panels", SUB, "Radial_Glia_Program_UKF275.png"),
                f"Spatial Expression in Sample '{PROGRAM_TUMOUR}'", clip_from_min=False, s=10)
    W, _ = PO.ring(spatial[m][:, ::-1].astype(float))
    print("Moran's I in #UKF275:", {n: round(PO.morans_I(v, W), 2) for n, v in zip(["program"] + PROGRAM_GENES, vals)}, flush=True)
    # ------------------------------------------------------------------ program genes of the broad clusters
    program_gene_sheet(SUB, E, lims)
    print("written: Outputs/Figure_Panels/" + SUB + " and Outputs/" + SUB, flush=True)


if __name__ == "__main__":
    main()

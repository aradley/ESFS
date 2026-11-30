"""Panels of the glioblastoma figures drawn from the saved workflow outputs: the program panels, the
program split genes and the tumour-specific marker gene panels. Also holds the helper functions
the other UMAP panel scripts share.

Everything is read from what Human_Glioblastoma_Workflow.ipynb saved (Leiden resolution 5, 300
ES-FMG genes, seed 0), the gene lists and colours in the notebook's last cell, and
Factor_Oversmoothing/oversmoothing_metrics.csv (Plot_Factor_Oversmoothing.py) for the Moran's I
values. Nothing is recomputed that the workflow already saved.

Published panels:
  Programs_UMAP.png,                The five Ravi et al. 2022 program scores and the ES-FMG gene closest
  Programs_Closest_ESFMG_UMAP.png,  to each, one gene per program. Each spot takes the colour of the
  Programs_Closest_ESFMG.csv        feature with the highest percentile rank. Closest = the Pearson r
                                    of the gene's Scaled_Counts with the program score, both centred
                                    within each tumour (a match must follow the program inside tissue,
                                    not just share which tumours are high) and weighted by read depth
                                    (as the Moran's I analyses are), with a gene that is one of the
                                    program's 25 scoring genes first taken out of the score
                                    (leave-one-out, no self-match). Genes are then assigned one to one,
                                    maximising the summed r. The r values quoted in the paper are in the
                                    CSV. Each spot's opacity is its read depth over the median read
                                    depth (clipped to [0.03, 1], so the low-count island fades as the
                                    matching down-weights it), and the drawing order is: dark spots
                                    (below a quarter of their winner's maximum) first, then bright
                                    reactive immune / its gene, then every other bright colour; brighter
                                    over dimmer within each.
  Program_Split_Genes/<gene>.png    The program split genes: PTN, LINC01445, GUSB, VEGFA, PCOLCE2 and
                                    PCDHB4 on the spot UMAP (Scaled_Counts, cmap bwr, low first), on the
                                    same scatter box as every other UMAP panel but with no legend band.
                                    EGFR and AC008267.5, which are not ES-FMG genes, are drawn too: PTN
                                    and GUSB are their closest ES-FMG genes on the embedding (r of the
                                    genes averaged over 30 UMAP neighbours: 0.85 and 0.97). Sheet.png:
                                    PTN, LINC01445, GUSB / VEGFA, PCOLCE2, PCDHB4
  Tumour_Marker_Genes_Own_Tumour.png  Each of the four tumours with its own list of tumour-specific
                                    marker genes (the diagonal of the marker gene grid) in one row the
                                    width of an A4 page (Plot_Factor_Oversmoothing.A4_W), drawn as the
                                    notebook's plot_gene_spatial_embedding draws a panel, on black; it
                                    sits above Oversmoothing_Main_Examples.png, which has the same width
  Tumour_Marker_Genes_UMAP/<tumour>.png  Each tumour's marker gene list on the UMAP, other tumours'
                                    spots set to 0; Tumour_Marker_Genes_UMAP.png holds the four in one row

Other figures written (not in the published figures):
  Data_Overview_HE.png              the 15 analysed tumours' H&E (Visium hires images), four framed.
                                    Drawn only if the Visium folders are in Data/10XVisium/
  Spot_UMAP_Tumours.png             the ESFS spot UMAP coloured by tumour
  Spot_UMAP_Tumour_Highlights.png   one small UMAP per tumour, its spots coloured over all spots in grey
  Spot_UMAP_Total_Counts.png        log2 total raw counts per spot, the sequencing depth (Spots.csv)
  Spot_UMAP_CNV_Scores.png          the CNV score per spot (obs["CNV_Scores"]). Both: cmap seismic,
                                    colours clipped at the 1st and 99th percentiles, high drawn on top
  Spot_UMAP_Overclustering.png      the Leiden resolution 5 over-clustering ES-FMG ran on
  Programs_Closest_ESFMG_Variants.csv  each program's top five under five matching choices: all spots,
                                    tumour-centred, + read-depth weights, + UMAP density weights instead,
                                    + leave-one-out
  Tumour_Marker_Gene_Gallery.png    every tumour-specific marker gene in each of the four tumours, its
                                    own list's tumours framed, Moran's I and detection in each box
  Tumour_Marker_Key_Genes.png       the same for GFAP, NDRG1, HAMP and SNAP25

  EVERY UMAP PANEL (the spot UMAPs, the program pair, the marker gene lists) is one fixed canvas: the
  same square scatter box (UMAP_SIDE inches), the same data limits with equal x and y scale, and
  legends or colour bars in a band of fixed height below the box, saved uncropped. So every UMAP PNG
  has the same pixel size and the scatter the same place in it: placed at one scale, the scatters match.

Reads:  ES_adata.h5ad (columns of X and Scaled_Counts, obs["CNV_Scores"], spatial coordinates),
        ES_UMAP_Embedding.npy, Overclustering_Labels.npy, ES_FMG_Marker_Genes.npy, Spots.csv,
        Program_Scores.csv, Factor_Oversmoothing/oversmoothing_metrics.csv, the workflow notebook
Writes: Outputs/Figure_Panels/, and the two Programs_Closest_ESFMG CSVs into Outputs/

    python Figure_Scripts/Plot_Ravi_Figure_Panels.py
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from workflow_paths import data, result, out
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "Comparisons"))
import ast
import json
import numpy as np
import pandas as pd
import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image
import Plot_Factor_Oversmoothing as PO
FF = PO.FF

H5_FULL = result("ES_adata.h5ad")
H5_X = H5_FULL
HE = data("10XVisium")       # optional: the Visium folders of the Dryad download, one per sample
### the workflow notebook's colours: plotly Dark24 without its near-black
COLOURS = ['#2E91E5', '#E15F99', '#1CA71C', '#FB0D0D', '#DA16FF', '#B68100', '#750D86', '#EB663B', '#511CFB',
           '#00A08B', '#FB00D1', '#FC0080', '#B2828D', '#6C7C32', '#778AAE', '#862A16', '#A777F1', '#620042',
           '#1616A7', '#DA60CA', '#6C4516', '#0D2A63', '#AF0038']
PROGRAMS = ["Radial glia", "Reactive immune", "Regional NPC", "Regional OPC", "Reactive hypoxia"]
OWN = "#E6A100"      # frame of a gene's own-list tumour in the gallery
DARK = 0.25          # program panels: below this brightness a spot counts as dark and is drawn beneath


def nb_cell(key):
    nb = json.load(open(FF.NOTEBOOK))
    src = ["".join(c["source"]) for c in nb["cells"] if key in "".join(c["source"])]
    assert len(src) >= 1, key
    return src[0]


def h5_columns(path, genes, layer=None):
    """Dense columns of X (or a layer) for the genes, from a csc-encoded h5ad, without loading it."""
    with h5py.File(path, "r") as f:
        var = np.asarray(f["var"][f["var"].attrs["_index"]]).astype(str)
        G = f["X"] if layer is None else f["layers"][layer]
        assert G.attrs["encoding-type"] == "csc_matrix"
        ip, n = G["indptr"][:], int(G.attrs["shape"][0])
        pos = {g: i for i, g in enumerate(var)}
        out = {}
        for g in genes:
            a, b = ip[pos[g]], ip[pos[g] + 1]
            v = np.zeros(n); v[G["indices"][a:b]] = G["data"][a:b]
            out[g] = v
    return out


def program_lists():
    """The full Ravi et al. 2022 program gene lists, from the program-scoring cell of the workflow notebook."""
    src = nb_cell("score_name='Radial\\nGlia'")
    lists = {}
    for line in src.splitlines():
        if line.strip().startswith("gene_set = [") and "#" in line:
            genes, name = line.split("=", 1)[1].rsplit("#", 1)
            lists[name.strip().replace("_", " ").capitalize().replace("npc", "NPC").replace("opc", "OPC")] = ast.literal_eval(genes.strip())
    return lists


UMAP_SIDE, UMAP_BAND, UMAP_MARGIN = 2.33, 0.80, 0.12     # inches: scatter box, legend band, margin
### the width (pt) each UMAP canvas is placed at in the assembled figures. The program panels (marker
# size 0.8) are the reference; the others scale their marker size so that spots print at the same
# size on the page: s = 0.8 x (E width / their width)^2
PLACED_PT = {"programs": 122.3, "spot_umaps": 109.0, "split_genes": 75.0,
             ### the broad Leiden cluster panels
             "broad_clusters": 138.4, "broad_cluster_genes": 74.2,
             ### the tumour-specific marker gene lists on the UMAP
             "marker_gene_sets": 117.0}


def page_matched_s(panel):
    return 0.8 * (PLACED_PT["programs"] / PLACED_PT[panel]) ** 2


def depth_alpha():
    """Each spot's opacity in the main figure's UMAP panels: its read depth over the median read depth,
    clipped to [0.03, 1], so the low-count island fades (the program panels' rule, used by every panel)."""
    t = pd.read_csv(result("Spots.csv"))["total_counts"].values.astype(float)
    return np.clip(t / np.median(t), 0.03, 1.0)


def umap_limits(E, pad=0.03):
    """One set of limits for every UMAP panel: square, centred, equal x and y scale."""
    c = (E.min(0) + E.max(0)) / 2
    half = (E.max(0) - E.min(0)).max() / 2 * (1 + pad)
    return (c[0] - half, c[0] + half), (c[1] - half, c[1] + half)


def umap_canvas(lims, band=True):
    """The fixed UMAP canvas: the scatter axes and the legend band (figure coordinates) below it
    (band=False: the same scatter box with only the margin below)."""
    W, H = UMAP_SIDE + 2 * UMAP_MARGIN, UMAP_MARGIN + UMAP_SIDE + (UMAP_BAND if band else UMAP_MARGIN)
    fig = plt.figure(figsize=(W, H), facecolor="white")
    ax = fig.add_axes([UMAP_MARGIN / W, 1 - (UMAP_MARGIN + UMAP_SIDE) / H, UMAP_SIDE / W, UMAP_SIDE / H])
    ax.set_xlim(lims[0]); ax.set_ylim(lims[1]); ax.set_autoscale_on(False)
    ax.set_xticks([]); ax.set_yticks([])
    return fig, ax, (UMAP_MARGIN / W, 0.04 / H, UMAP_SIDE / W, (UMAP_BAND - 0.14) / H)


def colour_bars(fig, band, labels, colours, per_row=4, text="black", fs=5.5, label_above=False):
    """Black-to-colour bars, rows of per_row centred in the band, each label under its bar between 0 and
    1, or above the bar (label_above) where the bars are too narrow for the name between the ticks."""
    x0, y0, w, h = band
    gap = 0.07 * w
    bw, rh = (w - (per_row - 1) * gap) / per_row, h / 2
    bh = 0.075 / fig.get_size_inches()[1]
    for i, (l, c) in enumerate(zip(labels, colours)):
        r, k = divmod(i, per_row)
        n = min(per_row, len(labels) - r * per_row)
        lift = 0.09 / fig.get_size_inches()[1] if label_above else 0
        cax = fig.add_axes([x0 + (w - n * bw - (n - 1) * gap) / 2 + k * (bw + gap), y0 + h - r * rh - bh - lift, bw, bh])
        cax.imshow(np.linspace(0, 1, 256)[None, :], aspect="auto", cmap=LinearSegmentedColormap.from_list("c", ["black", c]))
        cax.set_yticks([]); cax.set_xticks([0, 255]); cax.set_xticklabels(["0", "1"], fontsize=fs - 0.5)
        cax.tick_params(length=1.5, pad=1, colors=text)
        for sp_ in cax.spines.values():
            sp_.set_edgecolor(text)
        if label_above:
            cax.set_title(l, fontsize=fs, color=text, pad=1.5)
        else:
            cax.set_xlabel(l, fontsize=fs, labelpad=-5, color=text)


def winner_scatter(ax, E, df, features, colours, alpha=None, under=None, clip=97.5, s=0.5):
    """Each spot takes the feature with the highest
    percentile rank, drawn black to that feature's colour by its value over the feature's max (after
    a 97.5th-percentile clip), brighter over dimmer. Optional per-spot opacity; with `under` set the
    order is layered: dark spots (brightness < DARK), then bright spots won by `under`, then the rest."""
    from matplotlib.colors import to_rgba
    expr = np.vstack([np.clip(np.asarray(df[f], float), 0, np.percentile(np.asarray(df[f], float), clip)) for f in features])
    norm = expr / (expr.max(1, keepdims=True) + 1e-9)
    best = (expr.argsort(1).argsort(1)).argmax(0)
    val = norm[best, np.arange(expr.shape[1])]
    rgb = np.array([to_rgba(c)[:3] for c in colours])[best] * val[:, None]
    rgba = np.column_stack([rgb, np.ones(len(val)) if alpha is None else alpha])
    if under is None:
        order = np.argsort(val)
    else:
        order = np.lexsort((val, np.where(val < DARK, 0, np.where(best == list(features).index(under), 1, 2))))
    ax.scatter(E[order, 0], E[order, 1], s=s, c=rgba[order], linewidths=0, rasterized=True)


def program_split_genes(E, lims, fmg):
    """The program split genes: single genes on the spot UMAP (module docstring). Spots fade with read depth (depth_alpha),
    as in the program panels. The gene name sits inside the box, top left (fontsize 13 on this 2.57 inch
    canvas)."""
    split = ["EGFR", "AC008267.5", "PTN", "LINC01445", "GUSB", "VEGFA", "PCOLCE2", "PCDHB4"]
    xsc = h5_columns(H5_FULL, split, layer="Scaled_Counts")
    alpha = depth_alpha()
    tiles = []
    for g in split:
        fig, ax, _ = umap_canvas(lims, band=False)
        o = np.argsort(xsc[g])
        ax.scatter(E[o, 0], E[o, 1], c=xsc[g][o], s=page_matched_s("split_genes"), alpha=alpha[o], linewidths=0,
                   cmap="bwr", rasterized=True)
        ax.text(0.03, 0.97, g + ("" if g in set(fmg) else " (not ES-FMG)"), transform=ax.transAxes, ha="left",
                va="top", fontsize=13)
        f = out("Figure_Panels", "Program_Split_Genes", f"{g}.png")
        fig.savefig(f, dpi=600, facecolor="white"); plt.close(fig)
        tiles.append(Image.open(f).convert("RGB"))
    tiles = tiles[2:]                       # the sheet: the ES-FMG versions, PTN and GUSB for EGFR and AC008267.5
    w_, h_ = tiles[0].size
    sheet = Image.new("RGB", (3 * w_, 2 * h_), "white")
    for k, im in enumerate(tiles):
        sheet.paste(im, ((k % 3) * w_, (k // 3) * h_))
    sheet.save(out("Figure_Panels", "Program_Split_Genes", "Sheet.png"))


def main():
    cfg = FF.notebook_marker_genes()
    lists, tumours = cfg["Marker_Gene_Lists"], list(cfg["Marker_Gene_Tumours"])
    S = pd.read_csv(result("Spots.csv"))
    sample = S["sample"].astype(str).values
    E = np.load(result("ES_UMAP_Embedding.npy"))
    samples = np.unique(sample)
    print(f"{len(S)} spots, {len(samples)} tumours", flush=True)

    # ------------------------------------------------------------------ H&E overview
    ### not a published panel: drawn only when the Visium folders have been downloaded into Data/10XVisium/
    if os.path.isdir(HE):
        fig, axs = plt.subplots(3, 5, figsize=(9.2, 6.0))
        for ax, s in zip(axs.ravel(), samples):
            im = Image.open(os.path.join(HE, s, "outs", "spatial", "tissue_hires_image.png")).convert("RGB")
            ax.imshow(im); ax.set_xticks([]); ax.set_yticks([])
            frame = s in tumours
            for sp_ in ax.spines.values():
                sp_.set_visible(frame); sp_.set_linewidth(2.5); sp_.set_color("black")
            ax.set_title(s.strip("#").replace("_T_ST", "").replace("_TI_ST", " (TI)"), fontsize=9,
                         fontweight="bold" if frame else "normal")
        fig.suptitle("The 15 glioblastoma tumours of Ravi et al. 2022 (framed: the four with tumour-specific marker genes)", fontsize=10.5)
        fig.tight_layout(); fig.savefig(out("Figure_Panels", "Data_Overview_HE.png"), dpi=300); plt.close(fig)
    else:
        print("Data/10XVisium/ not found: Data_Overview_HE.png skipped", flush=True)

    # ------------------------------------------------------------------ spot UMAPs
    from matplotlib.lines import Line2D
    lims = umap_limits(E)
    short = lambda s_: s_.strip("#").replace("_TI_ST", " (TI)").replace("_T_ST", "")

    def save(fig, name):
        fig.savefig(out("Figure_Panels", name), dpi=600, facecolor="white"); plt.close(fig)

    fig, ax, band = umap_canvas(lims)
    for i, s_ in enumerate(samples):
        m = sample == s_
        ax.scatter(E[m, 0], E[m, 1], s=0.1, linewidths=0, color=COLOURS[i % len(COLOURS)], rasterized=True)
    fig.legend(handles=[Line2D([], [], marker="o", lw=0, markersize=3, color=COLOURS[i % len(COLOURS)], label=short(s_))
                        for i, s_ in enumerate(samples)], loc="upper center", bbox_to_anchor=(band[0] + band[2] / 2, band[1] + band[3]),
               ncol=4, fontsize=5.5, frameon=False, handletextpad=0.1, columnspacing=0.8, labelspacing=0.3)
    save(fig, "Spot_UMAP_Tumours.png")

    ### continuous values: seismic, 1st-99th percentile, high on top
    with h5py.File(H5_X, "r") as f:
        try:
            from anndata.io import read_elem
        except ImportError:
            from anndata.experimental import read_elem
        cnv = np.asarray(read_elem(f["obs"]["CNV_Scores"]), float)
    for vals, label, name in [(np.log2(S["total_counts"].values + 1), "log2 total counts (sequencing depth)",
                               "Spot_UMAP_Total_Counts.png"),
                              (cnv, "CNV score (infercnvpy)", "Spot_UMAP_CNV_Scores.png")]:
        fig, ax, band = umap_canvas(lims)
        o = np.argsort(vals)
        sc_ = ax.scatter(E[o, 0], E[o, 1], s=0.8, linewidths=0, c=vals[o], cmap="seismic",
                         vmin=np.percentile(vals, 1), vmax=np.percentile(vals, 99), rasterized=True)
        bh = 0.075 / fig.get_size_inches()[1]
        cb = fig.colorbar(sc_, cax=fig.add_axes([band[0] + 0.2 * band[2], band[1] + band[3] - bh, 0.6 * band[2], bh]),
                          orientation="horizontal")
        cb.ax.tick_params(labelsize=5, length=1.5, pad=1); cb.set_label(label, fontsize=5.5, labelpad=1)
        save(fig, name)

    lab = np.load(result("Overclustering_Labels.npy"), allow_pickle=True).astype(str)
    fig, ax, band = umap_canvas(lims)
    for i, c in enumerate(np.unique(lab)):
        m = lab == c
        ax.scatter(E[m, 0], E[m, 1], s=0.5, linewidths=0, color=COLOURS[i % len(COLOURS)], rasterized=True)
    fig.text(band[0] + band[2] / 2, band[1] + band[3], f"Leiden over-clustering, resolution 5: {len(np.unique(lab))} clusters",
             ha="center", va="top", fontsize=5.5)
    save(fig, "Spot_UMAP_Overclustering.png")

    ### one square box per tumour, every box the same size and limits
    side, gap, title = 1.2, 0.08, 0.16
    Wf, Hf = 5 * side + 4 * gap + 0.1, 3 * (side + title + gap) + 0.3
    fig = plt.figure(figsize=(Wf, Hf), facecolor="white")
    for i, s_ in enumerate(samples):
        r, k = divmod(i, 5)
        ax = fig.add_axes([(0.05 + k * (side + gap)) / Wf, 1 - (0.3 + r * (side + title + gap) + title + side) / Hf, side / Wf, side / Hf])
        ax.set_xlim(lims[0]); ax.set_ylim(lims[1]); ax.set_autoscale_on(False); ax.set_xticks([]); ax.set_yticks([])
        m = sample == s_
        ax.scatter(E[~m, 0], E[~m, 1], s=0.05, linewidths=0, color="#d9d9d9", rasterized=True)
        ax.scatter(E[m, 0], E[m, 1], s=0.15, linewidths=0, color=COLOURS[i % len(COLOURS)], rasterized=True)
        ax.set_title(short(s_), fontsize=7, pad=2)
    fig.text(0.5, 1 - 0.05 / Hf, "Each tumour's spots on the ESFS spot UMAP (grey: all other spots)", ha="center", va="top", fontsize=9)
    fig.savefig(out("Figure_Panels", "Spot_UMAP_Tumour_Highlights.png"), dpi=300, facecolor="white"); plt.close(fig)

    # ------------------------------------------------------------------ programs vs closest ES-FMG genes
    fmg = np.load(result("ES_FMG_Marker_Genes.npy"), allow_pickle=True).astype(str)
    Prog = pd.read_csv(result("Program_Scores.csv"))
    assert np.array_equal(Prog.spot.astype(str).values, S.spot.astype(str).values)
    plists = program_lists()
    with h5py.File(H5_FULL, "r") as f:
        var = set(np.asarray(f["var"][f["var"].attrs["_index"]]).astype(str))
    ### score_genes scored each program on the first 25 genes of its list that are in the data
    sets = {p: [g for g in plists[p][:25] if g in var] for p in PROGRAMS}
    Xs = h5_columns(H5_FULL, list(dict.fromkeys(list(fmg) + [g for v in sets.values() for g in v])), layer="Scaled_Counts")
    Tc = pd.factorize(sample)[0]
    from Program_Coherence import density_alpha
    from scipy.optimize import linear_sum_assignment
    WTS = {"none": np.ones(len(S)), "count": S["total_counts"].values.astype(float), "density": density_alpha(E)}

    def centre(v, a, tc):
        if not tc:
            return v - np.sum(a * v) / a.sum()
        return v - (np.bincount(Tc, weights=a * v) / np.bincount(Tc, weights=a))[Tc]

    def match(p, w, tc, loo):
        a = WTS[w]
        Yc = np.vstack([centre(Xs[g], a, tc) for g in fmg])
        corr = lambda x, Y: (Y * a) @ x / np.sqrt((a * x * x).sum() * ((Y * Y) * a).sum(1))
        r = corr(centre(Prog[p].values, a, tc), Yc)
        if loo:
            n = len(sets[p]); set_mean = np.mean([Xs[g] for g in sets[p]], axis=0)
            control = set_mean - Prog[p].values          # score_genes: mean(set genes) - mean(control genes)
            for k, g in enumerate(fmg):
                if g in sets[p]:
                    r[k] = corr(centre((n * set_mean - Xs[g]) / (n - 1) - control, a, tc), Yc[k:k + 1])[0]
        return r

    VARIANTS = [("all spots", "none", False, False), ("tumour-centred", "none", True, False),
                ("tumour-centred, read-depth weighted", "count", True, False),
                ("tumour-centred, UMAP-density weighted", "density", True, False),
                ("tumour-centred, read-depth weighted, leave-one-out", "count", True, True)]
    rows = []
    for name, w, tc, loo in VARIANTS:
        Rv = np.vstack([match(p, w, tc, loo) for p in PROGRAMS])
        for i, p in enumerate(PROGRAMS):
            o = np.argsort(-Rv[i])[:5]
            rows.append(dict(program=p, matching=name, **{f"#{k + 1}": f"{fmg[g]}{'*' if fmg[g] in plists[p] else ''} {Rv[i, g]:.2f}"
                                                         for k, g in enumerate(o)}))
    pd.DataFrame(rows).to_csv(out("Programs_Closest_ESFMG_Variants.csv"), index=False)
    ### the last variant is the one used; one gene per program, maximising the summed r
    pi, gi = linear_sum_assignment(-Rv)
    best = [fmg[g] for g in gi[np.argsort(pi)]]
    PC = pd.DataFrame([dict(program=p, gene=g, r=round(float(Rv[i, list(fmg).index(g)]), 3), in_program_list=g in plists[p],
                            top3=", ".join(f"{fmg[k]} {Rv[i, k]:.2f}" for k in np.argsort(-Rv[i])[:3]))
                       for i, (p, g) in enumerate(zip(PROGRAMS, best))])
    PC.to_csv(out("Programs_Closest_ESFMG.csv"), index=False)
    print(PC.to_string(index=False), flush=True)
    xg = h5_columns(H5_X, best)
    labels = [p.replace(" ", "\n") for p in PROGRAMS]
    ### opacity = read depth over the median read depth, so the low-count island fades as the matching
    # down-weights it (UMAP density instead shows that island at full strength: it is dense)
    alpha = depth_alpha()
    under = PROGRAMS.index("Reactive immune")
    for feats, df, f in [(labels, pd.DataFrame({l: Prog[p].values for l, p in zip(labels, PROGRAMS)}), "Programs_UMAP.png"),
                         (best, pd.DataFrame({g: xg[g] for g in best}), "Programs_Closest_ESFMG_UMAP.png")]:
        fig, ax, band = umap_canvas(lims)
        winner_scatter(ax, E, df, feats, COLOURS[:5], alpha=alpha, under=feats[under], s=0.8)
        colour_bars(fig, band, feats, COLOURS[:5])
        save(fig, f)

    # ------------------------------------------------------------------ the program split genes on the spot UMAP
    program_split_genes(E, lims, fmg)

    # ------------------------------------------------------------------ the tumour-specific marker gene lists on the UMAP
    marker_genes = list(dict.fromkeys(g for l in lists.values() for g in l))
    xs = h5_columns(H5_X, marker_genes)
    tiles = []
    for t in tumours:
        genes = [g for g in cfg["Marker_Gene_Colours"] if g in lists[t]]
        cols_t = [cfg["Marker_Gene_Colours"][g] for g in genes]
        fig, ax, band = umap_canvas(lims)
        winner_scatter(ax, E, pd.DataFrame({g: np.where(sample == t, xs[g], 0.0) for g in genes}), genes, cols_t,
                       alpha=depth_alpha(), s=page_matched_s("marker_gene_sets"))
        ax.text(0.03, 0.97, t, transform=ax.transAxes, ha="left", va="top", fontsize=10)
        colour_bars(fig, band, genes, cols_t, fs=8, label_above=True)
        f = out("Figure_Panels", "Tumour_Marker_Genes_UMAP", f"{t.strip('#')}.png")
        fig.savefig(f, dpi=600, facecolor="white"); plt.close(fig)
        tiles.append(Image.open(f).convert("RGB"))
    row = Image.new("RGB", (sum(im.width for im in tiles), tiles[0].height), "white")
    for k, im in enumerate(tiles):
        row.paste(im, (k * im.width, 0))
    row.save(out("Figure_Panels", "Tumour_Marker_Genes_UMAP.png"))

    # ------------------------------------------------------------------ the gene gallery
    R = pd.read_csv(result(PO.OUT, "oversmoothing_metrics.csv"))
    gI = R.drop_duplicates(["tumour", "gene"]).set_index(["tumour", "gene"])["gene_I"]
    with h5py.File(H5_X, "r") as f:
        sp_xy = f["obsm"]["spatial"][:]
    geo = {t: (sp_xy[sample == t][:, ::-1].astype(float), sample == t) for t in tumours}
    aspect = PO.box_aspect(geo, tumours)
    from scipy.spatial import cKDTree

    def gallery(halves, path, title, bw=0.86):
        """Genes as rows (in one or two side-by-side halves), the four tumours as columns."""
        gap, lab_w, head = 0.035, 0.95, 0.30 if title else 0.0
        bh = bw * aspect
        half_w = lab_w + 4 * bw + 3 * gap
        Wf = len(halves) * half_w + (len(halves) - 1) * 0.35
        Hf = head + 0.30 + max(len(h) for h in halves) * (bh + gap) + 0.05
        fig = plt.figure(figsize=(Wf, Hf), facecolor="white")
        for hi, genes in enumerate(halves):
            x0 = hi * (half_w + 0.35) + lab_w
            for k, t in enumerate(tumours):
                fig.text((x0 + k * (bw + gap) + bw / 2) / Wf, 1 - (0.30 + head - 0.06) / Hf, t[1:7], ha="center",
                         va="bottom", fontsize=8)
            for r, g in enumerate(genes):
                y0 = 0.30 + head + r * (bh + gap)
                own = [t for t in tumours if g in lists[t]]
                fig.text((x0 - 0.08) / Wf, 1 - (y0 + bh / 2) / Hf, g, ha="right", va="center", fontsize=8.5, fontweight="bold")
                fig.text((x0 - 0.08) / Wf, 1 - (y0 + bh / 2 + 0.16) / Hf, "list: " + ", ".join(t[4:7] for t in own),
                         ha="right", va="center", fontsize=6, color="#555555")
                cmap = LinearSegmentedColormap.from_list("c", ["black", cfg["Marker_Gene_Colours"][g]])
                for k, t in enumerate(tumours):
                    xy, mask = geo[t]
                    ax = fig.add_axes([(x0 + k * (bw + gap)) / Wf, 1 - (y0 + bh) / Hf, bw / Wf, bh / Hf])
                    xl, yl = PO.box_limits(xy, aspect)
                    d = np.median(cKDTree(xy).query(xy, 2)[0][:, 1])
                    msize = (PO.HEX * d * bw * 72 / (xl[1] - xl[0])) ** 2
                    v = np.log2(xs[g][mask] + 1); det = 100 * float((v > 0).mean())
                    up = np.percentile(v, PO.CLIP); v = np.minimum(v, up) / up if up > 0 else v
                    o = np.argsort(v)
                    ax.set_facecolor("black")
                    ax.scatter(xy[o, 0], xy[o, 1], c=v[o], cmap=cmap, vmin=0, vmax=1, s=msize, marker="h",
                               linewidths=0, rasterized=True)
                    ax.set_xlim(xl); ax.set_ylim(yl); ax.set_xticks([]); ax.set_yticks([])
                    fr = t in own
                    for sp_ in ax.spines.values():
                        sp_.set_visible(fr); sp_.set_color(OWN); sp_.set_linewidth(2.6)
                    ax.text(0.5, PO.STRIP / 2, f"I {gI[(t, g)]:.2f}, {det:.0f}%" if det >= 1 else f"I {gI[(t, g)]:.2f}, {det:.1f}%",
                            transform=ax.transAxes, ha="center", va="center", color="white", fontsize=5.5,
                            fontweight="bold" if fr else "normal")
        if title:
            fig.text(0.5, 1 - 0.06 / Hf, title, ha="center", va="top", fontsize=9.5)
        fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.05, facecolor="white")
        plt.close(fig)

    order = marker_genes                       # list order: #UKF269's genes first, then each new gene of the next list
    gallery([order[:11], order[11:]], out("Figure_Panels", "Tumour_Marker_Gene_Gallery.png"),
            "Every tumour-specific marker gene in each of the four tumours (framed: the tumours whose list holds the gene; "
            "in each box Moran's I and the share of spots detecting it)")
    ### the genes the text discusses
    gallery([["GFAP", "NDRG1", "HAMP", "SNAP25"]], out("Figure_Panels", "Tumour_Marker_Key_Genes.png"), None, bw=0.95)

    # ------------------------------------------------------------------ each tumour with its own marker gene list, one A4 row
    ### each tumour with its own list, as plot_gene_spatial_embedding draws a panel: log2(X + 1) within the
    # tumour, 97.5% clip, highest percentile wins, black to the winner's colour by value / max, spots that
    # detect no listed gene left out, brighter over dimmer; on black, saved uncropped at the A4 row width
    from matplotlib.colors import to_rgba
    W4, gap, top, title, bars = PO.A4_W, 0.08, 0.05, 0.17, 0.66
    bw = (W4 - 0.1 - 3 * gap) / 4
    asp = PO.box_aspect(geo, tumours, strip=0)
    bh = bw * asp
    Hf = top + title + bh + 0.06 + bars
    fig = plt.figure(figsize=(W4, Hf), facecolor="black")
    for k, t in enumerate(tumours):
        xy, mask = geo[t]
        genes = [g for g in cfg["Marker_Gene_Colours"] if g in lists[t]]
        cols_t = [cfg["Marker_Gene_Colours"][g] for g in genes]
        x0 = 0.05 + k * (bw + gap)
        ax = fig.add_axes([x0 / W4, 1 - (top + title + bh) / Hf, bw / W4, bh / Hf])
        ax.set_facecolor("black"); ax.set_xticks([]); ax.set_yticks([])
        for sp_ in ax.spines.values():
            sp_.set_visible(False)
        ex_ = np.vstack([np.log2(xs[g][mask] + 1) for g in genes])
        ex_ = np.vstack([np.clip(v, 0, np.percentile(v, 97.5)) for v in ex_])
        norm = ex_ / (ex_.max(1, keepdims=True) + 1e-9)
        best = (ex_.argsort(1).argsort(1)).argmax(0)
        val = norm[best, np.arange(ex_.shape[1])]
        valid = ex_.sum(0) > 0
        rgb = (np.array([to_rgba(c)[:3] for c in cols_t])[best] * val[:, None])[valid]
        o = np.argsort(val[valid])
        xl, yl = PO.box_limits(xy, asp, strip=0)
        d = np.median(cKDTree(xy).query(xy, 2)[0][:, 1])
        ax.scatter(xy[valid][o, 0], xy[valid][o, 1], c=rgb[o], s=(d * bw * 72 / (xl[1] - xl[0])) ** 2, marker="h",
                   linewidths=0, rasterized=True)
        ax.set_xlim(xl); ax.set_ylim(yl)
        fig.text((x0 + bw / 2) / W4, 1 - top / Hf, t, ha="center", va="top", color="white", fontsize=6.5)
        colour_bars(fig, (x0 / W4, 0.02 / Hf, bw / W4, (bars - 0.02) / Hf), genes, cols_t, text="white", fs=5,
                    label_above=True)
    fig.savefig(out("Figure_Panels", "Tumour_Marker_Genes_Own_Tumour.png"), dpi=600, facecolor="black"); plt.close(fig)
    print("written: Outputs/Figure_Panels", flush=True)


if __name__ == "__main__":
    main()

"""Temporal patterning and intermediate neurogenesis in the mouse neural tube: literature genes
beside ES-FMG marker genes.

WHAT THE PANELS ARE

LAYOUT puts every image in a group, and panel_manifest.csv lists the groups:

  Progenitor_Temporal        progenitor temporal genes from Zhang et al. 2025 / Sagner et al.
                             2021, laid out Early / Mid / Late, plus an "ES-FMG genes" column
                             holding the ESFS-selected gene whose ES-FMG cluster ranks the
                             literature gene highest.
  Neuron_Temporal            the same for neuron temporal genes.
  Timepoints_And_Composites  the timepoint reference, then two composites: the neuron and the
                             progenitor Early/Mid/Late triples drawn together.
  Neurogenesis_...           three groups of literature and ES-FMG genes for intermediate
                             neurogenesis populations, each named after one of its genes.

The literature genes of the two temporal groups are NOT ESFS output -- that is the point of the
figure. For the progenitor genes the claim is negative: no combination of Zhang's progenitor
genes stratifies early/mid/late NPCs without also labelling interneurons.

THE "RANK N OF X ES-FMG CLUSTER" ANNOTATIONS

The annotations are derived here from the saved ES matrices rather than typed in, so the figure
text cannot drift from the data. ANCHORS maps each literature gene to the ES-FMG gene whose
cluster is queried for it. None means the gene is itself an ES-FMG selection, so no proxy is
needed.

Gsg1l is a LITERATURE gene being compared against ("Atoh1 was identified as a more specific
marker of dI1 differentiation than Gsg1l"), not an ESFS selection, so the panel only needs its
expression. Atoh1, Rassf4, Tfap2b and Tfdp2, which that comparison rests on, are all ES-FMG
selections, and all four are drawn.

HOW IT IS DRAWN

plot_gene_expression_on_umap and expression_vector are copied verbatim out of
Mouse_Neural_Tube_Plotting.ipynb rather than reimplemented, so the composites are drawn the same
way as the notebook's composite panels. The single-gene panels show Smoothed_Expression, clipped
at the 99th percentile, "bwr", points sorted so high values draw last. The timepoint panel
follows Plot_Timepoints.py, including the measured legend placement, so its key cannot
land on cells.

Output: Outputs/Figure_Panels/Temporal_Supplemental/*.png
        Outputs/panel_manifest.csv   (the slot each file fills and the annotation text that
                                      goes with it)
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from workflow_paths import data, result, out
import math
import numpy as np
import pandas as pd
import anndata as ad
import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import plotly.express as px
from matplotlib.colors import to_rgba, LinearSegmentedColormap, Normalize
from matplotlib.cm import ScalarMappable

SUB = "Temporal_Supplemental"          # sub-folder of Outputs/Figure_Panels/ for these panels
PANEL_SIZE, PANEL_DPI, PANEL_TITLE_SIZE = (2.33, 2.33), 600, 9.5
### every panel in the figure uses this one rectangle, so the embedding is drawn at the same
### aspect and the same size in all of them -- see the composites below for why it is a shared
### constant rather than three copies of the same four numbers
PANEL_RECT = (0.02, 0.02, 0.98, 0.9)
PERCENTILE = 99
LEG_SCALE = 0.85
LEG_FONT, LEG_MARKER = 6.0 * LEG_SCALE, 6.5 * LEG_SCALE
MARGIN, GRID, NUDGE_X, FRAME_LW = 0.045, 60, -0.25, 0.6

Colours = px.colors.qualitative.Dark24
Colours.remove('#222A2A')
plt.rcParams['axes.prop_cycle'] = plt.cycler(color=Colours)
Colours = np.asarray(Colours)

### (group, slot, gene). Each unique gene is rendered once; Nfia/Nfib and Zfhx3 fill more than
### one slot and the manifest says so rather than the file being written twice.
LAYOUT = [
    ("Progenitor_Temporal", "Early",  "Lin28a"), ("Progenitor_Temporal", "Mid", "Npas3"),  ("Progenitor_Temporal", "Late", "Nfia"),
    ("Progenitor_Temporal", "Early2", "Lin28b"), ("Progenitor_Temporal", "Mid2", "Nr6a1"), ("Progenitor_Temporal", "Late2", "Nfib"),
    ("Progenitor_Temporal", "ES-FMG", "Rpl26"),  ("Progenitor_Temporal", "ES-FMG2", "Tcf4"),
    ("Neuron_Temporal", "Early",  "Onecut1"), ("Neuron_Temporal", "Mid", "Zfhx3"), ("Neuron_Temporal", "Late", "Nfia"),
    ("Neuron_Temporal", "Early2", "Onecut2"),                        ("Neuron_Temporal", "Late2", "Nfib"),
    ### Cnmd joins the neuron group's ES-FMG column as the EARLY-neuron selection: the text's early-neuron
    ### claim is that Onecut1/Onecut2 are "biased toward early ventral neurons" while ES-FMG
    ### "identified Cnmd as an early neuron marker with broader representation across both
    ### ventral and dorsal domains", so the panel beside them has to be Cnmd, not an anchor
    ### whose cluster they rank in.
    ("Neuron_Temporal", "ES-FMG", "Zfhx3"),  ("Neuron_Temporal", "ES-FMG2", "D930028M14Rik"),
    ("Neuron_Temporal", "ES-FMG3", "Cnmd"),
    ### Two of the neurogenesis groups carry the ES-FMG markers the Discussion rests on. Atoh1 sits
    ### with Gsg1l because the claim is a comparison between them ("Atoh1 was identified as a
    ### more specific marker of dI1 differentiation than Gsg1l"); Rassf4 and Tfdp2 sit with
    ### Tfap2b because they come from the same sentence and the same figure reference ("In
    ### addition to recovering Tfap2b, ES-FMG highlighted Rassf4 ... and Tfdp2").
    ### Eya2 is the one gene here with no sentence in the manuscript to place it. It goes in the
    ### Tfap2b group on the data: its own ES-FMG cluster is the neurogenesis programme that group
    ### already holds --
    ### Gadd45g 0.166, Rassf4 0.118, Dll3 0.108, Dcc 0.104, Tfap2b 0.092 -- so it sits with the
    ### two genes of that cluster already in the panel. Read it knowing Eya2 has a second job
    ### in this project: Make_Cell_Class_Labels.py uses Eya2+/Six1+ to call the Non-CNS
    ### peripheral sensory neurons, and those cells carry its highest expression.
    ### Cthrc1 is placed on the same basis as Eya2 and with the same caveat -- no sentence in
    ### the manuscript, so the slot comes from its own ES-FMG cluster, which is a neurogenesis
    ### programme: Neurog1 0.131, Neurod4 0.115, Neurog3 0.051, Nkx2-2 0.050, Foxa2 0.049. It
    ### is a VENTRAL one, where Eya2's cluster (Gadd45g, Rassf4, Dll3, Tfap2b) is not, so the
    ### two are neighbours in that group rather than duplicates of each other.
    ("Neurogenesis_Tfap2b", "1", "Tfap2b"), ("Neurogenesis_Tfap2b", "2", "Rassf4"), ("Neurogenesis_Tfap2b", "3", "Tfdp2"), ("Neurogenesis_Tfap2b", "4", "Eya2"),
    ("Neurogenesis_Tfap2b", "5", "Cthrc1"),
    ("Neurogenesis_Atoh1", "1", "Pax2"), ("Neurogenesis_Atoh1", "2", "Gsg1l"), ("Neurogenesis_Atoh1", "3", "Atoh1"),
    ("Neurogenesis_Sstr2", "1", "Sstr2"), ("Neurogenesis_Sstr2", "2", "St18"),
]
COMPOSITES = {
    "Neuron_Temporal_Composite":     (["Onecut2", "Zfhx3", "Nfib"], ["#1CA71C", "#FB0D0D", "#B68100"]),
    "Progenitor_Temporal_Composite": (["Lin28a", "Npas3", "Nfia"],  ["#1CA71C", "#FB0D0D", "#B68100"]),
}
### literature gene -> the ES-FMG anchor whose cluster is queried for it. None means the gene is
### itself an ES-FMG selection, so no proxy is needed.
ANCHORS = {"Lin28a": "Rpl26", "Nfib": "Tcf4", "Onecut2": "D930028M14Rik", "Zfhx3": None,
           "Zfhx4": "Zfhx3"}

def expression_vector(adata, gene, layer="Smoothed_Expression"):
    """A gene's expression as a flat 1D array, sparse or dense."""
    values = adata[:, gene].X if layer is None else adata[:, gene].layers[layer]
    if hasattr(values, "toarray"):
        values = values.toarray()
    return np.asarray(values).ravel()

def plot_gene_expression_on_umap(Genes, Cell_Type_Colours, Embedding, adata, ax, fig,
                                 marker_size=1, percentile_clip=97.5,
                                 progenitors_only=False):
    """Colour each cell by whichever of `Genes` it ranks highest in.

    progenitors_only : False (default) plots every cell. True restricts the panel to the
        cells labelled "Neural Progenitor Cells" in adata.obs["Radley_cell_class"]; everything
        else is zeroed before anything else happens, so non-progenitors take no part in
        the percentile clip, the percentile ranks, the per-gene normalisation or the plot.
        Masking first matters: leaving them in would let cells that are never drawn set
        the colour scale for the cells that are.

        Radley_cell_class is written by Make_Cell_Class_Labels.py and splits the data three ways
        -- Neural Progenitor Cells (Sox2+/Gadd45g-), Neurons, and Non-CNS (Sox10+/Plp1+
        crest and Schwann cell precursors, plus Six1+/Eya2+ peripheral sensory neurons).
        Selecting the class rather than thresholding Sox2 keeps the Non-CNS cells out:
        crest and Schwann cell precursors are genuinely Sox2-positive, so no Sox2 cut
        separates them from progenitors.

        When True the panel is also framed on the progenitor cells rather than on the
        whole embedding, so the body fills the axes instead of sitting in one corner.

    marker_size : point area passed to scatter. The progenitor panels cover a smaller
        region at the same figure size, so they usually want a larger value than the
        whole-embedding panels -- set it per panel rather than relying on the default.
    """
    mask = Genes != ""
    Genes = Genes[mask]
    Cell_Type_Colours = Cell_Type_Colours[mask]

    n_cells = Embedding.shape[0]
    n_genes = Genes.size
    expr = np.zeros((n_genes, n_cells))
    prctl = np.zeros_like(expr)

    # --- MASK NON-PROGENITORS FIRST, so they cannot influence anything downstream
    if progenitors_only:
        cell_class = np.asarray(adata.obs["Radley_cell_class"]).astype(str)
        shown = cell_class == "Neural Progenitor Cells"
    else:
        shown = np.ones(n_cells, dtype=bool)
    n_shown = int(shown.sum())

    for gi, gene in enumerate(Genes):
        e = expression_vector(adata, gene, "Smoothed_Expression")
        e = np.where(shown, e, 0.0)
        # Guarded: a gene detected in very few cells has a zero percentile, and clipping
        # at zero would erase it from the panel entirely.
        upper = np.percentile(e[shown], percentile_clip) if n_shown else 0
        e = np.clip(e, 0, upper) if upper > 0 else e
        expr[gi] = e
        # Ranks over the shown cells only; masked cells stay at 0 and are dropped below.
        r = np.zeros(n_cells)
        r[shown] = e[shown].argsort().argsort() / max(n_shown - 1, 1)
        prctl[gi] = r

    best_gene_idx = prctl.argmax(axis=0)
    expr = expr / (np.max(expr, axis=1).reshape(n_genes, 1) + 1e-9)
    keep = (expr.sum(axis=0) > 0) & shown

    vals = expr[best_gene_idx, np.arange(n_cells)]
    colours = Cell_Type_Colours[best_gene_idx]

    rgba = np.array([np.concatenate([v * np.array(to_rgba(c))[:3], [1.0]])
                     for c, v in zip(colours[keep], vals[keep])])
    order = np.argsort(vals[keep])

    ax.scatter(Embedding[keep][order, 0], Embedding[keep][order, 1],
               s=marker_size, marker="o", c=rgba[order], linewidths=0)
    ax.set_xticks([]); ax.set_yticks([])

    # --- frame the panel on the cells it actually shows
    # Limits come from `shown`, not `keep`, so every progenitors_only panel is framed
    # identically whatever its gene list -- otherwise a list whose genes happen to be
    # silent in one corner would quietly crop the panel differently from its neighbours.
    if progenitors_only:
        sub = Embedding[shown]
        x_pad = 0.03 * np.ptp(sub[:, 0]); y_pad = 0.03 * np.ptp(sub[:, 1])
        ax.set_xlim(sub[:, 0].min() - x_pad, sub[:, 0].max() + x_pad)
        ax.set_ylim(sub[:, 1].min() - y_pad, sub[:, 1].max() + y_pad)
    else:
        ax.set_xlim(UMAP_XLIM); ax.set_ylim(UMAP_YLIM)

    # --- one colour bar per gene, in columns down the right-hand side
    mappables = []
    for gene, colour in zip(Genes, Cell_Type_Colours):
        cmap = LinearSegmentedColormap.from_list(f"{gene}_map", ["black", to_rgba(colour)])
        sm = ScalarMappable(cmap=cmap, norm=Normalize(vmin=0, vmax=1))
        sm.set_array([])
        mappables.append((sm, gene))

    bars_per_column = 4
    n_columns = math.ceil(len(mappables) / bars_per_column)
    bar_w, bar_h, v_spacing, h_spacing = 0.02, 0.2, 0.06, 0.12
    fig.subplots_adjust(right=0.82 + n_columns * (bar_w + h_spacing))

    for col_idx in range(n_columns):
        col = mappables[col_idx * bars_per_column:(col_idx + 1) * bars_per_column]
        total_height = len(col) * bar_h + (len(col) - 1) * v_spacing
        y_top = 0.5 + total_height / 2
        for row_idx, (sm, gene) in enumerate(col):
            y0 = y_top - (row_idx + 1) * bar_h - row_idx * v_spacing
            x0 = 1.02 + col_idx * (bar_w + h_spacing)
            cax = ax.inset_axes([x0, y0, bar_w, bar_h], transform=ax.transAxes)
            cb = fig.colorbar(sm, cax=cax)
            cb.set_ticks([0, 1])
            cb.set_ticklabels(["0.00", "1.00"])
            cb.ax.set_ylabel(gene, rotation=270, labelpad=-20, va="bottom", fontsize=7)
            cb.ax.tick_params(labelsize=6)
    return n_shown


adata = ad.read_h5ad(result("ES_adata.h5ad"), backed="r")
ES_UMAP_Embedding = np.load(result("ES_UMAP_Embedding.npy"), allow_pickle=True)
Gene_Names = np.asarray(adata.var_names).astype(str)
Timepoint = np.asarray(adata.obs["timepoint"])

Need = sorted({g for _, _, g in LAYOUT} | {g for gs, _ in COMPOSITES.values() for g in gs})
Missing = [g for g in Need if g not in set(Gene_Names)]
assert not Missing, f"genes absent from adata: {Missing}"

### shared panel limits, derived as the notebook derives them
_X_Pad = 0.03 * np.ptp(ES_UMAP_Embedding[:, 0])
_Y_Pad = 0.03 * np.ptp(ES_UMAP_Embedding[:, 1])
UMAP_XLIM = [ES_UMAP_Embedding[:, 0].min() - _X_Pad, ES_UMAP_Embedding[:, 0].max() + _X_Pad]
UMAP_YLIM = [ES_UMAP_Embedding[:, 1].min() - _Y_Pad, ES_UMAP_Embedding[:, 1].max() + _Y_Pad]


def save(name):
    plt.xticks([]); plt.yticks([])
    plt.xlim(UMAP_XLIM); plt.ylim(UMAP_YLIM)
    plt.subplots_adjust(*PANEL_RECT)
    plt.savefig(out("Figure_Panels", SUB, name + ".png"), dpi=PANEL_DPI, bbox_inches="tight")
    plt.close()


def single_gene(gene):
    """One expression panel on the shared axes, written into this figure's folder."""
    plt.figure(figsize=PANEL_SIZE)
    plt.title(gene, fontsize=PANEL_TITLE_SIZE)
    Exp = expression_vector(adata, gene, "Smoothed_Expression")
    Upper = np.percentile(Exp, PERCENTILE)
    Exp = np.clip(Exp, 0, Upper) if Upper > 0 else Exp
    Order = np.argsort(Exp)
    plt.scatter(ES_UMAP_Embedding[Order, 0], ES_UMAP_Embedding[Order, 1],
                c=Exp[Order], s=1, linewidths=0, cmap="bwr")
    save("Gene_" + gene)


def timepoint_panel():
    """The timepoint panel, legend included, placed by measured occupancy as Plot_Timepoints does."""
    fig, ax = plt.subplots(figsize=PANEL_SIZE)
    ax.set_title("Embryo timepoints", fontsize=PANEL_TITLE_SIZE)
    for g in np.unique(Timepoint):
        i = np.where(Timepoint == g)[0]
        ax.scatter(ES_UMAP_Embedding[i, 0], ES_UMAP_Embedding[i, 1], s=0.5, linewidths=0,
                   label=str(g))
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_xlim(UMAP_XLIM); ax.set_ylim(UMAP_YLIM)
    fig.subplots_adjust(*PANEL_RECT)

    def legend_at(cx, cy, ncol):
        return ax.legend(loc="center", bbox_to_anchor=(cx, cy), ncol=ncol, fontsize=LEG_FONT,
                         markerscale=LEG_MARKER, frameon=True, borderpad=0.45,
                         labelspacing=0.45, handletextpad=0.4, columnspacing=0.9,
                         framealpha=1.0, edgecolor="#AAAAAA", fancybox=True)

    inv = ax.transAxes.inverted()
    pts = inv.transform(ax.transData.transform(ES_UMAP_Embedding))
    best = None
    for ncol in (1, 2, 3, 6):
        leg = legend_at(0.5, 0.5, ncol)
        fig.canvas.draw()
        bb = leg.get_window_extent(fig.canvas.get_renderer())
        (x0, y0), (x1, y1) = inv.transform((bb.x0, bb.y0)), inv.transform((bb.x1, bb.y1))
        w, h = x1 - x0, y1 - y0
        leg.remove()
        if w > 1 - 2 * MARGIN or h > 1 - 2 * MARGIN:
            continue
        for cx in np.linspace(MARGIN + w / 2, 1 - MARGIN - w / 2, GRID):
            for cy in np.linspace(MARGIN + h / 2, 1 - MARGIN - h / 2, GRID):
                inside = ((np.abs(pts[:, 0] - cx) <= w / 2) &
                          (np.abs(pts[:, 1] - cy) <= h / 2)).mean()
                key = (round(inside, 6), -(cx + (1 - cy)), abs(np.log(w / h)))
                if best is None or key < best[0]:
                    best = (key, cx, cy, ncol, w, h)
    (cov, _, _), cx, cy, ncol, w, h = best
    cx = float(np.clip(cx + NUDGE_X, MARGIN + w / 2, 1 - MARGIN - w / 2))
    cov = ((np.abs(pts[:, 0] - cx) <= w / 2) & (np.abs(pts[:, 1] - cy) <= h / 2)).mean()
    leg = legend_at(cx, cy, ncol)
    leg.get_frame().set_linewidth(FRAME_LW)
    fig.savefig(out("Figure_Panels", SUB, "Timepoint_Reference.png"), dpi=PANEL_DPI, bbox_inches="tight")
    plt.close()
    print(f"  Timepoint_Reference: legend ncol={ncol} at ({cx:.3f}, {cy:.3f}), "
          f"cells covered {cov * 100:.3f}%", flush=True)


FM = np.load(result("ES_FMG_Marker_Genes.npy"), allow_pickle=True).astype(str)
CH = np.asarray(np.load(result("ES_FMG_Chosen_Clusters.npy"), allow_pickle=True)).astype(int)


def anchor_rank(anchor, target):
    """Rank of `target` within `anchor`'s ES-FMG cluster, by descending ESS. Recomputed from the
    object, so the figure's annotation text is derived rather than transcribed."""
    w = np.where(FM == anchor)[0]
    assert len(w), f"{anchor} is not among the 400 ES-FMG genes"
    col = int(CH[w[0]])
    with h5py.File(result("ES_adata.h5ad"), "r") as H:
        v = np.asarray(H["varm/Clusts_Secondary_Features_Max_ESS_Features_ESSs"][:, col]).ravel()
    order = np.argsort(-v)
    return int(np.where(Gene_Names[order] == target)[0][0]) + 1, float(v[Gene_Names == target][0])


print("recomputing ES-FMG cluster ranks", flush=True)
Notes = {}
for target, anchor in ANCHORS.items():
    if anchor is None:
        r, e = anchor_rank(target, target)
        Notes[target] = f"{target} is itself an ES-FMG selection (rank {r} of its own cluster)"
    else:
        r, e = anchor_rank(anchor, target)
        Notes[target] = f"{target} = Rank {r} of {anchor} ES-FMG cluster"
    print(f"  {Notes[target]}   (ESS {e:.4f})", flush=True)

print("single-gene panels", flush=True)
for g in sorted({g for _, _, g in LAYOUT}):
    single_gene(g)
    print(f"  Gene_{g}.png", flush=True)

print("composites", flush=True)
EXPECT_W = PANEL_SIZE[0] * (PANEL_RECT[2] - PANEL_RECT[0])
EXPECT_H = PANEL_SIZE[1] * (PANEL_RECT[3] - PANEL_RECT[1])

for name, (genes, cols) in COMPOSITES.items():
    fig, ax = plt.subplots(figsize=PANEL_SIZE)
    plot_gene_expression_on_umap(np.array(genes), np.array(cols), ES_UMAP_Embedding, adata,
                                 ax, fig, marker_size=1, percentile_clip=97.5,
                                 progenitors_only=False)
    ### plot_gene_expression_on_umap ends by narrowing the axes to make room for its colour
    ### bars. That takes the width out of the scatter, so the embedding came out drawn into a
    ### box taller than it is wide while the timepoint panel and every single-gene panel draw it into a box
    ### wider than it is tall -- the same coordinates at two different aspects, which is not
    ### comparable by eye. The bars are inset axes positioned in ax.transAxes, so they follow
    ### the parent: putting the shared panel rectangle back moves them outside the plot, where
    ### bbox_inches="tight" picks them up, instead of them eating into it.
    fig.subplots_adjust(*PANEL_RECT)
    fig.canvas.draw()
    bb = ax.get_window_extent(fig.canvas.get_renderer())
    w, h = bb.width / fig.dpi, bb.height / fig.dpi
    assert abs(w - EXPECT_W) < 1e-6 and abs(h - EXPECT_H) < 1e-6, (name, w, h)
    fig.savefig(out("Figure_Panels", SUB, name + ".png"), dpi=PANEL_DPI, bbox_inches="tight")
    plt.close()
    print(f"  {name}.png  ({', '.join(genes)})  plot box {w:.3f} x {h:.3f} in", flush=True)

timepoint_panel()

Rows = [dict(group=p, slot=s, gene=g, file=f"Gene_{g}.png", annotation=Notes.get(g, ""))
        for p, s, g in LAYOUT]
Rows += [dict(group="Timepoints_And_Composites", slot="1", gene="timepoint", file="Timepoint_Reference.png", annotation=""),
         dict(group="Timepoints_And_Composites", slot="2", gene=" + ".join(COMPOSITES["Neuron_Temporal_Composite"][0]),
              file="Neuron_Temporal_Composite.png", annotation=""),
         dict(group="Timepoints_And_Composites", slot="3", gene=" + ".join(COMPOSITES["Progenitor_Temporal_Composite"][0]),
              file="Progenitor_Temporal_Composite.png", annotation="")]
M = pd.DataFrame(Rows)
M.to_csv(out("panel_manifest.csv"), index=False)
adata.file.close()
print()
print(M.to_string(index=False))

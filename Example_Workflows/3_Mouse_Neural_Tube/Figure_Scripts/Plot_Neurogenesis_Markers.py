"""The neurogenesis composite panel: six neurogenesis marker genes on the ESFS cell embedding.

The plotting function is plot_gene_expression_on_umap of Mouse_Neural_Tube_Plotting.ipynb,
copied verbatim rather than reimplemented, so the panel is drawn the same way as the
notebook's composite panels.

Gene list: Tfdp2, Gadd45g, Sstr2, St18, Cntn2, Ina. The panel takes its colours from
Colours[arange(n_genes)].

Output: Outputs/Figure_Panels/Neurogenesis_Markers.png
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from workflow_paths import data, result, out
import math
import numpy as np
import anndata as ad
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import plotly.express as px
from matplotlib.colors import to_rgba, LinearSegmentedColormap, Normalize
from matplotlib.cm import ScalarMappable

PANEL_DPI = 600
GENES = np.array(["Tfdp2", "Gadd45g", "Sstr2", "St18", "Cntn2", "Ina"])
SIZE, MARKER_SIZE, PROGENITORS_ONLY = (3.1, 3.78), 1, False

Colours = px.colors.qualitative.Dark24
Colours.remove('#222A2A')
plt.rcParams['axes.prop_cycle'] = plt.cycler(color=Colours)
Colours = np.asarray(Colours)


def panel_path(name):
    return out("Figure_Panels", name + ".png")


def expression_vector(adata, gene, layer="Smoothed_Expression"):
    """A gene's expression as a flat 1D array, sparse or dense. From the same notebook cell."""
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
### the shared panel limits, derived exactly as the notebook derives them so this panel
### covers the same region of the plane as the panels of the plotting notebook
_X_Pad = 0.03 * np.ptp(ES_UMAP_Embedding[:, 0])
_Y_Pad = 0.03 * np.ptp(ES_UMAP_Embedding[:, 1])
UMAP_XLIM = [ES_UMAP_Embedding[:, 0].min() - _X_Pad, ES_UMAP_Embedding[:, 0].max() + _X_Pad]
UMAP_YLIM = [ES_UMAP_Embedding[:, 1].min() - _Y_Pad, ES_UMAP_Embedding[:, 1].max() + _Y_Pad]

Gene_Names = set(np.asarray(adata.var_names).astype(str))
Missing = [g for g in GENES if g not in Gene_Names]
assert not Missing, f"genes absent from adata: {Missing}"

fig, ax = plt.subplots(figsize=SIZE)
N_Shown = plot_gene_expression_on_umap(GENES, Colours[np.arange(GENES.shape[0])],
                                       ES_UMAP_Embedding, adata, ax, fig,
                                       marker_size=MARKER_SIZE, percentile_clip=97.5,
                                       progenitors_only=PROGENITORS_ONLY)
out_file = panel_path("Neurogenesis_Markers")
plt.savefig(out_file, dpi=PANEL_DPI, bbox_inches="tight")
plt.close()
adata.file.close()
print(f"wrote {os.path.basename(out_file)}: {GENES.shape[0]} genes, {N_Shown} cells shown")

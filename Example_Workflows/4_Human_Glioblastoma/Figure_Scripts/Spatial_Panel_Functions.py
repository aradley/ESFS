"""Shared functions for the spatial gene panels of the glioblastoma figures. This file is imported
by Plot_Spatial_Marker_Genes.py, Plot_Factor_Comparison.py and Plot_Factor_Oversmoothing.py. It is
not run on its own.

  plot_gene_spatial_embedding   the panel function of Human_Glioblastoma_Workflow.ipynb: one tumour
                                at its spatial coordinates, each spot coloured by the gene with the
                                highest percentile-ranked expression
  load                          dense columns of X for a list of genes, read from ES_adata.h5ad
                                without loading the object. X holds the counts after
                                normalize_total + scale(zero_center=False)
  smoother                      the mean over each spot and its two rings of hexagonal neighbours
  panel_values                  what the panels draw for one gene in one tumour: log2(X + 1) clipped
                                at its 97.5th percentile
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from workflow_paths import data, result, out
import h5py
import numpy as np
import scipy.sparse as sp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.spatial import cKDTree

H5 = result("ES_adata.h5ad")
FIGSIZE = (5, 3)
CLIP = 97.5

### SciPy >= 1.14 dropped the .A shorthand that the notebook function uses on sparse slices
if not hasattr(sp.csr_matrix, "A"):
    sp.csr_matrix.A = property(lambda self: self.toarray())


# ---------------------------------------------------------------- the workflow notebook's function.
# Two differences: .X.A where the notebook writes .X.toarray() (the same, with the lines above), and
# the empty-panel fallback marked below
def plot_gene_spatial_embedding(
    sample, genes, adata, colours,
    percentile_clip=97.5,
    smoothed=True,
    marker_size=30,
    bars_per_col=4,
    colorbar_scale=1.0,
    colorbar_column_spacing=0.06,
    figsize=None
):
    """
    Plot spatial expression for one sample. Each spot is colored by the gene
    with the highest percentile-ranked expression, modulated by that gene's color.
    Skips any genes that are "None" or None.
    """

    import numpy as np
    import matplotlib.pyplot as plt
    from matplotlib.colors import to_rgba
    from matplotlib import colors as mcolors
    from matplotlib.gridspec import GridSpec

    # --- Validate sample
    if sample not in adata.obs['sample'].unique():
        raise ValueError(f"Sample '{sample}' not found.")

    # --- Convert to arrays
    genes = np.array(genes, dtype=object)
    colours = np.array(colours, dtype=object)

    # --- Filter out None strings or None objects
    valid_mask = np.array([ (g not in [None, "None", ""]) for g in genes ])

    genes = genes[valid_mask]
    colours = colours[valid_mask]

    # If nothing remains, stop gracefully
    if len(genes) == 0:
        raise ValueError("All genes were None. Nothing to plot.")

    n_genes = len(genes)

    # --- Subset sample
    adata_sample = adata[adata.obs['sample'] == sample]
    coords = adata_sample.obsm['spatial']
    x, y = coords[:, 1], coords[:, 0]
    n_spots = adata_sample.shape[0]

    # --- Compute expression matrix
    expr = np.zeros((n_genes, n_spots))
    for i, gene in enumerate(genes):
        if gene not in adata_sample.var_names:
            raise ValueError(f"Gene '{gene}' not found in sample '{sample}'.")
        if smoothed:
            e = adata_sample[:, gene].layers['Smoothed_Expression']
        else:
            e = np.log2(adata_sample[:, gene].X.A + 1)
        e = e.toarray().flatten() if hasattr(e, 'toarray') else e.flatten()
        e = np.clip(e, 0, np.percentile(e, percentile_clip))
        expr[i] = e

    expr_max = np.max(expr, axis=1, keepdims=True)
    expr_norm = expr / (expr_max + 1e-9)

    # --- Percentile ranks
    ranks = expr.argsort(axis=1).argsort(axis=1)
    prctl = ranks / (n_spots - 1)

    best_idx = prctl.argmax(axis=0)
    best_vals = expr_norm[best_idx, np.arange(n_spots)]
    best_colors = colours[best_idx]

    # --- Filter zero-expression spots
    x_all, y_all = x, y
    valid = expr.sum(axis=0) > 0
    x = x[valid]
    y = y[valid]
    best_vals = best_vals[valid]
    best_colors = best_colors[valid]

    # --- Black → color interpolation
    def black_to_rgba(color, value):
        rgb = np.array(to_rgba(color))[:3]
        return np.concatenate([value * rgb, [1.0]])

    rgba = np.array([black_to_rgba(c, v) for c, v in zip(best_colors, best_vals)])

    # --- Sort so high-expression points drawn last
    order = np.argsort(best_vals)
    x = x[order]
    y = y[order]
    rgba = rgba[order]

    # --- Layout
    scatter_width = 6
    scatter_height = 6
    n_cols = int(np.ceil(n_genes / bars_per_col))
    colorbar_total_width = n_cols * 1.2 * colorbar_scale

    if figsize is None:
        figsize = (scatter_width + colorbar_total_width, scatter_height)

    fig = plt.figure(figsize=figsize)
    fig.patch.set_facecolor('black')
    gs = GridSpec(1, 2, width_ratios=[scatter_width, colorbar_total_width], wspace=0.2)

    # --- Scatter plot
    ax = fig.add_subplot(gs[0])
    ax.set_facecolor("black")
    ax.scatter(x, y, c=rgba, s=marker_size, marker='h', edgecolor='none')
    ### the one change from the notebook: when no gene survives the 97.5th-percentile clip anywhere in
    # this tumour (detected in < 2.5% of its spots) nothing is drawn, so the limits fall back to
    # the tissue's extent and the panel is black instead of raising on an empty array
    if len(x):
        ax.set_xlim(x.min(), x.max())
        ax.set_ylim(y.min(), y.max())
    else:
        ax.set_xlim(x_all.min(), x_all.max())
        ax.set_ylim(y_all.min(), y_all.max())
    ax.invert_yaxis()
    ax.set_aspect('equal')
    ax.axis('off')
    ax.set_title(sample, fontsize=12, color='white')

    fig.canvas.draw()
    ax_pos = ax.get_position()

    # --- Colorbars
    bar_width = 0.015 * colorbar_scale
    bar_spacing_x = colorbar_column_spacing * colorbar_scale
    spacing_y = 0.2

    for col in range(n_cols):
        start_idx = col * bars_per_col
        end_idx = min(start_idx + bars_per_col, n_genes)
        bar_subset = list(zip(genes[start_idx:end_idx], colours[start_idx:end_idx]))
        n_bars_this_col = len(bar_subset)

        total_height = ax_pos.height
        bar_height = total_height / (bars_per_col + (bars_per_col - 1) * spacing_y)
        actual_height = (
            n_bars_this_col * bar_height + (n_bars_this_col - 1) * spacing_y * bar_height
        )

        y_center = (ax_pos.y0 + ax_pos.y1) / 2
        y_top = y_center + actual_height / 2

        for row, (gene, color) in enumerate(bar_subset):
            x0 = ax_pos.x1 + 0.02 + col * (bar_width + bar_spacing_x)
            y0 = y_top - (row + 1) * bar_height - row * spacing_y * bar_height

            ax_cb = fig.add_axes([x0, y0, bar_width, bar_height])
            cmap = mcolors.LinearSegmentedColormap.from_list(f"{gene}_cmap", ["black", color])
            norm = mcolors.Normalize(vmin=0, vmax=1)
            sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
            sm.set_array([])

            cb = fig.colorbar(sm, cax=ax_cb)
            cb.set_ticks([0, 1])
            cb.set_ticklabels(["0", "1"])
            cb.ax.set_ylabel(gene, rotation=270, labelpad=-5, fontsize=6, color='white')
            cb.ax.tick_params(labelsize=6)
            cb.outline.set_edgecolor('white')
            cb.ax.yaxis.set_tick_params(color='white')
            plt.setp(cb.ax.get_yticklabels(), color='white')
# ------------------------------------------------------------------------- end of the notebook's function


def load(genes_needed):
    with h5py.File(H5, "r") as f:
        genes = np.asarray(f["var"][f["var"].attrs["_index"]]).astype(str)
        spots = np.asarray(f["obs"][f["obs"].attrs["_index"]]).astype(str)
        cats = np.asarray(f["obs"]["sample"]["categories"]).astype(str)
        sample = cats[np.asarray(f["obs"]["sample"]["codes"])]
        spatial = np.asarray(f["obsm"]["spatial"]).astype(float)
        pos = {g: i for i, g in enumerate(genes)}
        X = f["X"]; ip = X["indptr"]
        cols = {}
        for g in genes_needed:
            j = pos[g]; a, b = ip[j], ip[j + 1]
            v = np.zeros(len(spots), np.float32)
            v[X["indices"][a:b]] = X["data"][a:b]
            cols[g] = v
    return spots, sample, spatial, cols


def smoother(xy):
    """Row-normalised mean over each spot and its two rings of hexagonal neighbours."""
    tree = cKDTree(xy)
    d0 = np.median(tree.query(xy, k=2)[0][:, 1])
    pairs = tree.query_pairs(2.05 * d0, output_type="ndarray")
    n = len(xy)
    W = sp.coo_matrix((np.ones(2 * len(pairs)), (np.r_[pairs[:, 0], pairs[:, 1]],
                                                 np.r_[pairs[:, 1], pairs[:, 0]])), shape=(n, n))
    W = (W + sp.eye(n)).tocsr()
    W = sp.diags(1 / np.asarray(W.sum(1)).ravel()) @ W
    ### ring-1 only, for the spatial autocorrelation check
    p1 = tree.query_pairs(1.05 * d0, output_type="ndarray")
    A1 = sp.coo_matrix((np.ones(2 * len(p1)), (np.r_[p1[:, 0], p1[:, 1]], np.r_[p1[:, 1], p1[:, 0]])),
                       shape=(n, n)).tocsr()
    return W, A1


def panel_values(v):
    """What the panels draw for one gene in one tumour: log2(X+1) clipped at its 97.5th pct."""
    e = np.log2(v + 1)
    return np.clip(e, 0, np.percentile(e, CLIP))



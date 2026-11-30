"""How Hotspot modules and cNMF factors change the spatial niches of the tumour-specific marker
genes.

Each tumour-specific marker gene is compared, within each of the four tumours, with the
module/factor matched to it in Plot_Factor_Comparison.py (Factor_Comparison_<method>/matches.csv).
The script writes:

1. Structure_Scatter.png -- one panel per method, one point per gene x tumour, placed by how much
   structure the module REMOVES from the gene and how much it ADDS, measured as:
     gene I    the gene's spatial structure in that tumour: Moran's I on the hexagonal first ring
               (each spot's 6 nearest spatial neighbours, row-normalised), of log2(X + 1) as the
               marker gene panels draw it, clipped at 0
     module I  the same for its matched module/factor (score clipped at 0, as drawn)
     fidelity  Pearson r between gene and module after both are averaged over the spot and its
               first ring and scaled to their 97.5th percentile
     retained  min(max(fidelity, 0)^2 x gene I, module I, gene I): the share fidelity^2 of the
               gene's structure the module follows (a definition, not an identity)
     removed   gene I - retained     x axis: the gene's structure the module does not reproduce
     added     module I - retained   y axis: structure in the module that is not the gene's
   so gene I = retained + removed and module I = retained + added. A gene drawn as itself
   (fidelity 1) sits at the origin. Along the y axis: false-positive structure; along the x axis:
   false-negative structure; up and to the right: the gene's structure lost AND other structure
   added (e.g. GFAP in #UKF334), which a net change (module I - gene I) hides. The dashed line
   marks equal amounts added and removed (zero net change). The origin is annotated as the
   original gene expression profile, the far corner as an inverted one (a module anti-correlated
   with the gene has nothing retained, so all of both is counted; a module unrelated to it lands
   there too). Colour: fidelity; filled = the tumour whose list holds the gene (diagonal),
   hollow = another. All five numbers go to oversmoothing_metrics.csv.
   Moran's I uses the same first ring as the fidelity: one graph for both.

2. Niche_Overlay_<method>.png -- the marker gene grid (rows tumours, columns gene lists), each spot
   classed by comparing the expression panel with the module panel, both computed as the panel
   function computes them (97.5% clip, highest percentile wins, bright = winner >= half its max)
   AFTER averaging every gene and module over the spot and its first ring -- the same operator
   as the fidelity. Compared spot by spot instead, the dropout speckle of the raw gene panels
   counts as niche the module "lost" (61-94% of every panel, diagonal or not).
     preserved   both panels bright with the same slot (the module drawn for that gene)
     recoloured  both bright, but the module panel shows another gene's slot there: the gene's
                 niche has been absorbed into a module standing for something else (merging)
     dimmed      the gene panel is bright and the module panel is dark: the niche is gone
     added       the module panel is bright and no gene of the list is: structure that is not
                 in the genes
   Each title gives recoloured and dimmed as shares of the gene panel's bright spots and added as
   a share of the module panel's.

3. Example_<method>_<a|b|c>_<kind>.png -- for each method, three points chosen by rule (not by
   eye), circled and lettered on the scatter in their type's colour (Okabe-Ito: conserved bluish
   green, false positive vermillion, false negative blue; checked for colour-blind separation).
   Each is drawn across ALL FOUR tumours, the gene in one row and its module in the next (black to
   the gene's colour in the marker gene grid, each panel clipped at its own 97.5th percentile),
   with the example's tumour framed in that colour and each module panel giving its Moran's I and
   fidelity in that tumour. The module was matched to the gene over all 15 tumours at once, so its
   pattern in any one tumour may belong to the gene or to whatever else the module stands for --
   across the four tumours that shows where false-positive structure comes from and where
   false-negative structure went.
   Each example must also be VISIBLE in the grids, so the two figures show the same thing. A slot
   is visible in a panel when it wins >= 5% of the tumour's spots at >= half its maximum
   brightness, measured with panel_state (the panel function's 97.5% clip, highest percentile
   wins). Without this a point can be real on the scatter and absent from the grid: a module
   matched to two genes of one list gives two identical slots, and the first in the colour order
   takes every tie, so the second gene's colour never appears. The rules:
     a conserved       in its own tumour's (diagonal) panel: a structured gene (I >= 0.3), visible in
                       the expression panel, with >= 60% of those spots shown in its colour in the
                       method's panel and module I within 0.2 of gene I; the highest fidelity
     b false positive  a near-unstructured gene (I <= 0.15, fidelity < 0.3) that is not visible in
                       the expression panel while its module is visible in the method's; the
                       one whose module gains the most structure (module I - gene I)
     c false negative  in its own tumour's (diagonal) panel: a structured gene (I >= 0.3), visible
                       in the expression panel, with < 50% of those spots kept in its colour in the
                       method's panel; the one whose module loses the most structure (gene I - module I)
   Two of the rule's top points are shown in the main figure instead (MAIN: cNMF's false positive
   and Hotspot's false negative); the supplementary examples then show the next point of that kind
   with a different gene. For that replacement a false negative may come from ANY panel the gene
   is visible in, not only its own tumour's: a gene structured in another tumour whose module
   misses it (the own-tumour pool's next points lose little structure -- Hotspot's: CLDN11 0.19,
   IGFBP2 in #UKF313 0.10). The main figure's examples are circled on the scatter too, numbered
   (i), (ii) in their type's colour.
   Rows of the chosen points (figure = main or supplement), with the panel (row tumour, column
   gene list) each is visible in, go to examples.csv; every slot's visibility in every panel goes
   to panel_visibility.csv.

4. Oversmoothing_Combined.png -- 1 and 3 in one figure: a column per method, its scatter on top
   and its three four-tumour examples beneath it. Cut from that same figure, at its sizes and
   fonts: Oversmoothing_Scatters.png (the scatter row and colour bar, shown with
   Oversmoothing_Legend.png) and Oversmoothing_Examples.png (the example blocks). The scatter row
   and the examples are cut to the same horizontal extent, so they still line up when stacked.

5. Oversmoothing_Main_Examples.png -- the main figure's two examples, (i) and (ii), side by side in
   one row A4_W inches wide, the width of Tumour_Marker_Genes_Own_Tumour.png
   (Plot_Ravi_Figure_Panels.py) it sits under.

Reads:  ES_adata.h5ad (X, through Spatial_Panel_Functions.load); the gene lists and colours in
        Human_Glioblastoma_Workflow.ipynb; Factor_Comparison_<method>/matches.csv
        (Plot_Factor_Comparison.py); ravi_cnmf_usage_k7.csv;
        Hotspot_ESGSS/ravi_hotspot_scores_esgss894.csv
Writes: Outputs/Figure_Panels/Oversmoothing_{Scatters,Legend,Examples,Main_Examples}.png
        Outputs/Figure_Panels/Factor_Oversmoothing/   every other figure
        Outputs/Factor_Oversmoothing/                 the four CSVs

    python Figure_Scripts/Plot_Factor_Oversmoothing.py
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from workflow_paths import data, result, out
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.spatial import cKDTree
import scipy.sparse as sp
import Spatial_Panel_Functions as S
import Plot_Factor_Comparison as FF

OUT = "Factor_Oversmoothing"            # sub-folder for this script's tables and its other figures
### cNMF and Hotspot on the 894-gene ES-GSS graph, each drawn once Plot_Factor_Comparison.py has matched it
METHODS = [m for m in ["cnmf_k7", "hotspot_esgss"]
           if os.path.exists(result(f"Factor_Comparison_{m}", "matches.csv"))]
CLIP, THR = 97.5, 0.5
VIS = 0.05
### spatial boxes: share of each box's height kept free below the tissue for its numbers, and the hexagon
# marker's width relative to the spot spacing
STRIP, HEX = 0.11, 1.12
### example types: letter, name, colour (Okabe-Ito; every pair separable under protan, deutan and tritan)
KINDS = [("a", "conserved", "#009e73"), ("b", "false-positive", "#d55e00"), ("c", "false-negative", "#0072b2")]
KCOL = {k: c for _, k, c in KINDS}
### the examples the main figure shows, by (method, kind): the rule's top point of each goes there,
# numbered (i), (ii); the supplementary examples show the next point of that kind with a different gene
MAIN = [("cnmf_k7", "false-positive"), ("hotspot_esgss", "false-negative")]
MAIN_LABELS = ["i", "ii"]
A4_W = 6.9        # inches: a full-width panel on an A4 page (210 mm less two 17.5 mm margins)
COL = {"preserved": "#9e9e9e", "recoloured": "#b07cf0", "dimmed": "#3b8fd9", "added": "#f46d43", "none": "#000000"}


def ring(xy, k=6):
    """Row-normalised first-ring neighbour matrix (self excluded) and the ring-mean operator."""
    _, idx = cKDTree(xy).query(xy, k=k + 1)
    n = len(xy)
    W = sp.csr_matrix((np.full(n * k, 1.0 / k), (np.repeat(np.arange(n), k), idx[:, 1:].ravel())), shape=(n, n))
    M = sp.csr_matrix((np.full(n * (k + 1), 1.0 / (k + 1)), (np.repeat(np.arange(n), k + 1), idx.ravel())), shape=(n, n))
    return W, M


def morans_I(v, W):
    vc = v - v.mean(); den = (vc ** 2).sum()
    return float(vc @ (W @ vc) / den) if den > 0 else np.nan


def to_unit(v):
    v = np.clip(np.asarray(v, float), 0, None); up = np.percentile(v, CLIP)
    if up <= 0:
        up = v.max()
    return np.minimum(v, up) / up if up > 0 else np.zeros_like(v)


def corr(a, b):
    a = a - a.mean(); b = b - b.mean(); d = np.sqrt((a @ a) * (b @ b))
    return float(a @ b / d) if d > 0 else np.nan


def panel_state(V):
    """Winner and bright mask of a panel, from a slots x spots matrix, as the panel function does."""
    E = np.vstack([np.clip(v, 0, np.percentile(v, CLIP)) for v in V])
    norm = E / (E.max(1, keepdims=True) + 1e-9)
    win = (E.argsort(1).argsort(1)).argmax(0)
    bright = (norm[win, np.arange(E.shape[1])] >= THR) & (E.sum(0) > 0)
    return win, bright


def panel_visibility(R, lists, tumours, master, geo, expr, mats, hits):
    """For every method x row tumour x column list x gene of that list: the share of the tumour's
    spots the gene's slot visibly wins in the expression panel (expr_vis) and in the method's
    (mod_vis), and the share of the former shown in the gene's colour in the method's panel (kept)."""
    rows = []
    for m in METHODS:
        for t in tumours:
            mask = geo[t][1]
            for L in tumours:
                slots = [g for g in master if g in lists[L]]
                ew, eb = panel_state([expr[g][mask] for g in slots])
                fw, fb = panel_state([np.clip(mats[m][hits[m][g]].values[mask], 0, None) for g in slots])
                for k, g in enumerate(slots):
                    E, F = (ew == k) & eb, (fw == k) & fb
                    rows.append(dict(method=m, tumour=t, gene=g, list=L, expr_vis=E.mean(), mod_vis=F.mean(),
                                     kept=(E & F).sum() / max(E.sum(), 1)))
    return pd.DataFrame(rows).merge(R, on=["method", "tumour", "gene"])


def rank_examples(V, any_panel_fn=False):
    """Every point of one method that qualifies for each kind, best first, by the docstring's rules
    (any_panel_fn: false negatives from every panel, not only each gene's own tumour's)."""
    dI = V.module_I - V.gene_I
    diag = V["list"] == V.tumour
    c = V[diag & (V.gene_I >= 0.3) & (dI.abs() <= 0.2) & (V.expr_vis >= VIS) & (V.kept >= 0.6)]
    fp = V[(V.gene_I <= 0.15) & (V.fidelity < 0.3) & (V.expr_vis < VIS) & (V.mod_vis >= VIS)]
    fn = V[(diag | any_panel_fn) & (V.gene_I >= 0.3) & (V.expr_vis >= VIS) & (V.kept < 0.5)]
    for name, d in [("conserved", c), ("false-positive", fp), ("false-negative", fn)]:
        assert len(d), f"{V.method.iloc[0]}: no {name} point is visible in the marker gene panels under the rules"
    return {"conserved": c.sort_values("fidelity", ascending=False),
            "false-positive": fp.assign(gain=fp.module_I - fp.gene_I).sort_values(["gain", "mod_vis"], ascending=False),
            "false-negative": fn.assign(loss=fn.gene_I - fn.module_I).sort_values("loss", ascending=False)}


def pick_examples(V):
    """The three supplementary examples of one method, and the main figure examples taken from it (MAIN)."""
    m, sup, main = V.method.iloc[0], {}, {}
    for kind, d in rank_examples(V).items():
        if (m, kind) in MAIN:
            main[kind] = d.iloc[0]
            pool = rank_examples(V, any_panel_fn=True)[kind]
            rest = pool[pool.gene != d.iloc[0].gene]
            assert len(rest), f"{m}: no second {kind} example with another gene"
            sup[kind] = rest.iloc[0]
        else:
            sup[kind] = d.iloc[0]
    return sup, main


def box_aspect(geo, tumours, strip=None):
    """Height / width of the spatial boxes: the tallest tumour fills its box, with the strip below."""
    strip = STRIP if strip is None else strip
    a = []
    for t in tumours:
        xy = geo[t][0]; dx, dy = np.ptp(xy[:, 0]), np.ptp(xy[:, 1]); pad = 0.03 * max(dx, dy)
        a.append((dy + 2 * pad) / (dx + 2 * pad))
    return max(a) / (1 - strip)


def box_limits(xy, aspect, strip=None):
    """Data limits fitting a tumour into a box of height / width = aspect at equal x and y scale (no
    stretching), centred, with STRIP of the box height free below the tissue. y runs downwards."""
    STRIP_ = STRIP if strip is None else strip
    x0, x1 = xy[:, 0].min(), xy[:, 0].max(); y0, y1 = xy[:, 1].min(), xy[:, 1].max()
    pad = 0.03 * max(x1 - x0, y1 - y0)
    H = max((y1 - y0 + 2 * pad) / (1 - STRIP_), (x1 - x0 + 2 * pad) * aspect); Wd = H / aspect
    top = (y0 + y1) / 2 - H * (1 - STRIP_) / 2
    return ((x0 + x1) / 2 - Wd / 2, (x0 + x1) / 2 + Wd / 2), (top + H, top)


def block_axes(fig, left, top, bw, bh, gap):
    """The 2 x 4 boxes of one example (gene row, module row), each bw x bh inches, top-left corner
    at (left, top) inches from the figure's top-left."""
    Wf, Hf = fig.get_size_inches()
    mk = lambda x, y: fig.add_axes([x / Wf, 1 - (y + bh) / Hf, bw / Wf, bh / Hf])
    return ([mk(left + k * (bw + gap), top) for k in range(4)],
            [mk(left + k * (bw + gap), top + bh + gap) for k in range(4)])


def draw_block(axs_g, axs_m, m, kind, e, tumours, geo, expr, mats, R, colour, aspect, fs=7, frame_lw=4.2,
               compact=False):
    """One example across the four tumours, in identical black boxes: gene row and module row, each
    clipped at its own 97.5th percentile, the example's tumour framed in its type's colour."""
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("c", ["black", colour])
    fig = axs_g[0].figure
    for ag, am, t in zip(axs_g, axs_m, tumours):
        xy, mask = geo[t]
        xl, yl = box_limits(xy, aspect)
        ### marker size from the spot spacing, so the hexagons tile at any box size
        d = np.median(cKDTree(xy).query(xy, 2)[0][:, 1])
        msize = (HEX * d * ag.get_position().width * fig.get_size_inches()[0] * 72 / (xl[1] - xl[0])) ** 2
        rt = R[(R.method == m) & (R.gene == e.gene) & (R.tumour == t)].iloc[0]
        g_vals = expr[e.gene][mask]
        det = 100 * float((g_vals > 0).mean())
        det = f"{det:.1f}" if det < 1 else f"{det:.0f}"
        frame = t == e.tumour
        txts = ([f"I {rt.gene_I:.2f}, {det}%", f"I {rt.module_I:.2f}, r {rt.fidelity:.2f}"] if compact else
                [f"I {rt.gene_I:.2f}, in {det}% of spots", f"I {rt.module_I:.2f}, fidelity {rt.fidelity:.2f}"])
        for ax, v, txt in [(ag, g_vals, txts[0]), (am, mats[m][e.module].values[mask], txts[1])]:
            v = np.clip(v, 0, None); up = np.percentile(v, CLIP)
            v = np.minimum(v, up) / up if up > 0 else v
            o = np.argsort(v)
            ax.set_facecolor("black")
            ax.scatter(xy[o, 0], xy[o, 1], c=v[o], cmap=cmap, vmin=0, vmax=1, s=msize, marker="h",
                       linewidths=0, rasterized=True)
            ax.set_xlim(xl); ax.set_ylim(yl)
            ax.set_xticks([]); ax.set_yticks([])
            for sp_ in ax.spines.values():
                sp_.set_visible(frame); sp_.set_color(KCOL[kind]); sp_.set_linewidth(frame_lw)
            ax.text(0.5, STRIP / 2, txt, transform=ax.transAxes, ha="center", va="center", color="white",
                    fontsize=fs, fontweight="bold" if frame else "normal")
        ag.set_title(f"{t[1:7]}{(' (own)' if compact else ' (own list)') if rt.diagonal else ''}", fontsize=fs + 0.5,
                     pad=3 if compact else 5,
                     color=KCOL[kind] if frame else "black", fontweight="bold" if frame else "normal")
    axs_g[0].set_ylabel(f"gene\n{e.gene}", fontsize=fs + 1, labelpad=3)
    axs_m[0].set_ylabel(f"{FF.METHODS[m][0].split(',')[0]}\n{feature_word(m)} {e.module}", fontsize=fs + 1, labelpad=3)


def feature_word(m):
    """cNMF features are factors and Hotspot features are modules, as in the text and legends."""
    return "factor" if m.startswith("cnmf") else "module"


def block_heading(letter, kind, e, m):
    return f"({letter}) {kind} structure: {e.gene} in {e.tumour[1:7]}, {feature_word(m)} {e.module}"


def example_figure(m, letter, kind, e, tumours, geo, expr, mats, R, colour, aspect, path):
    bw, gap, L, top = 2.6, 0.06, 0.6, 0.75
    bh = bw * aspect
    fig = plt.figure(figsize=(L + 4 * bw + 3 * gap + 0.1, top + 2 * bh + gap + 0.1), facecolor="white")
    axg, axm = block_axes(fig, L, top, bw, bh, gap)
    draw_block(axg, axm, m, kind, e, tumours, geo, expr, mats, R, colour, aspect, fs=9.5)
    fig.text(L / fig.get_size_inches()[0], 1 - 0.12 / fig.get_size_inches()[1],
             block_heading(letter, kind, e, m) + f" ({FF.METHODS[m][0]}),\nthe {feature_word(m)} matched to {e.gene} over all tumours",
             ha="left", va="top", fontsize=11.5, color=KCOL[kind], fontweight="bold")
    fig.savefig(path, dpi=220, bbox_inches="tight", pad_inches=0.05, facecolor="white")
    plt.close(fig)


def draw_scatter(ax, m, D, ex, lim, main=()):
    """One method's structure removed (x) vs added (y) scatter, its supplementary examples (a)-(c) and any
    main figure examples (main: (label, kind, row)) circled and labelled in their type's colour."""
    ### the zero lines (the axes are offset below and left of zero, to make room for the origin's label)
    # and the line of equal structure added and removed, each annotated
    ax.axhline(0, color="#cccccc", lw=0.6, zorder=0); ax.axvline(0, color="#cccccc", lw=0.6, zorder=0)
    ax.plot([0, lim[1]], [0, lim[1]], color="#555555", lw=1, ls=(0, (4, 3)), zorder=1)
    span = lim[1] - lim[0]
    ### the line's label just below it, three quarters of the way out: clear of the far corner's label and
    # of the example labels near the middle
    notes = [ax.text(0.71 * lim[1] + 0.012 * span, 0.71 * lim[1] - 0.012 * span, "Equal amount of structure added and removed",
                     rotation=45, rotation_mode="anchor", transform_rotates_text=True, ha="center", va="top",
                     fontsize=7.5, color="#555555", style="italic", zorder=1),
             ax.text(lim[0] + 0.02 * span, lim[0] + 0.02 * span, "Original gene expression profile", ha="left",
                     va="bottom", fontsize=7.5, color="#555555", style="italic", zorder=1),
             ax.text(lim[1] - 0.02 * span, lim[1] - 0.02 * span, "Inverted expression profile", ha="right",
                     va="top", fontsize=7.5, color="#555555", style="italic", zorder=1)]
    ax.scatter([0], [0], marker="+", s=40, color="#555555", linewidths=1, zorder=1)
    cmap, norm = plt.get_cmap("viridis"), plt.Normalize(-0.2, 1)
    d = D[~D.diagonal]
    ax.scatter(d.removed, d.added, facecolors="none", edgecolors=cmap(norm(d.fidelity.fillna(0))),
               s=34, linewidths=1.1, zorder=2)
    d = D[D.diagonal]
    ax.scatter(d.removed, d.added, c=cmap(norm(d.fidelity.fillna(0))), s=48,
               edgecolors="black", linewidths=0.5, zorder=3)
    marks = [(letter, KCOL[kind], ex[kind]) for letter, kind, _ in KINDS] + [(l, KCOL[k], e) for l, k, e in main]
    ### final limits first, so labels are placed (and kept) inside them
    ax.set_xlim(lim); ax.set_ylim(lim); ax.set_aspect("equal")
    texts = []
    for label, c, e in marks:
        ax.scatter([e.removed], [e.added], s=160, facecolors="none", edgecolors=c, linewidths=2.4, zorder=5)
        ### labels of right-hand points extend leftwards, so none runs out of its panel
        ### each label starts just above and beside its point
        right = e.removed > 0.6 * lim[1]
        texts.append(ax.text(e.removed + (-0.03 if right else 0.03) * span, e.added + 0.04 * span,
                             f"({label}) {e.gene}\n{e.tumour[1:7]}", color=c, ha="right" if right else "left", fontsize=8.5, fontweight="bold", zorder=6,
                             bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85)))
    ### labels pushed off every point, then each joined back to its point by a leader line in its colour
    from adjustText import adjust_text
    adjust_text(texts, x=D.removed.values, y=D.added.values, ax=ax,
                target_x=[e.removed for _, _, e in marks], target_y=[e.added for _, _, e in marks],
                objects=notes, expand=(1.4, 1.8), force_text=(0.4, 0.6), force_static=(0.6, 0.8), force_pull=(0.12, 0.12),
                max_move=(15, 15), prevent_crossings=True)
    ### adjust_text sees a rotated label only as its upright bounding box, so it can leave an example label
    # over the line's label: sample the rotated label's own rectangle and slide any label touching it
    # sideways, towards its own point's side of the line, until clear
    fig_ = ax.figure; fig_.canvas.draw(); rend = fig_.canvas.get_renderer()
    line_note = notes[0]
    line_note.set_rotation(0); bb = line_note.get_window_extent(renderer=rend); line_note.set_rotation(45)
    w_, h_ = bb.width, bb.height
    a_ = ax.transData.transform(line_note.get_position())
    u_, v_ = np.array([1, 1]) / np.sqrt(2), np.array([1, -1]) / np.sqrt(2)
    ### with a margin of half the text height all round, so glyphs at the ends are covered too
    pad_ = 0.5 * h_
    band = np.array([a_ + s1 * u_ + s2 * v_ for s1 in np.linspace(-w_ / 2 - pad_, w_ / 2 + pad_, 60)
                     for s2 in np.linspace(-pad_, h_ + pad_, 6)])
    for t_, (_, _, e) in zip(texts, marks):
        step = -0.01 * span if e.removed < e.added else 0.01 * span
        for _ in range(80):
            ### the label's white box, which is larger than its text
            t_.update_bbox_position_size(rend)
            b = t_.get_bbox_patch().get_window_extent(renderer=rend).expanded(1.03, 1.08)
            if not ((band[:, 0] > b.x0) & (band[:, 0] < b.x1) & (band[:, 1] > b.y0) & (band[:, 1] < b.y1)).any():
                break
            x, y = t_.get_position()
            t_.set_position((x + step, y))
    ### a label pushed past the y axis would print over its tick labels: shift it back inside
    inv = ax.transData.inverted()
    for t_ in texts:
        left = inv.transform((t_.get_window_extent(renderer=fig_.canvas.get_renderer()).x0, 0))[0]
        if left < lim[0] + 0.012:
            x, y = t_.get_position(); t_.set_position((x + lim[0] + 0.012 - left, y))
    for t_, (_, c, e) in zip(texts, marks):
        ax.annotate("", xy=(e.removed, e.added), xytext=t_.get_position(), zorder=4,
                    arrowprops=dict(arrowstyle="-", color=c, lw=1.0, shrinkA=0, shrinkB=7))
    med = D.groupby("diagonal")[["removed", "added"]].median()
    ax.set_title(f"{FF.METHODS[m][0]}\nmedian structure removed / added:\nown-list genes {med.loc[True, 'removed']:.2f} / "
                 f"{med.loc[True, 'added']:.2f}, others {med.loc[False, 'removed']:.2f} / {med.loc[False, 'added']:.2f}",
                 fontsize=10, loc="left", pad=4)
    ax.set_xlabel("structure removed (false negative): gene I - retained", fontsize=9.5)
    ax.set_ylabel("structure added (false positive): feature I - retained", fontsize=9.5)
    for s_ in ["top", "right"]:
        ax.spines[s_].set_visible(False)


def scatter_legend_handles():
    """Six entries filled column by column into 2 rows x 3 columns."""
    return [Line2D([], [], marker="o", lw=0, color="#777777", markeredgecolor="black", label="gene in this tumour's own list"),
            Line2D([], [], marker="o", lw=0, markerfacecolor="none", markeredgecolor="#777777", label="gene from another tumour's list")] + \
           [Line2D([], [], marker="o", lw=0, markerfacecolor="none", markeredgecolor=c, markeredgewidth=2.4,
                   markersize=9, label=f"({letter}) {kind} example") for letter, kind, c in KINDS] + \
           [Line2D([], [], lw=0, label="(i), (ii): the main figure examples")]


def main():
    cfg = FF.notebook_marker_genes()
    lists = cfg["Marker_Gene_Lists"]; tumours = list(cfg["Marker_Gene_Tumours"])
    genes = list(dict.fromkeys(g for l in lists.values() for g in l))
    spots, sample, spatial, cols = S.load(genes)
    expr = {g: np.log2(cols[g] + 1) for g in genes}
    mats, hits = {}, {}
    for m in METHODS:
        hits[m] = pd.read_csv(result(f"Factor_Comparison_{m}", "matches.csv")).set_index("gene")["module"].astype(str)
        M = pd.read_csv(FF.METHODS[m][1], index_col=0); M.index = M.index.astype(str); M.columns = M.columns.astype(str)
        mats[m] = M.reindex(pd.Index(spots)).fillna(0.0)
    rows = []
    geo, rings = {}, {}
    for t in tumours:
        mask = sample == t
        xy = spatial[mask][:, ::-1].astype(float)
        W, Mring = ring(xy)
        geo[t] = (xy, mask)
        rings[t] = Mring
        for m in METHODS:
            for g in genes:
                ge = expr[g][mask]
                fa = np.clip(mats[m][hits[m][g]].values[mask], 0, None)
                rows.append(dict(method=m, tumour=t, gene=g, module=hits[m][g],
                                 diagonal=g in lists[t], gene_I=morans_I(ge, W), module_I=morans_I(fa, W),
                                 fidelity=corr(to_unit(Mring @ ge), to_unit(Mring @ fa))))
    R = pd.DataFrame(rows)
    ### structure retained, removed and added (docstring, 1)
    gI, mI = R.gene_I.clip(lower=0), R.module_I.clip(lower=0)
    R["retained"] = np.minimum.reduce([R.fidelity.fillna(0).clip(lower=0) ** 2 * gI, mI, gI])
    R["removed"], R["added"] = gI - R.retained, mI - R.retained
    R.to_csv(out(OUT, "oversmoothing_metrics.csv"), index=False)
    ### slots in the marker gene colour order, as both grids draw them
    master = [g for g in cfg["Marker_Gene_Colours"] if g in genes]
    V = panel_visibility(R, lists, tumours, master, geo, expr, mats, hits)
    V.to_csv(out(OUT, "panel_visibility.csv"), index=False)
    EX, MAINEX = {}, {}
    for m in METHODS:
        EX[m], MAINEX[m] = pick_examples(V[V.method == m])
    MAIN_ROWS = [(l, m, k, MAINEX[m][k]) for l, (m, k) in zip(MAIN_LABELS, MAIN) if m in METHODS]
    main_marks = {m: [(l, k, e) for l, mm, k, e in MAIN_ROWS if mm == m] for m in METHODS}
    pd.DataFrame([dict(figure="supplement", letter=l, kind=k, **EX[m][k].to_dict()) for m in METHODS for l, k, _ in KINDS] +
                 [dict(figure="main", letter=l, kind=k, **e.to_dict()) for l, m, k, e in MAIN_ROWS]
                 ).to_csv(out(OUT, "examples.csv"), index=False)

    # ---------------------------------------------------------------- 1. the structure scatter
    fig, axs = plt.subplots(1, len(METHODS), figsize=(6.2 * len(METHODS), 6.2), squeeze=False)
    ### one square range for both axes and every method; headroom so example labels stay inside the axes
    lim = [-0.10, max(R.removed.max(), R.added.max()) + 0.10]
    for ax, m in zip(axs[0], METHODS):
        draw_scatter(ax, m, R[R.method == m], EX[m], lim, main_marks[m])
    sm = plt.cm.ScalarMappable(cmap="viridis", norm=plt.Normalize(-0.2, 1)); sm.set_array([])
    fig.colorbar(sm, ax=axs[0], fraction=0.025, pad=0.02, label="fidelity: r of first-ring-averaged gene and module")
    handles = scatter_legend_handles()
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=9.5, bbox_to_anchor=(0.45, -0.08))
    fig.suptitle("Structure each matched module removes from and adds to its gene, within each tumour "
                 "(retained = fidelity\u00b2 \u00d7 gene I; a gene drawn as itself sits at the origin)", fontsize=11.5)
    fig.savefig(out("Figure_Panels", OUT, "Structure_Scatter.png"), dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # ---------------------------------------------------------------- 3. the examples
    aspect = box_aspect(geo, tumours)
    for m in METHODS:
        for letter, kind, _ in KINDS:
            e = EX[m][kind]
            example_figure(m, letter, kind, e, tumours, geo, expr, mats, R, cfg["Marker_Gene_Colours"][e.gene],
                           aspect, out("Figure_Panels", OUT, f"Example_{m}_{letter}_{kind}.png"))
            print(f"{m} ({letter}) {kind}: {e.gene} in {e.tumour}, module {e.module}: "
                  f"gene I {e.gene_I:.2f}, module I {e.module_I:.2f}, fidelity {e.fidelity:.2f}", flush=True)

    # ---------------------------------------------------------------- 4. scatter + examples, one figure
    ### laid out in inches, so every spatial box is the same size and the columns line up exactly
    nm = len(METHODS)
    bw, gap = 1.55, 0.05                       # spatial box width, gap between boxes
    bh = bw * aspect
    blockw = 4 * bw + 3 * gap
    L, colgap = 0.62, 0.55                     # left margin (row labels), between methods
    S_ = 0.62 * blockw                         # scatter side; each scatter is centred over its column
    sc_top = 1.38                              # under the title and the 2-row legend, and the scatter titles
    blk_top = sc_top + S_ + 0.58               # under the scatter's x axis
    head, names, bgap = 0.18, 0.21, 0.26       # example heading, tumour names, gap to the next block
    blk_h = head + names + 2 * bh + gap + bgap
    Wf, Hf = L + nm * blockw + (nm - 1) * colgap + 0.1, blk_top + 3 * blk_h
    fig = plt.figure(figsize=(Wf, Hf), facecolor="white")
    piece_scatter, piece_examples = [], []          # the artists of each piece, for the separate PNGs
    for i, m in enumerate(METHODS):
        x0 = L + i * (blockw + colgap)
        ax = fig.add_axes([(x0 + (blockw - S_) / 2) / Wf, 1 - (sc_top + S_) / Hf, S_ / Wf, S_ / Hf])
        draw_scatter(ax, m, R[R.method == m], EX[m], lim, main_marks[m])
        piece_scatter.append(ax)
        for r, (letter, kind, _) in enumerate(KINDS):
            e = EX[m][kind]
            y0 = blk_top + r * blk_h
            piece_examples.append(fig.text(x0 / Wf, 1 - y0 / Hf, block_heading(letter, kind, e, m), ha="left", va="top",
                                           fontsize=9.5, fontweight="bold", color=KCOL[kind]))
            axg, axm = block_axes(fig, x0, y0 + head + names, bw, bh, gap)
            draw_block(axg, axm, m, kind, e, tumours, geo, expr, mats, R, cfg["Marker_Gene_Colours"][e.gene], aspect)
            piece_examples += axg + axm
    ### a short colour bar beside the last scatter, inside its column
    cx = L + (nm - 1) * (blockw + colgap) + (blockw + S_) / 2 + 0.15
    cax = fig.add_axes([cx / Wf, 1 - (sc_top + 0.8 * S_) / Hf, 0.11 / Wf, 0.6 * S_ / Hf])
    sm = plt.cm.ScalarMappable(cmap="viridis", norm=plt.Normalize(-0.2, 1)); sm.set_array([])
    cb = fig.colorbar(sm, cax=cax)
    cb.set_label("fidelity: r of first-ring-\naveraged gene and module", fontsize=8.5)
    cb.ax.tick_params(labelsize=8)
    piece_scatter.append(cax)
    leg = fig.legend(handles=scatter_legend_handles(), loc="upper center", ncol=3, frameon=False, fontsize=9.5,
                     bbox_to_anchor=(0.5, 1 - 0.30 / Hf), columnspacing=1.6, handletextpad=0.5)
    fig.suptitle("Structure each matched module removes from and adds to its gene within each tumour, with "
                 "examples across the four tumours (frame: the example's tumour)",
                 fontsize=11.5, y=1 - 0.08 / Hf, va="top")
    fig.savefig(out("Figure_Panels", OUT, "Oversmoothing_Combined.png"), dpi=220, bbox_inches="tight", pad_inches=0.08, facecolor="white")
    ### the same figure cut into its three pieces, each a region of it in inches (so sizes and fonts match);
    # the scatter row and the examples share one horizontal extent so they line up when stacked
    from matplotlib.transforms import Bbox
    fig.canvas.draw(); rend = fig.canvas.get_renderer(); to_in = fig.dpi_scale_trans.inverted()
    extent = lambda arts: Bbox.union([a.get_tightbbox(rend) for a in arts]).transformed(to_in)
    sc_bb, ex_bb = extent(piece_scatter), extent(piece_examples)
    x0_, x1_ = min(sc_bb.x0, ex_bb.x0), max(sc_bb.x1, ex_bb.x1)
    for bb, name in [(Bbox([[x0_, sc_bb.y0], [x1_, sc_bb.y1]]), "Oversmoothing_Scatters.png"),
                     (Bbox([[x0_, ex_bb.y0], [x1_, ex_bb.y1]]), "Oversmoothing_Examples.png")]:
        fig.savefig(out("Figure_Panels", name), dpi=220, bbox_inches=bb.padded(0.06), facecolor="white")
    plt.close(fig)
    ### the legend on its own figure (cut from the combined one it would catch the scatter titles below it),
    # with the same entries, columns and font size
    fl = plt.figure(figsize=(8, 0.6), facecolor="white")
    fl.legend(handles=scatter_legend_handles(), loc="center", ncol=3, frameon=False, fontsize=9.5,
              columnspacing=1.6, handletextpad=0.5)
    fl.savefig(out("Figure_Panels", "Oversmoothing_Legend.png"), dpi=220, bbox_inches="tight", pad_inches=0.04, facecolor="white")
    plt.close(fl)

    # ---------------------------------------------------------------- 5. the main figure's examples, one A4 row
    ### two blocks side by side, A4_W wide in all, saved uncropped so the width is exact
    lab, colgap, gap, head, names = 0.36, 0.22, 0.03, 0.17, 0.15
    bw = ((A4_W - 2 * lab - colgap) / len(MAIN_ROWS) - 3 * gap) / 4
    bh = bw * aspect
    Hf = 0.04 + head + names + 2 * bh + gap + 0.03
    fig = plt.figure(figsize=(A4_W, Hf), facecolor="white")
    for i, (l, m, kind, e) in enumerate(MAIN_ROWS):
        x0 = lab + i * (lab + 4 * bw + 3 * gap + colgap)
        fig.text(x0 / A4_W, 1 - 0.04 / Hf, f"({l}) {kind} structure: {e.gene} in {e.tumour[1:7]}",
                 ha="left", va="top", fontsize=6.5,
                 fontweight="bold", color=KCOL[kind])
        axg, axm = block_axes(fig, x0, 0.04 + head + names, bw, bh, gap)
        draw_block(axg, axm, m, kind, e, tumours, geo, expr, mats, R, cfg["Marker_Gene_Colours"][e.gene], aspect,
                   fs=5, frame_lw=2.2, compact=True)
        print(f"main figure ({l}) {m} {kind}: {e.gene} in {e.tumour}, module {e.module}", flush=True)
    fig.savefig(out("Figure_Panels", "Oversmoothing_Main_Examples.png"), dpi=600, facecolor="white")
    plt.close(fig)

    # ---------------------------------------------------------------- 2. the niche overlays
    summary = []
    for m in METHODS:
        fig, axs = plt.subplots(4, 4, figsize=(15, 15), facecolor="black")
        for i, t in enumerate(tumours):
            xy, mask = geo[t]
            for j, lt in enumerate(tumours):
                gl = lists[lt]
                Mring = rings[t]
                gw, gb = panel_state([Mring @ expr[g][mask] for g in gl])
                fw, fb = panel_state([Mring @ np.clip(mats[m][hits[m][g]].values[mask], 0, None) for g in gl])
                state = np.full(mask.sum(), "none", dtype=object)
                state[gb & fb & (gw == fw)] = "preserved"
                state[gb & fb & (gw != fw)] = "recoloured"
                state[gb & ~fb] = "dimmed"
                state[fb & ~gb] = "added"
                nb, nf = max(gb.sum(), 1), max(fb.sum(), 1)
                rec, dim = (state == "recoloured").sum() / nb, (state == "dimmed").sum() / nb
                added = (state == "added").sum() / nf
                summary.append(dict(method=m, tumour=t, gene_list=lt, diagonal=i == j,
                                    preserved=(state == "preserved").sum() / nb, recoloured=rec, dimmed=dim, added=added))
                ax = axs[i, j]; ax.set_facecolor("black")
                ax.scatter(xy[:, 0], xy[:, 1], c=[COL[s] for s in state], s=cfg["Marker_Gene_Tumours"][t] * 0.55,
                           marker="h", linewidths=0, rasterized=True)
                ax.set_aspect("equal"); ax.invert_yaxis(); ax.axis("off")
                ax.set_title(f"{t[1:7]} drawn, {lt[1:7]} genes\nrecoloured {100 * rec:.0f}%  dimmed {100 * dim:.0f}%  added {100 * added:.0f}%",
                             color="white", fontsize=10, fontweight="bold" if i == j else "normal")
        fig.legend(handles=[Patch(color=COL[k], label=lab) for k, lab in
                            [("preserved", "preserved: same niche in both panels"),
                             ("recoloured", "recoloured: gene niche shown as another gene's module"),
                             ("dimmed", "dimmed: gene niche gone in the module panel"),
                             ("added", "added: module niche where no gene of the list is")]],
                   loc="lower center", ncol=2, frameon=False, fontsize=10.5, labelcolor="white",
                   bbox_to_anchor=(0.5, -0.005))
        fig.suptitle(f"Tumour-specific marker gene niches, gene panels vs {FF.METHODS[m][0]} panels "
                     "(rows: tumour drawn; columns: gene list; diagonal titles bold)", color="white", fontsize=13)
        fig.subplots_adjust(left=0.01, right=0.99, top=0.94, bottom=0.06, wspace=0.04, hspace=0.18)
        fig.savefig(out("Figure_Panels", OUT, f"Niche_Overlay_{m}.png"), dpi=200, facecolor="black")
        plt.close(fig)
    Sm = pd.DataFrame(summary)
    Sm.to_csv(out(OUT, "niche_overlay_summary.csv"), index=False)
    pd.set_option("display.width", 200)
    print(R.groupby(["method", "diagonal"])[["gene_I", "module_I", "fidelity"]].median().round(3).to_string())
    print()
    print(Sm.groupby(["method", "diagonal"])[["preserved", "recoloured", "dimmed", "added"]].mean().round(3).to_string())
    print("written: Outputs/Figure_Panels and Outputs/" + OUT)


if __name__ == "__main__":
    main()

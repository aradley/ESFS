"""Quantify the ES-FMG marker panels against their matched cNMF factors.

Run:  python Comparisons/ES_FMG_vs_cNMF_Quantification.py

Reads   ES_adata.h5ad and cNMF_Latent_Factors.txt (saved outputs, see workflow_paths.result).
Writes  Outputs/Figure_Panels/Metric_Terms_Per_Layer.png         the five terms for each layer, per test
        Outputs/Figure_Panels/Metric_Composite_Arithmetic.png    the arithmetic mean of the five terms, per test
        Outputs/Figure_Panels/Metric_Composite_Geometric.png     the geometric mean of the five terms, per test
        Outputs/Figure_Panels/Metric_Terms_Mean.png              each term averaged over the tests
        Outputs/Figure_Panels/Metric_Per_Layer_Composite.png     the means taken over the per-layer values
        Outputs/Metrics_Per_Test.csv                             the five terms and their means, per test
The means, null means and z scores of the two composites are printed and are in the titles of the two
composite panels.

The question: do the 12 ES-FMG genes of the composite expression panels capture the proximal / mid /
distal compartments, and the layers within them, better than the 12 cNMF factors nearest to them?

Nothing here uses a cell-type annotation. The regions come from the ES-FMG panels themselves
(see region_labels below) and the layer axis is geometric. METRICS.md defines the five terms.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from workflow_paths import data, result, out

import numpy as np
import pandas as pd
import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from scipy.spatial import cKDTree

### The gene sets of the composite expression panels. Each is three marker genes, one per tissue layer.
### The order within each panel is LOAD-BEARING: position 0 is the IEC slot (innermost),
# 1 is LP, 2 is serosa (outermost). The stratification term checks the layers really are
# stacked that way, so swapping two genes is a claim about anatomy, not a relabelling.
# The same sets as GENE_SETS in Mouse_Colon_Plotting.ipynb.
PANELS = {"All_Domains": ["Igsf9", "Clca3b", "Des"],
          "Proximal":    ["Cyp2c55", "Plet1", "Cckar"],
          "Mid":         ["Retnlb", "Mptx1", "Frzb"],
          "Distal":      ["Ly6g", "Gsdmc3", "Nr4a1"]}
### A three-layer wall has TWO interfaces, IEC|LP and LP|serosa. IEC and serosa are the ends
# of the stack and are not anatomically adjacent, so wherever they touch, the pair is crossing
# from one turn of the swiss roll into the next and the radial comparison is meaningless.
INTERFACES = [(0, 1), (1, 2)]
REGION_PANELS = ["Proximal", "Mid", "Distal"]

### A feature claims a spot at half of its own maximum - the band the panels actually show.
CLAIM_THRESHOLD = 0.5
### Immediate neighbours only, so a scored pair of spots really straddles a layer boundary.
NEIGHBOUR_RADIUS = 2.2
### A pair's ordering counts fully once a quarter of the smaller territory is in contact.
CONTACT_SATURATION = 0.25
N_NULL = 120
NULL_SEED = 0

# --------------------------------------------------------------------------- data
def load():
    with h5py.File(result("ES_adata.h5ad"), "r") as f:
        genes = np.array([g.decode() for g in f["var/_index"][:]])
        spatial = f["obsm/spatial_coordinates"][:].astype(float)
        smoothed = f["layers/Smoothed_Expression"][:]
    factors = pd.read_csv(result("cNMF_Latent_Factors.txt"),
                          sep="\t", index_col=0).values
    return genes, spatial, smoothed, factors

Gene_Names, Spatial, Smoothed, Factors = load()
N_Spots = Spatial.shape[0]

### Isotropic physical coordinates. Visium array rows sit sqrt(3) column-units apart, so a
# raw (col, row) plot is vertically squashed and every distance below would be wrong.
Position = np.column_stack([Spatial[:, 1], Spatial[:, 0] * np.sqrt(3)])
Roll_Centre = Position.mean(0)
### The across-wall direction. In a swiss roll the tube wall runs tangentially, so the
# radial direction from the centre of the roll is the direction that crosses the layers.
Across_Wall = (Position - Roll_Centre) / np.linalg.norm(Position - Roll_Centre, axis=1)[:, None]
_Tree = cKDTree(Position)


def normalise(values):
    """Each feature on its own scale: clip at its 99th percentile, divide by it."""
    Upper = np.percentile(values, 99)
    return np.clip(values, 0, Upper) / (Upper if Upper > 0 else 1.0)


def panel_matrix(panel):
    """The panel's three genes, and the three cNMF factors nearest to them."""
    Index = [int(np.where(Gene_Names == g)[0][0]) for g in PANELS[panel]]
    Genes = Smoothed[:, Index].astype(float)

    def centred_unit(M):
        M = M - M.mean(0, keepdims=True)
        return M / np.maximum(np.linalg.norm(M, axis=0, keepdims=True), 1e-12)

    ### Nearest by CORRELATION distance, matched per gene - the same rule the notebook uses.
    Matched = (1.0 - centred_unit(Genes).T @ centred_unit(Factors)).argmin(1)
    return Genes, Factors[:, Matched], Matched


# ------------------------------------------------------------------- the regions
def region_labels():
    """Proximal / mid / distal, defined by the ES-FMG panels themselves.

    A panel's score at a spot is the strongest of its three layer markers there; a spot takes
    the panel with the highest score, provided that score clears the claim threshold. There is
    no region annotation in the object.
    """
    Scores = np.column_stack([
        np.max(np.column_stack([normalise(Smoothed[:, int(np.where(Gene_Names == g)[0][0])].ravel())
                                for g in PANELS[p]]), axis=1) for p in REGION_PANELS])
    return np.where(Scores.max(1) >= CLAIM_THRESHOLD, Scores.argmax(1), -1)


Region = region_labels()


# ------------------------------------------------------------------- the metrics
def evenness(counts):
    """Perplexity of the shares, rescaled to [0, 1]. 1 = equal thirds, 0 = one takes all."""
    counts = np.asarray(counts, float)
    if counts.sum() <= 0:
        return 0.0
    p = counts / counts.sum()
    p = p[p > 0]
    return float(np.exp(-(p * np.log(p)).sum()) - 1) / 2.0


def interface_pair(band_index, winner, i, j):
    """Ordering and contact across one wall interface.

    Symmetric by construction: each adjacent spot pair is enumerated once, and the across-wall
    direction is taken at the pair's MIDPOINT, so nothing depends on which layer is called
    first. Directional by anatomy: layer i is inner and j is outer, so a correct stack gives a
    NEGATIVE mean sign, and a reversed stack scores 0 rather than scoring well for being
    consistently wrong.
    """
    A = band_index[winner[band_index] == i]
    B = band_index[winner[band_index] == j]
    if A.size == 0 or B.size == 0:
        return 0.0, 0.0, 0.0
    Neighbours = cKDTree(Position[A]).query_ball_tree(cKDTree(Position[B]), NEIGHBOUR_RADIUS)
    Signs, Touch_A, Touch_B = [], set(), set()
    for ia, Near in enumerate(Neighbours):
        if Near:
            Touch_A.add(ia)
        for ib in Near:
            Touch_B.add(ib)
            Direction = Across_Wall[A[ia]] + Across_Wall[B[ib]]
            Norm = np.linalg.norm(Direction)
            if Norm < 1e-9:
                continue
            d = np.dot(Position[A[ia]] - Position[B[ib]], Direction / Norm)
            if d != 0:
                Signs.append(np.sign(d))
    Contact = 0.5 * (len(Touch_A) / A.size + len(Touch_B) / B.size)
    if len(Signs) < 10:
        return 0.0, Contact, 0.0
    Mean_Sign = float(np.mean(Signs))
    Ordering = max(-Mean_Sign, 0.0)
    return Ordering * min(Contact / CONTACT_SATURATION, 1.0), Contact, Mean_Sign


def metrics(values, region_mask):
    """The five terms, all computed on the same spot set, identically for genes and factors."""
    Norm = np.column_stack([normalise(values[:, i]) for i in range(values.shape[1])])
    Inside = np.where(region_mask)[0]
    Above = Norm[Inside] >= CLAIM_THRESHOLD

    ### 1. coverage: how much of the region the panel lights up at all
    Coverage = Above.any(1).mean()
    ### 2. exclusive coverage: claimed by exactly one feature - penalises gaps AND pile-ups
    Exclusive = (Above.sum(1) == 1).mean()

    Winner = Norm.argmax(1)
    Band = region_mask & (Norm.max(1) >= CLAIM_THRESHOLD)
    Band_Index = np.where(Band)[0]
    Pair_Scores, Pair_Contacts = [], []
    for i, j in INTERFACES:
        Score, Contact, _ = interface_pair(Band_Index, Winner, i, j)
        Pair_Scores.append(Score)
        Pair_Contacts.append(Contact)

    return dict(coverage=Coverage,
                exclusive=Exclusive,
                stratification=float(np.mean(Pair_Scores)),
                contact=float(np.mean(Pair_Contacts)),
                balance=evenness([(Band & (Winner == i)).sum() for i in range(3)]))


def layer_metrics(values, region_mask):
    """The same five terms, resolved PER LAYER.

    The panel-level terms aggregate over the three layers, so a whole dead layer barely moves
    them: in Mid the matched factor F12 claims 0.3% of the region, yet the panel's coverage is
    still 0.484 because the other two carry it. Only `balance` reacts, and only as a summary.

    coverage_i       fraction of the region where feature i claims a spot
    exclusive_i      fraction where feature i claims and the features of its adjacent layers do not
    stratification_i mean of the two pair scores that involve i
    contact_i        mean of the two pair contacts that involve i
    balance_i        feature i's share of the band relative to a fair third, capped at 1,
                     so 1.0 means "took at least its third" on the same scale as the others
    """
    Norm = np.column_stack([normalise(values[:, i]) for i in range(values.shape[1])])
    Inside = np.where(region_mask)[0]
    Claims = Norm[Inside] >= CLAIM_THRESHOLD
    Winner = Norm.argmax(1)
    Band = region_mask & (Norm.max(1) >= CLAIM_THRESHOLD)
    Band_Index = np.where(Band)[0]

    Pair_Score, Pair_Contact = {}, {}
    for i, j in INTERFACES:
        Score, Contact, _ = interface_pair(Band_Index, Winner, i, j)
        Pair_Score[(i, j)] = Pair_Score[(j, i)] = Score
        Pair_Contact[(i, j)] = Pair_Contact[(j, i)] = Contact

    Shares = [(Band & (Winner == i)).sum() / max(Band.sum(), 1) for i in range(3)]
    ### IEC and serosa each sit on ONE interface; LP sits on both.
    Others = lambda i: [k for (a, b) in INTERFACES for k in (a, b)
                        if i in (a, b) and k != i]
    return {
        "coverage": [float(Claims[:, i].mean()) for i in range(3)],
        "exclusive": [float((Claims[:, i] & ~Claims[:, Others(i)].any(1)).mean())
                      for i in range(3)],
        "stratification": [float(np.mean([Pair_Score[(i, k)] for k in Others(i)]))
                           for i in range(3)],
        "contact": [float(np.mean([Pair_Contact[(i, k)] for k in Others(i)]))
                    for i in range(3)],
        "balance": [float(min(3.0 * Shares[i], 1.0)) for i in range(3)],
        "share": [float(x) for x in Shares]}


TERMS = ["coverage", "exclusive", "stratification", "contact", "balance"]
### Six tests: each region panel inside its own region, plus All_Domains inside EACH region.
# All_Domains is composited per region and only then averaged - averaging the terms first lets
# a working region cover for a failed one.
TESTS = [(p, p) for p in REGION_PANELS] + [("All_Domains", r) for r in REGION_PANELS]


def arithmetic(v):
    return float(np.mean(v))


def geometric(v):
    v = np.asarray(v, float)
    return 0.0 if (v <= 0).any() else float(np.exp(np.mean(np.log(v))))


def run():
    Rows = []
    for Panel, In_Region in TESTS:
        Genes, Matched, Which = panel_matrix(Panel)
        Mask = Region == REGION_PANELS.index(In_Region)
        Rows.append(dict(panel=Panel, region=In_Region, matched=Which,
                         genes=metrics(Genes, Mask), factors=metrics(Matched, Mask),
                         genes_layer=layer_metrics(Genes, Mask),
                         factors_layer=layer_metrics(Matched, Mask)))
    return Rows


def nulls():
    """Random triples put through exactly the same six tests, scored both ways."""
    rng = np.random.default_rng(NULL_SEED)
    Detected = (Smoothed > 0).mean(0)
    Candidates = np.where((Detected > 0.3) & (Detected < 0.95))[0]
    Out = {}
    for kind in ("genes", "factors"):
        Arithmetic, Geometric = [], []
        for _ in range(N_NULL):
            A, Gm = [], []
            for _, In_Region in TESTS:
                V = (Smoothed[:, rng.choice(Candidates, 3, replace=False)].astype(float)
                     if kind == "genes" else
                     Factors[:, rng.choice(Factors.shape[1], 3, replace=False)])
                Terms = [metrics(V, Region == REGION_PANELS.index(In_Region))[t] for t in TERMS]
                A.append(arithmetic(Terms))
                Gm.append(geometric(Terms))
            Arithmetic.append(np.mean(A))
            Geometric.append(np.mean(Gm))
        Out[kind] = {"arithmetic": np.array(Arithmetic), "geometric": np.array(Geometric)}
    return Out


# ------------------------------------------------------------------------ figure
GENE_COLOUR, FACTOR_COLOUR = "#1f77b4", "#d62728"
### The three layers keep the colours they have in the composite expression panels
# (POPULATION_COLOURS in Mouse_Colon_Plotting.ipynb), so a bar can be read straight off a figure.
LAYER_COLOURS = ["tab:cyan", "tab:pink", "tab:olive"]
### Named by their position in GENE_SETS, which is the ordering the panels were
# built with. Verified against the measured inward->outward stack on Mid
# (Retnlb -> Mptx1 -> Frzb); not re-derived for every panel.
LAYER_NAMES = ["IEC", "LP", "serosa"]


def _bar_handles():
    """Plain colour keys for the genes/factors bars used in rows 2."""
    return ([mpatches.Patch(facecolor=GENE_COLOUR),
             mpatches.Patch(facecolor=FACTOR_COLOUR)],
            ["ES-FMG genes", "matched cNMF factors"])
### Short enough that a 45-degree tick label cannot reach its neighbour's column.
TERM_LABELS = ["coverage", "exclusive", "stratif.", "contact", "balance"]


def _bars(ax, genes, factors, label_size):
    """Grouped bars with upright value labels.

    The two labels of a pair sit 0.4 data-units apart, which at this panel width is about
    0.23 in - the same as the width of "0.64" set horizontally. Laid flat they touch by
    construction, and staggering them vertically only moves the collision onto the neighbouring
    category. Rotated upright, a label's horizontal extent is its font HEIGHT (~0.1 in), so the
    collision cannot occur at any value. _assert_no_overlaps() checks this at render time.
    """
    x = np.arange(len(genes))
    ax.bar(x - 0.20, genes, 0.38, color=GENE_COLOUR, label="ES-FMG genes")
    ax.bar(x + 0.20, factors, 0.38, color=FACTOR_COLOUR, label="matched cNMF factors")
    for j in range(len(genes)):
        for offset, value in ((-0.20, genes[j]), (0.20, factors[j])):
            ax.text(j + offset, value + 0.022, "%.2f" % value, ha="center", va="bottom",
                    rotation=90, fontsize=label_size)
    ax.set_xticks(x)
    return x


def _assert_no_overlaps(fig):
    """Fail the render rather than ship a figure with text on text.

    Compares every drawn text against every other in display space. Titles and tick labels of
    DIFFERENT axes are compared too, because 45-degree tick labels can reach into the panel
    next door.
    """
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    Boxes = []
    for ax in fig.axes:
        Items = list(ax.texts) + list(ax.get_xticklabels()) + list(ax.get_yticklabels())
        Items += [ax.title, ax.xaxis.label, ax.yaxis.label]
        for t in Items:
            if not (t.get_text().strip() and t.get_visible()):
                continue
            Boxes.append((t.get_text(), t.get_window_extent(renderer)))
    ### Legends and the suptitle are not inside ax.texts, so the loop above cannot see them.
    # Both kinds are checked: a figure legend can land on panel titles, and an axes legend
    # (ax.legend) sits over the plotting area where the value labels are.
    for legend in fig.legends:
        Boxes.append(("<figure legend>", legend.get_window_extent(renderer)))
    for ax in fig.axes:
        if ax.get_legend() is not None:
            Boxes.append(("<axes legend>", ax.get_legend().get_window_extent(renderer)))
    if fig._suptitle is not None and fig._suptitle.get_text().strip():
        Boxes.append((fig._suptitle.get_text(), fig._suptitle.get_window_extent(renderer)))
    Bad = []
    for i in range(len(Boxes)):
        for j in range(i + 1, len(Boxes)):
            if Boxes[i][1].overlaps(Boxes[j][1]):
                Bad.append("%r / %r" % (Boxes[i][0][:22], Boxes[j][0][:22]))
    assert not Bad, "overlapping text: " + "; ".join(Bad[:12]) + (
        " (+%d more)" % (len(Bad) - 12) if len(Bad) > 12 else "")
    return len(Boxes)


def _assert_text_clear_of_bars(fig):
    """No label may sit on a bar.

    The text-against-text check is blind to this: a value label overlapping the bar of the
    neighbouring category, or a legend sitting on top of the bars, is text against a PATCH.
    Bars a label is allowed to touch are its own: a value label is drawn just above its bar,
    so the bar directly beneath it is excluded by x overlap at the label's own centre.
    """
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    Bad = []
    for ax in fig.axes:
        Bars = [p for p in ax.patches if p.get_width() > 0 and p.get_height() > 0]
        Items = [(t.get_text(), t.get_window_extent(renderer)) for t in ax.texts
                 if t.get_text().strip() and t.get_visible()]
        if ax.get_legend() is not None:
            Items.append(("<axes legend>", ax.get_legend().get_window_extent(renderer)))
        for label, tb in Items:
            for bar in Bars:
                bb = bar.get_window_extent(renderer)
                if not tb.overlaps(bb):
                    continue
                ### its own bar sits directly below the label and shares its centre
                own = bb.x0 - 1 <= (tb.x0 + tb.x1) / 2 <= bb.x1 + 1 and tb.y0 >= bb.y1 - 2
                if not own:
                    Bad.append(repr(label[:18]))
    assert not Bad, "text sitting on a bar: " + ", ".join(sorted(set(Bad))[:12])


def _assert_labels_clear_other_axes(fig):
    """A tick label of one panel must not land inside a neighbouring panel.

    _assert_no_overlaps compares text against text, so it does not see this case.
    """
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    Bad = []
    for ax in fig.axes:
        Box = ax.get_window_extent(renderer)
        for other in fig.axes:
            if other is ax:
                continue
            for t in list(other.get_yticklabels()) + list(other.get_xticklabels()) + [
                    other.yaxis.label, other.xaxis.label]:
                if not (t.get_text().strip() and t.get_visible()):
                    continue
                if t.get_window_extent(renderer).overlaps(Box):
                    Bad.append(repr(t.get_text()[:18]))
    assert not Bad, "labels landing inside a neighbouring panel: " + ", ".join(sorted(set(Bad))[:10])


def _tidy(ax):
    """House style: light y grid behind the bars, no top or right spine."""
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, color="0.88", lw=0.7)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def _layer_panel(ax, genes_layer, factors_layer, ylim=1.05):
    """One test: 5 terms x 3 layers, gene solid and matched factor hatched, coloured by layer."""
    for m, term in enumerate(TERMS):
        for k in range(3):
            x = m * 3.9 + k
            ax.bar(x - 0.21, genes_layer[term][k], 0.40, color=LAYER_COLOURS[k],
                   edgecolor="black", linewidth=0.4)
            ax.bar(x + 0.21, factors_layer[term][k], 0.40, color=LAYER_COLOURS[k],
                   edgecolor="black", linewidth=0.4, hatch="////")
    ax.set_xticks([m * 3.9 + 1 for m in range(5)])
    ax.set_xticklabels(TERM_LABELS, fontsize=9.5)
    ax.set_xlim(-1.1, 4 * 3.9 + 3.1)
    ax.set_ylim(0, ylim)
    for m in range(1, 5):
        ax.axvline(m * 3.9 - 1.45, color="0.88", lw=0.7, zorder=0)
    _tidy(ax)


def _save(fig, name):
    print("   %-28s text objects checked: %d" % (name, _assert_no_overlaps(fig)))
    _assert_labels_clear_other_axes(fig)
    _assert_text_clear_of_bars(fig)
    fig.savefig(out("Figure_Panels", name), dpi=205)
    plt.close(fig)


def figure(rows, null):
    """Four files: the per-layer terms on two rows, then each composite panel on its own."""
    Labels = ["%s\nin %s" % (r["panel"], r["region"]) for r in rows]
    GA = [arithmetic([r["genes"][t] for t in TERMS]) for r in rows]
    FA = [arithmetic([r["factors"][t] for t in TERMS]) for r in rows]
    GG = [geometric([r["genes"][t] for t in TERMS]) for r in rows]
    FG = [geometric([r["factors"][t] for t in TERMS]) for r in rows]

    # ------------------------------------------------------------------- terms per layer
    fig, axes = plt.subplots(2, 3, figsize=(16.5, 8.6), sharey=True)
    for i, r in enumerate(rows):
        ax = axes[i // 3][i % 3]
        _layer_panel(ax, r["genes_layer"], r["factors_layer"])
        ax.set_title("%s  in  %s" % (r["panel"], r["region"]), fontsize=12, pad=8)
        if i % 3 == 0:
            ax.set_ylabel("term value, per layer", fontsize=11)
    Layers = [mpatches.Patch(facecolor=c, edgecolor="black", linewidth=0.4, label=n)
              for c, n in zip(LAYER_COLOURS, LAYER_NAMES)]
    Fill = [mpatches.Patch(facecolor="0.80", edgecolor="black", linewidth=0.4,
                           label="ES-FMG gene"),
            mpatches.Patch(facecolor="0.80", edgecolor="black", linewidth=0.4, hatch="////",
                           label="matched cNMF factor")]
    fig.legend(handles=Layers + Fill, loc="upper center", bbox_to_anchor=(0.5, 0.975),
               ncol=5, fontsize=11, frameon=False)
    fig.suptitle("Each term resolved per layer   -   band-restricted (claim >= %.2f), "
                 "layers ordered %s (inner) to %s (outer)"
                 % (CLAIM_THRESHOLD, LAYER_NAMES[0], LAYER_NAMES[-1]),
                 fontsize=13.5, y=0.998)
    fig.subplots_adjust(left=0.055, right=0.99, top=0.855, bottom=0.07,
                        hspace=0.34, wspace=0.09)
    _save(fig, "Metric_Terms_Per_Layer.png")

    # ------------------------------------------------------------------ the two composites
    def z(obs, draws):
        return (obs - draws.mean()) / max(draws.std(), 1e-9)

    for name, G, F, key, head, note in (
            ("Metric_Composite_Geometric.png", GG, FG, "geometric", "Geometric mean",
             "fail any one term and the whole panel scores zero"),
            ("Metric_Composite_Arithmetic.png", GA, FA, "arithmetic", "Arithmetic mean",
             "a weak term can be offset by a strong one")):
        NG, NF = null["genes"][key], null["factors"][key]
        fig, ax = plt.subplots(figsize=(8.2, 5.6))
        _bars(ax, G, F, 10)
        ax.set_xticklabels(Labels, fontsize=10)
        ax.set_ylim(0, 0.98)
        ax.set_ylabel("composite (%s)" % key, fontsize=11.5)
        _tidy(ax)
        ### Below the axes, not inside: an axes legend would sit where the tallest value
        # labels are.
        Handles, Names = ax.get_legend_handles_labels()
        fig.legend(Handles, Names, loc="lower center", bbox_to_anchor=(0.55, 0.0),
                   ncol=2, fontsize=10.5, frameon=False)
        ax.set_title("%s of the five terms, per test\n"
                     "%.3f vs %.3f  (%.2fx)    null %.3f / %.3f    z = %+.1f / %+.1f\n%s"
                     % (head, np.mean(G), np.mean(F), np.mean(G) / max(np.mean(F), 1e-9),
                        NG.mean(), NF.mean(), z(np.mean(G), NG), z(np.mean(F), NF), note),
                     fontsize=11.5)
        fig.subplots_adjust(left=0.11, right=0.985, top=0.82, bottom=0.24)
        _save(fig, name)

    # ------------------------------------------------------- terms averaged over the tests
    fig, ax = plt.subplots(figsize=(8.2, 5.6))
    G = [np.mean([r["genes"][t] for r in rows]) for t in TERMS]
    F = [np.mean([r["factors"][t] for r in rows]) for t in TERMS]
    _bars(ax, G, F, 10)
    ax.set_xticklabels(TERM_LABELS, fontsize=11)
    ax.set_ylim(0, 1.14)
    ax.set_ylabel("term value", fontsize=11.5)
    _tidy(ax)
    Handles, Names = ax.get_legend_handles_labels()
    fig.legend(Handles, Names, loc="lower center", bbox_to_anchor=(0.55, 0.0),
               ncol=2, fontsize=10.5, frameon=False)
    ax.set_title("Each panel-level term, averaged over the 6 tests\n"
                 "%d of 5 favour the genes    (per-layer detail in Metric_Terms_Per_Layer.png)"
                 % sum(1 for j in range(5) if G[j] > F[j]), fontsize=11.5)
    fig.subplots_adjust(left=0.11, right=0.985, top=0.86, bottom=0.20)
    _save(fig, "Metric_Terms_Mean.png")
    return GA, FA, GG, FG


# ------------------------------------- per-layer compositing (Metric_Per_Layer_Composite.png)
N_NULL_LAYER = 50


def flatten_layers(layer_dict):
    """The 15 per-layer values of one panel, ordered term-major."""
    return [layer_dict[t][k] for t in TERMS for k in range(3)]


def nulls_per_layer():
    """Random triples scored the same way, composited over their 15 per-layer values."""
    rng = np.random.default_rng(NULL_SEED)
    Detected = (Smoothed > 0).mean(0)
    Candidates = np.where((Detected > 0.3) & (Detected < 0.95))[0]
    Out = {}
    for kind in ("genes", "factors"):
        Arithmetic, Geometric = [], []
        for _ in range(N_NULL_LAYER):
            A, Gm = [], []
            for _, In_Region in TESTS:
                V = (Smoothed[:, rng.choice(Candidates, 3, replace=False)].astype(float)
                     if kind == "genes" else
                     Factors[:, rng.choice(Factors.shape[1], 3, replace=False)])
                Flat = flatten_layers(layer_metrics(V, Region == REGION_PANELS.index(In_Region)))
                A.append(arithmetic(Flat))
                Gm.append(geometric(Flat))
            Arithmetic.append(np.mean(A))
            Geometric.append(np.mean(Gm))
        Out[kind] = {"arithmetic": np.array(Arithmetic), "geometric": np.array(Geometric)}
    return Out


def figure_per_layer(rows, null_layer):
    """Metric_Per_Layer_Composite.png: the separated per-layer scores drive the means.

    Unlike the two composite panels, the composites here are taken over all 15 per-layer values rather than
    the 5 panel-level ones. A feature that fails to capture one of the three layers therefore
    collapses its own panel's geometric score, which is the behaviour the claim actually wants:
    a marker set that misses the serosa has not captured the compartment, however well its
    other two layers do.
    """
    Labels = ["%s\nin %s" % (r["panel"], r["region"]) for r in rows]
    GG = [geometric(flatten_layers(r["genes_layer"])) for r in rows]
    FG = [geometric(flatten_layers(r["factors_layer"])) for r in rows]
    GA = [arithmetic(flatten_layers(r["genes_layer"])) for r in rows]
    FA = [arithmetic(flatten_layers(r["factors_layer"])) for r in rows]

    fig = plt.figure(figsize=(20.0, 9.8))
    outer = fig.add_gridspec(2, 1, hspace=0.46, left=0.045, right=0.995,
                             top=0.845, bottom=0.075)
    row_term = outer[0].subgridspec(1, 6, wspace=0.09)
    row_comp = outer[1].subgridspec(1, 3, wspace=0.26)

    def layer_panel(ax, genes_layer, factors_layer, ylim):
        for m, term in enumerate(TERMS):
            for k in range(3):
                x = m * 3.9 + k
                ax.bar(x - 0.21, genes_layer[term][k], 0.40, color=LAYER_COLOURS[k],
                       edgecolor="black", linewidth=0.4)
                ax.bar(x + 0.21, factors_layer[term][k], 0.40, color=LAYER_COLOURS[k],
                       edgecolor="black", linewidth=0.4, hatch="////")
        ax.set_xticks([m * 3.9 + 1 for m in range(5)])
        ax.set_xticklabels(TERM_LABELS, fontsize=8.5, rotation=45, ha="right")
        ax.set_xlim(-1.0, 4 * 3.9 + 3.0)
        ax.set_ylim(0, ylim)
        for m in range(1, 5):
            ax.axvline(m * 3.9 - 1.45, color="0.85", lw=0.7, zorder=0)

    Top = None
    for i, r in enumerate(rows):
        ax = fig.add_subplot(row_term[0, i], sharey=Top)
        Top = Top if Top is not None else ax
        layer_panel(ax, r["genes_layer"], r["factors_layer"], 1.06)
        ax.set_title("%s\nin %s" % (r["panel"], r["region"]), fontsize=11)
        if i == 0:
            ax.set_ylabel("term value, per layer", fontsize=10.5)
        else:
            ax.tick_params(labelleft=False)

    def z(obs, draws):
        return (obs - draws.mean()) / max(draws.std(), 1e-9)

    for slot, G, F, label, name in (
            (row_comp[0, 0], GG, FG, "composite (geometric)", "geometric"),
            (row_comp[0, 1], GA, FA, "composite (arithmetic)", "arithmetic")):
        NG, NF = null_layer["genes"][name], null_layer["factors"][name]
        ax = fig.add_subplot(slot)
        _bars(ax, G, F, 7.8)
        ax.set_xticklabels(Labels, fontsize=7.8)
        ax.set_ylim(0, 0.78)
        ax.set_ylabel(label, fontsize=10.5)
        Head = "GEOMETRIC" if name == "geometric" else "arithmetic"
        Fails = sum(1 for v in F if v <= 0)
        ax.set_title("%s mean over the 15 PER-LAYER values    %.3f vs %.3f   (%.2fx)\n"
                     "%s" % (Head, np.mean(G), np.mean(F),
                             np.mean(G) / max(np.mean(F), 1e-9),
                             ("factors fail a layer outright in %d of 6 tests" % Fails)
                             if name == "geometric" else
                             "null %.3f / %.3f    z = %+.1f / %+.1f"
                             % (NG.mean(), NF.mean(), z(np.mean(G), NG), z(np.mean(F), NF))),
                     fontsize=10)

    ax = fig.add_subplot(row_comp[0, 2])
    Mean_G = {t: [float(np.mean([r["genes_layer"][t][k] for r in rows])) for k in range(3)]
              for t in TERMS}
    Mean_F = {t: [float(np.mean([r["factors_layer"][t][k] for r in rows])) for k in range(3)]
              for t in TERMS}
    layer_panel(ax, Mean_G, Mean_F, 0.98)
    ax.set_ylabel("term value, per layer", fontsize=10.5)
    Wins = sum(1 for t in TERMS for k in range(3) if Mean_G[t][k] > Mean_F[t][k])
    ax.set_title("Each term and layer, averaged over the 6 tests\n"
                 "%d of 15 favour the genes" % Wins, fontsize=10)

    Layers = [mpatches.Patch(facecolor=c, edgecolor="black", linewidth=0.4, label=n)
              for c, n in zip(LAYER_COLOURS, LAYER_NAMES)]
    fig.legend(handles=Layers, loc="upper left", bbox_to_anchor=(0.045, 0.975), ncol=3,
               fontsize=10, frameon=False,
               title="bar colour = layer, as in the composite expression panels",
               title_fontsize=9.5)
    Solid = mpatches.Patch(facecolor="0.80", edgecolor="black", linewidth=0.4)
    Hatch = mpatches.Patch(facecolor="0.80", edgecolor="black", linewidth=0.4, hatch="////")
    Handles, Names = _bar_handles()
    fig.legend(handles=[Solid, Hatch] + Handles,
               labels=["ES-FMG gene", "matched cNMF factor"] + Names,
               loc="upper right", bbox_to_anchor=(0.995, 0.975), ncol=2, fontsize=10,
               frameon=False, title="layer panels          composite panels", title_fontsize=9.5)
    fig.suptitle("Per-layer scores drive the means   -   a feature that misses a layer "
                 "collapses its own panel", fontsize=13.5, x=0.045, ha="left", y=0.995)
    print("   text objects checked for overlap:", _assert_no_overlaps(fig))
    _assert_labels_clear_other_axes(fig)
    _assert_text_clear_of_bars(fig)
    fig.savefig(out("Figure_Panels", "Metric_Per_Layer_Composite.png"), dpi=205)
    plt.close(fig)
    return GG, FG, GA, FA


if __name__ == "__main__":
    print("regions from the ES-FMG panels:",
          {r: int((Region == i).sum()) for i, r in enumerate(REGION_PANELS)},
          "unassigned", int((Region < 0).sum()))
    Rows = run()
    Null = nulls()
    GA, FA, GG, FG = figure(Rows, Null)

    Table = []
    for r, ga, fa, gg, fg in zip(Rows, GA, FA, GG, FG):
        for side, comp_a, comp_g in (("genes", ga, gg), ("factors", fa, fg)):
            Row = {"panel": r["panel"], "region": r["region"], "side": side}
            Row.update({t: round(r[side][t], 4) for t in TERMS})
            Row["arithmetic"] = round(comp_a, 4)
            Row["geometric"] = round(comp_g, 4)
            if side == "factors":
                Row["matched_factors"] = " ".join("F%d" % (c + 1) for c in r["matched"])
            Table.append(Row)
    Frame = pd.DataFrame(Table)
    Frame.to_csv(out("Metrics_Per_Test.csv"), index=False)
    print(Frame.to_string(index=False))
    for name, G, F in (("geometric (primary)", GG, FG), ("arithmetic", GA, FA)):
        key = "geometric" if name.startswith("geometric") else "arithmetic"
        NG, NF = Null["genes"][key], Null["factors"][key]
        print("\n%-20s genes %.3f  factors %.3f  (%.2fx)"
              % (name, np.mean(G), np.mean(F), np.mean(G) / max(np.mean(F), 1e-9)))
        print("%-20s null  genes %.3f +/- %.3f  factors %.3f +/- %.3f   z = %+.1f / %+.1f"
              % ("", NG.mean(), NG.std(), NF.mean(), NF.std(),
                 (np.mean(G) - NG.mean()) / NG.std(), (np.mean(F) - NF.mean()) / NF.std()))
    Null_Layer = nulls_per_layer()
    LGG, LFG, LGA, LFA = figure_per_layer(Rows, Null_Layer)
    print("\nper-layer compositing")
    print("  geometric   genes %.3f  factors %.3f   factors fail a layer in %d of 6 tests"
          % (np.mean(LGG), np.mean(LFG), sum(1 for v in LFG if v <= 0)))
    print("  arithmetic  genes %.3f  factors %.3f" % (np.mean(LGA), np.mean(LFA)))
    print("  per test    genes   %s" % [round(v, 3) for v in LGG])
    print("              factors %s" % [round(v, 3) for v in LFG])
    print("\nwrote five panels to",
          os.path.dirname(out("Figure_Panels", "Metric_Per_Layer_Composite.png")))

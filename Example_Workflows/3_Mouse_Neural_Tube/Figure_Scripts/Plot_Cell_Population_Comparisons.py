"""ES-FMG's marker genes against each comparator's matched groups.

    spatial_progenitor_final.png    progenitor domains (one image, five sub-panels)
    spatial_neuron_final.png        neuron domains
    neurogenesis_final.png          neurogenesis
    temporal_progenitor_final.png   drawn the same way, not a published panel
    temporal_neuron_final.png       drawn the same way, not a published panel

The cell-level inputs come from the ESFS workflow (ES_UMAP_Embedding.npy and the
Smoothed_Expression layer of ES_adata.h5ad). The MRtree, CHOIR and Hotspot results come from
the comparator runs (Comparisons/Step*.py and Step*.R) and are read from the Comparators/
sub-folder of the saved results.

ES-FMG's user-facing output is a set of candidate marker genes, so its column shows the
EXPRESSION of those genes -- that is what a user running ES-FMG obtains. The comparators return
cell groups or modules, so their columns show the group each one offers for the same gene,
selected by highest cosine to that gene's expression.

The ES-FMG column is therefore also the reference the others are judged against. That is stated
rather than hidden: the question is directional -- given structure that one method found and
that is independently recognisable (most of these are canonical neural tube determinants), would
the alternatives have surfaced the same structure? It does not ask the converse.

Each cell takes the colour of whichever panel gene it ranks highest in, shaded black-to-colour
by level. For binary groups, membership decides which genes are eligible and the gene's own
expression percentile decides which eligible gene claims the cell.

  * All genes are ES-FMG selections except Sox2 in the neurogenesis panel, which is the
    reference gene.
  * The progenitor panels subset on Radley_cell_class. Crest and Schwann cell precursors are
    genuinely Sox2-positive, so no Sox2 threshold excludes them; the class does, and it also
    drops the transitioning cells.
  * MRtree's level is read from mrtree_chosen_level.txt, which its own stability analysis wrote.

The numbers the text quotes for these panels are written out as tables and checked against the
quoted values at the end of the script.

Output: Outputs/Figure_Panels/Cell_Population_Comparisons/<panel>_final.png
        Outputs/match_quality.csv, match_summary.csv, match_collapses.csv, dv_ordering.csv
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from workflow_paths import data, result, out
import numpy as np, pandas as pd, h5py
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import plotly.express as px
from matplotlib.colors import to_rgba, LinearSegmentedColormap, Normalize
from matplotlib.cm import ScalarMappable
import math

### sub-folder of the saved results that holds the MRtree, CHOIR and Hotspot results
BENCH = "Comparators"
### index 6 was '#750D86', a dark purple that is near-invisible here: the colours interpolate
### from black by expression on a black background, so a low-luminance hue reads as absent rather
### than low. Replaced with a muted cyan -- bright enough to stay visible across its range, but
### desaturated so it does not dominate the warmer colours the way a pure cyan does.
DARK24 = ['#2E91E5', '#E15F99', '#1CA71C', '#FB0D0D', '#DA16FF', '#B68100', '#4FC3C7',
          '#EB663B', '#511CFB', '#00A08B', '#FB00D1', '#FC0080']
### the full Dark24 cycle Mouse_Neural_Tube_Plotting.ipynb uses, minus '#222A2A' exactly as that
### notebook removes it, so a Delile domain here takes the colour it has in the embedding panels
DARK24_FULL = [c for c in px.colors.qualitative.Dark24 if c != '#222A2A']
TEMPORAL = ["#0A5CF5", "#1CA71C", "#FB0D0D", "#B68100"]
DISCRETE = ["#4B0082", "#2E91E5", "#00A08B", "#B5BD00", "#FB9F3A", "#E4001B"]
ZOOM_PCT = 1.0
TIME_KEY_MARGIN = 0.045   # white space Timepoints.png leaves between its key and the spines
PROGENITOR_CLASS = "Neural Progenitor Cells"
PANEL_H = 3.9           # figure height
MATCH_SUFFIX = " - closest ES-FMG match"

### Colourbar geometry, measured off Spatial_Markers.png and expressed, as that figure does, in
### fractions of the SCATTER PANEL rather than of the strip they sit in -- otherwise the bars
### change shape with the number of columns. Measured there: bars 28px wide in a 1745px panel
### (0.02 less the outline), column pitch 244px (0.140 = 0.02 + 0.12), bar height 0.197 and
### vertical gap 0.06 of the panel height.
CBAR_PER_COL = 4
BAR_W, BAR_H, V_GAP, H_PITCH = 0.02, 0.20, 0.06, 0.14
### room right of the last bar for its rotated name and 0.00/1.00 ticks, 0.09 in that panel. The
### strip is sized to contain exactly the bars plus this.
LABEL_W = 0.095

PANELS = {
    "spatial_progenitor": dict(genes=["Foxa2", "Pdlim1", "Nkx6-2", "Dbx1", "Zic5", "Fst",
                                      "Nkx6-1", "Slc25a48", "Gsx1", "Lmx1a"], colours=DARK24,
                               progenitors=True, zoom=True, size=3.4, delile=True),
    "spatial_neuron": dict(genes=["Slit3", "Shox2", "Gata3", "Sim1", "En1", "Irx1", "Evx1os",
                                  "Otp", "Barhl2", "Bhlhe23", "Skor1", "Lmx1b"], colours=DARK24,
                           progenitors=False, zoom=False, size=0.7),
    "temporal_progenitor": dict(genes=["Ccnd2", "BC049730", "Npas3", "Hopx"],
                                colours=TEMPORAL, progenitors=True, zoom=True, size=1.7),
    "temporal_neuron": dict(genes=["D930028M14Rik", "Cnmd", "Zfhx3", "Gm17750"],
                            colours=TEMPORAL, progenitors=False, zoom=False, size=0.7),
    "neurogenesis": dict(genes=["Tfdp2", "Gadd45g", "Sstr2", "St18", "Cntn2", "Ina", "Sox2"],
                         colours=DARK24, progenitors=False, zoom=False, size=0.7),
}


def level_masks(CSV, Level, Order):
    L = pd.read_csv(result(BENCH, CSV), index_col=0); L.index = L.index.astype(str); L = L.loc[Order]
    V = L[Level].astype(str).values
    K = [k for k in pd.unique(V) if (V == k).sum() >= 10]
    return np.vstack([(V == k) for k in K]).T.astype(np.float32), K


### ---------------------------------------------------------------- match quality measurement
###
### The figure's claim is comparative -- "the alternatives do not offer this population" -- so
### the numbers behind that claim are recorded here rather than being read off the render. They
### are taken FROM THE MATCHING LOOP ITSELF, not recomputed afterwards, so a quoted cosine is
### by construction the one that chose the group that was drawn.
###
### The one asymmetry that must not be flattened: MRtree and CHOIR return BINARY cluster
### membership, Hotspot returns a CONTINUOUS module score. Thresholding a module at >0 puts
### almost every cell in it, which silently turns "coverage" into 100% and makes any domain
### composition meaningless. Cell sets derived from Hotspot therefore use the top decile of the
### module score, which is comparable in size to a cluster; coverage, which has no meaningful
### continuous analogue, is reported for the binary methods only.
BINARY = {"MRtree": True, "CHOIR": True, "Hotspot": False}
HOT_PCT = 90                      # percentile defining a Hotspot module's cell set
DOM_MIN_FRAC = 0.10               # share of a cell set a domain needs to count towards its span
TP_MIN_FRAC = 0.10                # the same, for embryonic time points
MATCH = []                        # one row per (panel, method, gene), filled in the panel loop
### Dorsal -> ventral, from the literature, for the seven progenitor-panel genes with an
### established domain. Fst (a BMP antagonist, not a domain determinant), Pdlim1 and Slc25a48
### have no assignment and are excluded from the ordering test rather than guessed at.
DV_CANONICAL = ["Lmx1a", "Zic5", "Gsx1", "Dbx1", "Nkx6-2", "Nkx6-1", "Foxa2"]


def cells_of(V, J, MName):
    """The cell set a method offers for one matched group, comparably across methods."""
    if BINARY[MName]:
        return V[:, J] > 0
    return V[:, J] >= np.percentile(V[:, J], HOT_PCT)


def dominant(Mask):
    """The Radley interneuron domain holding the largest share of a cell set, over the
    labelled cells only -- 'N/A' marks progenitors and Non-CNS, which are not a domain."""
    D = Domains[Mask & Labelled]
    if not len(D):
        return "-"
    Lab, Cnt = np.unique(D, return_counts=True)
    return str(Lab[int(np.argmax(Cnt))])


def purity(Mask):
    """Share of a cell set's labelled cells that sit in its dominant domain."""
    D = Domains[Mask & Labelled]
    if not len(D):
        return float("nan")
    return float(np.unique(D, return_counts=True)[1].max() / len(D))


def n_domains(Mask):
    """Domains holding at least DOM_MIN_FRAC of a cell set: how many domains it spans, which
    is what separates a signature running ACROSS the spatial axis from one confined to it."""
    D = Domains[Mask & Labelled]
    if not len(D):
        return 0
    return int((np.unique(D, return_counts=True)[1] / len(D) >= DOM_MIN_FRAC).sum())


def n_timepoints(Mask):
    """Embryonic time points holding at least TP_MIN_FRAC of a cell set."""
    T = Timepoint[Mask]
    if not len(T):
        return 0
    return int((np.unique(T, return_counts=True)[1] / len(T) >= TP_MIN_FRAC).sum())


def spearman_exact(x, y):
    """Rank correlation with an EXACT permutation p-value. n is 7 here, so all 5040
    orderings are enumerated -- no scipy dependency and no normal approximation at n=7."""
    import itertools
    rx = np.argsort(np.argsort(x)).astype(float)
    ry = np.argsort(np.argsort(y)).astype(float)
    def rho(a, b):
        a = a - a.mean(); b = b - b.mean()
        return float(a @ b / np.sqrt((a @ a) * (b @ b)))
    r = rho(rx, ry)
    perm = [rho(np.array(p, float), ry) for p in itertools.permutations(rx)]
    return r, float(np.mean(np.abs(np.array(perm)) >= abs(r) - 1e-12))


Obs = pd.read_csv(result(BENCH, "shared_obs.csv"), index_col=0); Order = Obs.index.astype(str)
U = np.load(result("ES_UMAP_Embedding.npy"))
with h5py.File(result("ES_adata.h5ad"), "r", locking=False) as H:
    Var = np.array([x.decode() if isinstance(x, bytes) else x
                    for x in H["var"][H["var"].attrs.get("_index", "_index")][:]])
    GI = {g: i for i, g in enumerate(Var)}
    Need = sorted({g for c in PANELS.values() for g in c["genes"]})
    Cache = {g: np.asarray(H["layers"]["Smoothed_Expression"][:, GI[g]]).ravel().astype(float)
             for g in Need if g in GI}
Progenitors = np.asarray(Obs["Radley_cell_class"]).astype(str) == PROGENITOR_CLASS
print(f"{int(Progenitors.sum())} cells in '{PROGENITOR_CLASS}' of {len(Obs)}", flush=True)

### MRtree's level comes from its own stability analysis: the finest whose AMRI is within 0.03
### of the maximum.
K = int(open(result(BENCH, "mrtree_chosen_level.txt")).read().strip())
print(f"MRtree level K{K} (stability-selected)", flush=True)

### Comparators only -- ES-FMG is represented by its genes, not by its groups.
Hot = np.load(result(BENCH, "hotspot_module_scores.npy")).astype(np.float32)
Choir = pd.read_csv(result(BENCH, "choir_labels.csv"), index_col=0)
Choir.index = Choir.index.astype(str); Choir = Choir.loc[Order]
CCol = [c for c in Choir.columns if "CHOIR" in c][0]
CV = Choir[CCol].astype(str).values
CKeys = [k for k in pd.unique(CV) if (CV == k).sum() >= 10]
MRMask, MRKeys = level_masks("mrtree_labels.csv", f"K{K}", Order)
Sets = {"MRtree": MRMask,
        "CHOIR": np.vstack([(CV == k) for k in CKeys]).T.astype(np.float32),
        "Hotspot": Hot}
### group names, parallel to the columns of each array in Sets, so a recorded match can be
### traced back to the cluster or module it came from
SetKeys = {"MRtree": [str(k) for k in MRKeys], "CHOIR": [str(k) for k in CKeys],
           "Hotspot": [f"M{i}" for i in range(Hot.shape[1])]}
for n, v in Sets.items():
    assert len(SetKeys[n]) == v.shape[1], (n, len(SetKeys[n]), v.shape[1])
    print(f"  {n}: {v.shape[1]} groups", flush=True)
### labels used only by the measurement, never by the plotting
Domains = np.asarray(Obs["Radley_domains"]).astype(str)
Labelled = ~np.isin(Domains, ["N/A", "nan"])
Timepoint = np.asarray(Obs["timepoint"])

for Name, Cfg in PANELS.items():
    Genes = [g for g in Cfg["genes"] if g in Cache]
    Cols = Cfg["colours"][:len(Genes)]
    Expr = np.vstack([Cache[g] for g in Genes])
    Keep = Progenitors if Cfg["progenitors"] else np.ones(len(U), bool)
    MS = Cfg.get("size", 0.7)                       # marker size for this panel
    GS = MS * 0.5                                   # grey background dots, kept proportional

    Signals = {"ES-FMG marker genes": Expr}
    for MName, V in Sets.items():
        Vn = np.linalg.norm(V, axis=0); Vn[Vn == 0] = 1e-12
        S = np.zeros_like(Expr)
        for gi, g in enumerate(Genes):
            Cos = (Expr[gi] @ V) / (np.linalg.norm(Expr[gi]) * Vn)
            J = int(np.argmax(Cos))
            S[gi] = V[:, J].astype(float)
            ### recorded here, inside the loop that chooses the group, so the number written
            ### out is the number that selected what the panel draws
            Sel = cells_of(V, J, MName)
            ### the gene's own top decile AMONG THE CELLS THIS PANEL DRAWS -- the same
            ### restriction the panel's own shading uses (ExprPrc, below, also ranks within
            ### Keep). Taking the percentile over all 25,135 cells instead would describe a
            ### progenitor gene by its expression in neurons, which is not what the panel shows.
            Ref = np.zeros(len(Expr[gi]), bool)
            Ref[np.where(Keep)[0][Expr[gi][Keep]
                                  >= np.percentile(Expr[gi][Keep], HOT_PCT)]] = True
            MATCH.append(dict(
                panel=Name, method=MName, gene=g, cosine=float(Cos[J]),
                group=SetKeys[MName][J], binary=BINARY[MName],
                n_cells=int(Sel.sum()), n_in_panel=int((Sel & Keep).sum()),
                gene_domain=dominant(Ref), gene_n_domains=n_domains(Ref),
                gene_purity=purity(Ref),
                group_domain=dominant(Sel), group_n_domains=n_domains(Sel),
                group_purity=purity(Sel),
                gene_n_timepoints=n_timepoints(Ref & Keep),
                group_n_timepoints=n_timepoints(Sel & Keep)))
        Signals[MName] = S

    ExprPrc = np.vstack([e[Keep].argsort().argsort() / max(int(Keep.sum()) - 1, 1) for e in Expr])
    if Cfg["zoom"]:
        X0, X1 = np.percentile(U[Keep, 0], [ZOOM_PCT, 100 - ZOOM_PCT])
        Y0, Y1 = np.percentile(U[Keep, 1], [ZOOM_PCT, 100 - ZOOM_PCT])
    else:
        X0, X1 = U[Keep, 0].min(), U[Keep, 0].max(); Y0, Y1 = U[Keep, 1].min(), U[Keep, 1].max()
    Pad = 0.05 * max(X1 - X0, Y1 - Y0)

    ShowTime = Name.startswith("temporal")
    ShowDelile = Cfg.get("delile", False)
    NLead = int(ShowTime) + int(ShowDelile)      # reference panels before the ES-FMG column
    NPanel = len(Signals) + NLead
    NCol = math.ceil(len(Genes) / CBAR_PER_COL)
    StripW = (NCol - 1) * H_PITCH + BAR_W + LABEL_W        # in panel widths

    ### The colourbar strip is its own gridspec column rather than an inset on the ES-FMG axes,
    ### so adding it cannot squeeze that panel: every scatter panel keeps ratio 1 whatever the
    ### strip needs, and all panels in a figure stay the same size.
    EsfsAt = NLead                           # the ES-FMG panel, which the strip follows
    Ratios, Slots = [], []
    for k in range(NPanel):
        Ratios.append(1.0); Slots.append("panel")
        if k == EsfsAt:
            Ratios.append(StripW); Slots.append("cbar")
    Fig = plt.figure(figsize=(3.1 * sum(Ratios), PANEL_H))
    Grid = Fig.add_gridspec(1, len(Ratios), width_ratios=Ratios, wspace=0.07)
    Axes, CAx = [], None
    for i, kind in enumerate(Slots):
        if kind == "panel":
            Axes.append(Fig.add_subplot(Grid[0, i]))
        else:
            CAx = Fig.add_subplot(Grid[0, i]); CAx.axis("off")
    Axes = np.array(Axes)
    if ShowDelile:
        ax = Axes[0]
        DV = np.asarray(Obs["Delile_domains"]).astype(str)[Keep]
        Dom = [d for d in np.unique(np.asarray(Obs["Delile_domains"]).astype(str))]
        ### exactly the ESFS_Embedding_Domains.png assignment -- the Dark24 cycle minus '#222A2A',
        ### indexed by np.unique order over all cells -- so the shared domain legend that lives
        ### with those panels applies here unchanged. No brightening: two of these (V2
        ### '#750D86', dI6 '#6C7C32') are dark on black, but matching the published key matters
        ### more than legibility of two domains, and the key is what ties them together.
        DCol = {d: DARK24_FULL[i % len(DARK24_FULL)] for i, d in enumerate(Dom)}
        for d in Dom:
            i = np.where(DV == d)[0]
            if not len(i):
                continue
            ax.scatter(U[Keep][i, 0], U[Keep][i, 1], s=MS, linewidths=0,
                       color=DCol[d])
        ax.set_title("Delile 2019 labels", fontsize=10)
        ax.set_xlim(X0 - Pad, X1 + Pad); ax.set_ylim(Y0 - Pad, Y1 + Pad)
        ax.set_xticks([]); ax.set_yticks([]); ax.set_facecolor("black")
        ### no key here: the colours are those of the embedding panels, so the shared domain
        ### legend carries them
    if ShowTime:
        ax = Axes[0]; TP = Obs["timepoint"].values[Keep]; Lv = np.sort(np.unique(TP))
        ### the Timepoints.png palette: the first six of the Dark24 cycle, which is what
        ### that panel's prop_cycle hands the timepoint groups in ascending order
        TC = np.array([to_rgba(DARK24_FULL[i % len(DARK24_FULL)]) for i in range(len(Lv))])
        ax.scatter(U[Keep, 0], U[Keep, 1], s=MS, linewidths=0,
                   c=np.array([TC[int(np.where(Lv == t)[0][0])] for t in TP]))
        ax.set_title("Timepoint (reference)", fontsize=10)
        ax.set_xlim(X0 - Pad, X1 + Pad); ax.set_ylim(Y0 - Pad, Y1 + Pad)
        ax.set_xticks([]); ax.set_yticks([]); ax.set_facecolor("black")
        ### Timepoints.png's key, same position and format: bottom-left corner with a
        ### margin off the spines, three columns, a thin grey frame on white. The white fill is
        ### what makes black label text readable here -- this panel's background is black,
        ### where that panel's is white, so a frameless key would need white text instead and would
        ### no longer match.
        Key = ax.legend(handles=[plt.Line2D([0], [0], marker="o", color="w",
                                            markerfacecolor=TC[i], markersize=5, lw=0,
                                            label=f"E{Lv[i]}") for i in range(len(Lv))],
                        loc="lower left", bbox_to_anchor=(TIME_KEY_MARGIN, TIME_KEY_MARGIN),
                        ncol=3, fontsize=5.1, markerscale=1.1, frameon=True, framealpha=1.0,
                        facecolor="white", edgecolor="#AAAAAA", fancybox=True, borderpad=0.45,
                        labelspacing=0.45, handletextpad=0.4, columnspacing=0.9)
        Key.get_frame().set_linewidth(0.6)
        Key.set_zorder(5)
    for ax, (Title, Sig) in zip(Axes[NLead:], Signals.items()):
        E = Sig[:, Keep].copy(); Emb = U[Keep]
        for gi in range(E.shape[0]):
            hi = np.percentile(E[gi], 97.5)
            E[gi] = np.clip(E[gi], 0, hi if hi > 0 else None)
        Mx = E.max(axis=1, keepdims=True); Mx[Mx <= 0] = 1
        En = np.clip(E / Mx, 0, 1)
        Best = (En * ExprPrc).argmax(axis=0) if bool(np.all((En == 0) | (En == 1))) \
            else np.vstack([e.argsort().argsort() / max(len(e) - 1, 1) for e in E]).argmax(0)
        NZ = np.where(En.sum(axis=0) > 0)[0]
        ### Cells with no signal for any panel gene drawn as faint grey underneath, so the shape
        ### of the embedding stays visible. Without them a method whose groups cover few cells
        ### looks like an empty panel, with no way to tell a sparse result from a small dataset.
        Zero = np.where(En.sum(axis=0) <= 0)[0]
        ax.scatter(Emb[Zero, 0], Emb[Zero, 1], s=GS, c="#5a5a5a", linewidths=0, zorder=1)
        Vals = En[Best[NZ], NZ]
        RGB = np.array([to_rgba(Cols[b])[:3] for b in Best[NZ]])
        RGBA = np.concatenate([RGB * Vals[:, None], np.ones((len(NZ), 1))], axis=1)
        O = np.argsort(Vals)
        ax.scatter(Emb[NZ[O], 0], Emb[NZ[O], 1], s=MS, c=RGBA[O], linewidths=0, zorder=2)
        ### the comparator columns show the single group each method offers for a gene, so the
        ### title says what it is rather than leaving the reader to infer it from the caption
        ax.set_title(Title if Title.startswith("ES-FMG") else Title + MATCH_SUFFIX, fontsize=10)
        ax.set_xlim(X0 - Pad, X1 + Pad); ax.set_ylim(Y0 - Pad, Y1 + Pad)
        ax.set_xticks([]); ax.set_yticks([]); ax.set_facecolor("black")
    ### Colourbars in the form Spatial_Markers.png uses: black -> the gene's colour, 0.00 and
    ### 1.00 ticks, the gene name rotated into the bar, stacked in columns of four. They replace
    ### the gene legend, which carried the same mapping with none of the scale.
    ### Final layout BEFORE the colourbar labels are measured. subplots_adjust moves every
    ### axes in the gridspec, so doing it afterwards slid the bars out from under labels that
    ### had been pinned in figure coordinates, and every name ended up over the last column.
    Fig.subplots_adjust(left=0.004, right=0.996, top=0.93, bottom=0.01)

    ### panel-width lengths converted into strip-axes fractions; heights need no conversion
    ### because the strip shares the gridspec row with the panels. Y0c, not Y0 -- Y0 is the
    ### panel's y-limit.
    PW = lambda v: v / StripW
    Bars = []
    for gi, g in enumerate(Genes):
        col, row = divmod(gi, CBAR_PER_COL)
        NThis = min(CBAR_PER_COL, len(Genes) - col * CBAR_PER_COL)
        Total = NThis * BAR_H + (NThis - 1) * V_GAP
        Y0c = 0.5 + Total / 2 - (row + 1) * BAR_H - row * V_GAP
        cax = CAx.inset_axes([PW(col * H_PITCH), Y0c, PW(BAR_W), BAR_H])
        SM = ScalarMappable(norm=Normalize(0, 1),
                            cmap=LinearSegmentedColormap.from_list(g, ["black", Cols[gi]]))
        SM.set_array([])
        CB = Fig.colorbar(SM, cax=cax)
        CB.set_ticks([0, 1]); CB.set_ticklabels(["0.00", "1.00"])
        CB.ax.set_ylabel(g, rotation=270, labelpad=-20, va="bottom", fontsize=7)
        CB.ax.tick_params(labelsize=6)          # Spatial_Markers.png leaves pad/length at default
        CB.outline.set_linewidth(0.5)
        Bars.append(cax)

    ### The gene name sits in the gap between the bar and its 0.00 / 1.00 tick labels, as in
    ### Spatial_Markers.png. labelpad alone cannot put it there reliably: it is a fixed offset in points from
    ### a position that moves with the tick label width, so on these narrow bars -20 landed the
    ### name ON the bar, where a dark colormap swallowed it. Both the size and the position are
    ### therefore measured.
    Fig.canvas.draw()
    Rend = Fig.canvas.get_renderer()
    for cax in Bars:                      # 1. shrink a name taller than its own bar
        Lab = cax.yaxis.label
        BarPx = cax.get_window_extent(Rend).height
        TxtPx = Lab.get_window_extent(Rend).height
        if TxtPx > BarPx * 0.95:
            Lab.set_fontsize(Lab.get_fontsize() * BarPx * 0.95 / TxtPx)
    Fig.canvas.draw()
    for cax in Bars:                      # 2. centre it in the bar-to-ticks gap
        Lab = cax.yaxis.label
        Bar = cax.get_window_extent(Rend)
        Ticks = [t.get_window_extent(Rend) for t in cax.get_yticklabels() if t.get_text()]
        GapL, GapR = Bar.x1, min(t.x0 for t in Ticks)
        Wide = Lab.get_window_extent(Rend).width
        if Wide > (GapR - GapL) * 0.8:
            Lab.set_fontsize(Lab.get_fontsize() * (GapR - GapL) * 0.8 / Wide)
            Fig.canvas.draw()
        cax.yaxis.set_label_coords((GapL + GapR) / 2 / Fig.bbox.width,
                                   (Bar.y0 + Bar.y1) / 2 / Fig.bbox.height,
                                   transform=Fig.transFigure)

    plt.savefig(out("Figure_Panels", "Cell_Population_Comparisons", f"{Name}_final.png"), dpi=240, bbox_inches="tight",
                facecolor="white"); plt.close()
    print(f"wrote {Name}_final.png  ({len(Genes)} genes, {int(Keep.sum())} cells, "
          f"{NPanel} panels, {NCol} colourbar column(s))", flush=True)


# ====================================================================================
#  Match quality: the numbers the comparison claims in the text
# ====================================================================================
### Written out as CSVs, and then checked against the values the
### manuscript quotes. The check is the point: if a comparator rerun or a gene-list edit moves
### a number that is in the paper, this fails rather than silently shipping a figure whose
### caption no longer describes it.
M = pd.DataFrame(MATCH)
M.to_csv(out("match_quality.csv"), index=False)

### per panel and method: mean cosine, how many distinct groups the genes mapped onto, and --
### binary methods only -- what share of the panel's cells the matched groups cover
Rows = []
for Name, Cfg in PANELS.items():
    Keep = Progenitors if Cfg["progenitors"] else np.ones(len(U), bool)
    for MName in Sets:
        Sub = M[(M.panel == Name) & (M.method == MName)]
        if not len(Sub):
            continue
        Cov = float("nan")
        if BINARY[MName]:
            Un = np.zeros(len(U), bool)
            for Gp in Sub["group"].unique():
                Un |= cells_of(Sets[MName], SetKeys[MName].index(Gp), MName)
            Cov = float((Un & Keep).sum() / Keep.sum())
        Rows.append(dict(panel=Name, method=MName, n_genes=len(Sub),
                         mean_cosine=float(Sub["cosine"].mean()),
                         min_cosine=float(Sub["cosine"].min()),
                         max_cosine=float(Sub["cosine"].max()),
                         distinct_groups=int(Sub["group"].nunique()),
                         coverage_of_panel=Cov))
S = pd.DataFrame(Rows)
S.to_csv(out("match_summary.csv"), index=False)

### a collapse is one group being the closest match for more than one gene: the method cannot
### tell those genes' populations apart
Coll = []
for (Name, MName), Sub in M.groupby(["panel", "method"]):
    for Gp, G in Sub.groupby("group"):
        if len(G) > 1:
            Coll.append(dict(panel=Name, method=MName, group=Gp,
                             genes="+".join(sorted(G["gene"])),
                             domain=G["group_domain"].iloc[0],
                             purity=round(float(G["group_purity"].iloc[0]), 3)))
C = pd.DataFrame(Coll, columns=["panel", "method", "group", "genes", "domain", "purity"])
C.to_csv(out("match_collapses.csv"), index=False)


def cos(panel, method, gene):
    r = M[(M.panel == panel) & (M.method == method) & (M.gene == gene)]["cosine"]
    assert len(r) == 1, (panel, method, gene, len(r))
    return float(r.iloc[0])


def collapses(panel, method):
    return sorted(C[(C.panel == panel) & (C.method == method)]["genes"])


### ------------------------------------------------- the dorsoventral ordering of the panel
### Does the arrangement of the ES-FMG territories in the embedding recover the dorsoventral
### order of the domains their genes mark? Centroid of each gene's top-decile progenitors,
### projected onto the principal axis through those centroids, ranked against DV_CANONICAL.
PG = Progenitors
Cent = []
for g in DV_CANONICAL:
    E = Cache[g][PG]
    Cent.append(U[np.where(PG)[0][E >= np.percentile(E, HOT_PCT)]].mean(0))
Cent = np.array(Cent) - np.array(Cent).mean(0)
Axis = np.linalg.svd(Cent, full_matrices=False)[2][0]
Proj = Cent @ Axis
DV_RHO, DV_P = spearman_exact(Proj, np.arange(len(DV_CANONICAL)))
DV_VAR = float(np.var(Proj) / np.var(Cent, axis=0).sum())
pd.DataFrame(dict(gene=DV_CANONICAL, dv_rank=np.arange(len(DV_CANONICAL)),
                  projection=Proj)).to_csv(out("dv_ordering.csv"), index=False)
print(f"\nDV ordering of the ES-FMG progenitor territories: rho={DV_RHO:+.3f} "
      f"p={DV_P:.4f} (exact, n={len(DV_CANONICAL)}), {100*DV_VAR:.1f}% of centroid variance "
      f"on this axis", flush=True)

print("\n" + S.to_string(index=False), flush=True)
if len(C):
    print("\ncollapses (one group, several genes):\n" + C.to_string(index=False), flush=True)

### ------------------------------------------------------------ the claims the text makes
### Each entry is a sentence in the results text, its computed value, and the value that
### sentence was written from. Tolerance 5e-3 on cosines and fractions; counts exact.
def mean_cos(panel, method, drop=()):
    Sub = M[(M.panel == panel) & (M.method == method) & (~M.gene.isin(drop))]
    return float(Sub["cosine"].mean())


def cov(panel, method):
    r = S[(S.panel == panel) & (S.method == method)]["coverage_of_panel"]
    return float(r.iloc[0])


SP, SN, NG = "spatial_progenitor", "spatial_neuron", "neurogenesis"
CLAIMS = [
    # --- progenitor panel
    ("prog: MRtree matches no gene above 0.51",
     float(M[(M.panel == SP) & (M.method == "MRtree")]["cosine"].max()), 0.507, 5e-3),
    ("prog: CHOIR Foxa2", cos(SP, "CHOIR", "Foxa2"), 0.867, 5e-3),
    ("prog: CHOIR Lmx1a", cos(SP, "CHOIR", "Lmx1a"), 0.832, 5e-3),
    ("prog: CHOIR every other gene <= 0.63",
     float(M[(M.panel == SP) & (M.method == "CHOIR")
             & (~M.gene.isin(["Foxa2", "Lmx1a"]))]["cosine"].max()), 0.630, 5e-3),
    ("prog: Hotspot Foxa2", cos(SP, "Hotspot", "Foxa2"), 0.844, 5e-3),
    ("prog: Hotspot Lmx1a", cos(SP, "Hotspot", "Lmx1a"), 0.889, 5e-3),
    ("prog: Hotspot Zic5", cos(SP, "Hotspot", "Zic5"), 0.702, 5e-3),
    ("prog: Hotspot remaining seven <= 0.57",
     float(M[(M.panel == SP) & (M.method == "Hotspot")
             & (~M.gene.isin(["Foxa2", "Lmx1a", "Zic5"]))]["cosine"].max()), 0.565, 5e-3),
    ("prog: CHOIR groups cover 21% of progenitors", cov(SP, "CHOIR"), 0.206, 5e-3),
    ("prog: MRtree groups cover 78% of progenitors", cov(SP, "MRtree"), 0.779, 5e-3),
    ("prog: ES-FMG genes spanning >=3 time points, of 10",
     int((M[(M.panel == SP) & (M.method == "MRtree")]["gene_n_timepoints"] >= 3).sum()), 9, 0),
    ("prog: MRtree groups confined to <=2 time points, of 10",
     int((M[(M.panel == SP) & (M.method == "MRtree")]["group_n_timepoints"] <= 2).sum()), 7, 0),
    ("prog: CHOIR groups confined to <=2 time points, of 10",
     int((M[(M.panel == SP) & (M.method == "CHOIR")]["group_n_timepoints"] <= 2).sum()), 8, 0),
    ("prog: DV ordering rho", DV_RHO, 0.893, 5e-3),
    ### 0.0123, not the 0.0068 an asymptotic test reports: at n=7 the t-approximation behind
    ### scipy.stats.spearmanr is anti-conservative, and 62 of the 5040 orderings reach |rho|
    ### >= 0.893. The exact figure is the one to quote.
    ("prog: DV ordering exact p", DV_P, 0.0123, 5e-4),
    # --- neuron panel: the comparators SUCCEED here, which is the control
    ("neuron: MRtree mean cosine", mean_cos(SN, "MRtree"), 0.732, 5e-3),
    ("neuron: CHOIR mean cosine", mean_cos(SN, "CHOIR"), 0.558, 5e-3),
    ("neuron: Hotspot mean cosine", mean_cos(SN, "Hotspot"), 0.749, 5e-3),
    ("neuron: MRtree gives a distinct group per gene",
     int(S[(S.panel == SN) & (S.method == "MRtree")]["distinct_groups"].iloc[0]), 12, 0),
    ("neuron: lowest MRtree group domain purity",
     float(M[(M.panel == SN) & (M.method == "MRtree")]["group_purity"].min()), 0.908, 5e-3),
    ("neuron: Hotspot merges V1 and dI2 into one module",
     collapses(SN, "Hotspot"), ["Bhlhe23+En1"], 0),
    # --- neurogenesis panel: Sox2 is the reference gene, not an ES-FMG selection
    ("neurogenesis: MRtree mean cosine", mean_cos(NG, "MRtree", ("Sox2",)), 0.464, 5e-3),
    ("neurogenesis: CHOIR mean cosine", mean_cos(NG, "CHOIR", ("Sox2",)), 0.413, 5e-3),
    ("neurogenesis: Hotspot mean cosine", mean_cos(NG, "Hotspot", ("Sox2",)), 0.622, 5e-3),
    ("neurogenesis: MRtree returns one dI5 group for two genes",
     collapses(NG, "MRtree"), ["Sstr2+St18"], 0),
    ("neurogenesis: CHOIR returns one dI5 group for three genes",
     collapses(NG, "CHOIR"), ["Cntn2+Sstr2+St18"], 0),
    ("neurogenesis: Hotspot gives a distinct module per gene",
     int(S[(S.panel == NG) & (S.method == "Hotspot")]["distinct_groups"].iloc[0]), 7, 0),
]
print("\n--- claims made in the results text ---", flush=True)
Bad = []
for Desc, Got, Want, Tol in CLAIMS:
    Ok = (Got == Want) if Tol == 0 else (abs(float(Got) - float(Want)) <= Tol)
    print(f"  [{'ok ' if Ok else 'FAIL'}] {Desc:62s} {Got} (text says {Want})", flush=True)
    if not Ok:
        Bad.append((Desc, Got, Want))
assert not Bad, "the figure no longer supports these sentences:\n" + "\n".join(
    f"  {d}: measured {g}, text says {w}" for d, g, w in Bad)
print(f"\nall {len(CLAIMS)} claims hold. wrote match_quality.csv, match_summary.csv, "
      f"match_collapses.csv, dv_ordering.csv", flush=True)

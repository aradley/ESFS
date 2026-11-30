"""Neighbourhood purity of the progenitor domains for three gene sets (1000, 881 and 732 genes).

Same panel as Progenitor_Domain_Purity_Two_Gene_Sets of Plot_Neighbourhood_Purity.py, same figure size, axes rectangle
and type sizes, with a third marker per row for the 881-gene set, clusters [0,2,3,4,5], the
gene set behind UMAP_881Genes_Domain.png.

Two targets, selected by argument, one for each set of labels the purity is measured against:

    progenitor  (default)           Delile 2019 progenitor labels, temporally stratified,
                                    13 domains  <- domain_coherence_three_sets.csv
    neuron                          Radley interneuron labels, neurons only, 12 domains
                                    <- neuron_domain_coherence_three_sets.csv

They are two targets of one script rather than two scripts so the styling cannot drift between
them. What differs is only what differs in the two source tables: the measurement frame is
each generator's own -- the progenitor one stratifies by temporal group and the neuron one
does not -- and the domain order comes from the matching axis.

Each is redrawn from a CSV whose generator asserts its shared columns against the two-set
file, so the 1000 and 732 markers sit exactly where the two-set panel puts them.

The percentage label is the whole 1000 -> 732 step. The CSVs also hold rel_full_mid and
rel_mid_red if the two halves are wanted instead.

Output: Outputs/Figure_Panels/Progenitor_Domain_Purity_Gene_Sets.png            (progenitor)
        Outputs/Figure_Panels/Neuron_Domain_Purity_Gene_Sets.png    (neuron)
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from workflow_paths import data, result, out
import textwrap
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

FIGSIZE, DPI = (6.6, 5.6), 400
RECT = dict(left=0.205, right=0.975, top=0.880, bottom=0.215)
TITLE_WRAP = 52
TICK, TITLE, LEG, PCT = 9, 11, 9, 8.5
### ordered 1000 -> 881 -> 732; the two end colours are the two-set panel's, the middle one
### is a hue that sits between them so the three read as a sequence rather than three groups
SETS = ["full", "mid", "red"]
COL_S = {"full": "#C44E52", "mid": "#8172B2", "red": "#4C72B0"}
LAB_S = {"full": "All 1000 HVGs", "mid": "881 genes, cell cycle dropped",
         "red": "ES-GSS 732 genes"}
### 881 and 732 give the same purity in most domains -- that near-equality IS the result, but
### at one marker size the later-drawn set hides the earlier one and the row reads as though a
### set were missing. Drawn largest to smallest along the sequence they nest instead, so a
### coincident pair shows as concentric rings and a separated pair reads as before.
SIZE_S = {"full": 84, "mid": 52, "red": 26}

DV_DELILE = ["RP", "dI1", "dI2", "dI3", "dI4", "dI5", "dI6",
             "V0", "V1", "V2", "MN", "V3", "FP"]
TARGETS = {
    "progenitor": dict(
        csv="domain_coherence_three_sets.csv", mode="stratified", order=DV_DELILE,
        title="ES-GSS gene subsetting - Delile 2019 progenitor labels neighbourhood purity",
        out="Progenitor_Domain_Purity_Gene_Sets"),
    "neuron": dict(
        ### the interneuron axis, dorsal -> ventral, as the ground truth itself defines it
        csv="neuron_domain_coherence_three_sets.csv", mode=None,
        order=[str(d) for d in np.load(result("Neuron_Spatial_Domain_Order.npy"),
                                       allow_pickle=True)],
        title="ES-GSS gene subsetting - Radley interneuron labels neighbourhood purity",
        out="Neuron_Domain_Purity_Gene_Sets"),
}
T = TARGETS[sys.argv[1] if len(sys.argv) > 1 else "progenitor"]


def two_line(title):
    t = textwrap.fill(title, TITLE_WRAP)
    assert t.count("\n") <= 1, f"title wraps past two lines: {title}"
    return t if "\n" in t else t + "\n"


R = pd.read_csv(result(T["csv"]))
if T["mode"]:
    R = R[R["mode"] == T["mode"]]
S = R.set_index("domain")
order = [d for d in T["order"] if d in S.index]
assert len(order) == len(S), set(S.index) - set(order)
S = S.loc[order].reset_index()

fig, ax = plt.subplots(figsize=FIGSIZE)
for i, dom in enumerate(order):
    r = S[S.domain == dom].iloc[0]
    v = [r[s] for s in SETS]
    ax.plot([min(v), max(v)], [i, i], color="#999999", lw=1.6, zorder=1)
    ax.scatter(r["chance"], i, marker="|", s=90, color="#444444", zorder=3, linewidth=1.3)
    for s in SETS:
        ax.scatter(r[s], i, s=SIZE_S[s], color=COL_S[s], zorder=2, edgecolor="black",
                   linewidth=0.4)
    ax.text(max(v) + 0.012, i, f"{r['rel']:+.0f}%", va="center", fontsize=PCT,
            fontweight="bold" if abs(r["rel"]) > 15 else "normal")
ax.invert_yaxis()
ax.set_yticks(np.arange(len(order)))
ax.set_yticklabels([f"{d}  (n={int(S[S.domain == d]['n'].iloc[0])})" for d in order],
                   fontsize=TICK)
ax.set_xlabel("mean neighbour purity", fontsize=TICK + 1)
ax.tick_params(axis="x", labelsize=TICK)
ax.set_title(two_line(T["title"]), fontsize=TITLE, loc="left")
handles = [plt.Line2D([], [], marker="o", lw=0, color=COL_S[s], label=LAB_S[s],
                      markersize=np.sqrt(SIZE_S[s]), markeredgecolor="black",
                      markeredgewidth=0.4) for s in SETS]
handles.append(plt.Line2D([], [], marker="|", lw=0, color="#444444", label="chance"))
### four entries will not fit on one row at this width, so two rows of two -- the only
### departure from the two-set panel's layout, and it stays inside the same bottom margin
leg = ax.legend(handles=handles, fontsize=LEG, frameon=False, ncol=2,
                loc="upper center", bbox_to_anchor=(0.5, -0.16), columnspacing=1.4,
                handletextpad=0.5)
ax.spines[["top", "right"]].set_visible(False)
ax.set_xlim(0, None)
fig.subplots_adjust(**RECT)
fig.canvas.draw()
r_ = fig.canvas.get_renderer()
right = max([ax.transData.inverted().transform((t.get_window_extent(r_).x1, 0))[0]
             for t in ax.texts] + [ax.get_xlim()[1]])
ax.set_xlim(0, right * 1.01)

### the legend sits outside the axes, where nothing clips it and tight_layout is not running,
### so its box is checked against the canvas rather than assumed to fit
fig.canvas.draw()
lb = leg.get_window_extent(fig.canvas.get_renderer())
assert lb.x0 >= -1 and lb.x1 <= fig.bbox.x1 + 1 and lb.y0 >= -1, (lb, fig.bbox)
print("legend box ok: x %.1f-%.1f of %.1f, y0 %.1f" % (lb.x0, lb.x1, fig.bbox.x1, lb.y0))

plt.savefig(out("Figure_Panels", T["out"] + ".png"), dpi=DPI, facecolor="white")
plt.close()
print("written:", T["out"] + ".png")

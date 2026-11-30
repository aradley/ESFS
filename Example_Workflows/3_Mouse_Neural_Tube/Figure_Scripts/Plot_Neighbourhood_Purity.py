"""Neighbourhood purity panels, redrawn from the saved tables.

Each panel is redrawn from the CSV its own generator wrote, not recomputed, so a panel here
carries exactly the numbers of that table.

    domain_coherence_by_domain.csv          -> Progenitor_Domain_Purity_Two_Gene_Sets.png
    progenitor_domain_coherence_Delile.csv  -> Progenitor_Domain_Purity.png
    neuron_domain_coherence.csv             -> Neuron_Domain_Purity.png

They follow the narrative:

  1  ES-GSS subsets the top 1000 highly variable genes to 732 (clusters [2,3,5,4]). The UMAPs
     in Plot_GeneSet_UMAPs.py show the progenitor separation sharpening; Progenitor_Domain_Purity_Two_Gene_Sets
     quantifies it against the Delile et al. 2019 domain labels.
  2  Progenitor_Domain_Purity measures that gain against the default Seurat and Scanpy
     workflows, and Neuron_Domain_Purity confirms the subsetting did not cost interneuron
     domain continuity.

In the legend of the first panel "full" and "reduced" are spelled out as gene counts.

All three are emitted at IDENTICAL pixel dimensions so they can be assembled without rescaling.
That needs three things, none of which tight_layout can give: a fixed figure size, a fixed axes
rectangle (so the axes occupy the same region whether the panel has 12 rows or 13), and a title
padded to exactly two lines whatever its length. Saving with bbox_inches="tight" would undo all
of it -- the canvas would grow to fit whichever title is longest -- so it is not used.

Output: Outputs/Figure_Panels/Progenitor_Domain_Purity_Two_Gene_Sets.png, Progenitor_Domain_Purity.png,
        Neuron_Domain_Purity.png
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
### a fixed rectangle, not tight_layout: left clears the widest y label ("dp4  (n=1040)"), top
### clears a two-line title, bottom clears the x label AND the legend beneath it
RECT = dict(left=0.205, right=0.975, top=0.880, bottom=0.215)
TITLE_WRAP = 52
TICK, TITLE, LEG, PCT = 9, 11, 9, 8.5
METHODS = ["Seurat", "Scanpy", "ESFS"]
COL_M = {"Seurat": "#C44E52", "Scanpy": "#DD8452", "ESFS": "#4C72B0"}
COL_S = {"full": "#C44E52", "reduced": "#4C72B0"}
### dorsal -> ventral, so the domains read as an ordered axis
DV_DELILE = ["RP", "dI1", "dI2", "dI3", "dI4", "dI5", "dI6",
             "V0", "V1", "V2", "MN", "V3", "FP"]
LAB_S = {"full": "All 1000 HVGs", "reduced": "ES-GSS 732 genes"}


def two_line(title):
    """Exactly two lines, so every panel's title block is the same height."""
    t = textwrap.fill(title, TITLE_WRAP)
    assert t.count("\n") <= 1, f"title wraps past two lines: {title}"
    return t if "\n" in t else t + "\n"


def finish(ax, order, labels, xlabel, title, handles, name):
    ax.set_yticks(np.arange(len(order)))
    ax.set_yticklabels(labels, fontsize=TICK)
    ax.set_xlabel(xlabel, fontsize=TICK + 1)
    ax.tick_params(axis="x", labelsize=TICK)
    ax.set_title(two_line(title), fontsize=TITLE, loc="left")
    ### below the axes: the dumbbells reach the right edge on the high rows and the low rows
    ### carry their own percentage labels, so no interior corner is free at this aspect.
    ### -0.16 rather than -0.09 because without tight_layout the legend must clear the x label
    ### by itself.
    ax.legend(handles=handles, fontsize=LEG, frameon=False, ncol=len(handles),
              loc="upper center", bbox_to_anchor=(0.5, -0.16))
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_xlim(0, None)
    ax.figure.subplots_adjust(**RECT)
    ### without bbox_inches="tight" the canvas no longer grows to rescue a per-row percentage
    ### label that overruns the axes, so the limit is widened to the MEASURED right edge of the
    ### widest one rather than to a guessed fraction
    ax.figure.canvas.draw()
    r = ax.figure.canvas.get_renderer()
    right = max([ax.transData.inverted().transform((t.get_window_extent(r).x1, 0))[0]
                 for t in ax.texts] + [ax.get_xlim()[1]])
    ax.set_xlim(0, right * 1.01)
    plt.savefig(out("Figure_Panels", name + ".png"), dpi=DPI, facecolor="white")
    plt.close()
    print("written:", name + ".png")


# ---------------------------------------------------- 1  the ES-GSS subsetting step
R = pd.read_csv(result("domain_coherence_by_domain.csv"))
S = R[R["mode"] == "stratified"].set_index("domain")
order = [d for d in DV_DELILE if d in S.index]
assert len(order) == len(S), set(S.index) - set(order)
S = S.loc[order].reset_index()
fig, ax = plt.subplots(figsize=FIGSIZE)
for i, dom in enumerate(order):
    r = S[S.domain == dom].iloc[0]
    ax.plot([r["full"], r["red"]], [i, i], color="#999999", lw=1.6, zorder=1)
    ### the chance level for THIS panel is the stratified one: purity here is measured within
    ### temporal group, so a cell's neighbours can only come from its own group and the
    ### reference has to be the domain's share of that group, not of the whole set. The two
    ### differ by up to 2.7x (FP: 0.036 stratified against 0.014 global).
    ax.scatter(r["chance"], i, marker="|", s=90, color="#444444", zorder=3, linewidth=1.3)
    ax.scatter(r["full"], i, s=52, color=COL_S["full"], zorder=2, edgecolor="black",
               linewidth=0.4)
    ax.scatter(r["red"], i, s=52, color=COL_S["reduced"], zorder=2, edgecolor="black",
               linewidth=0.4)
    ax.text(max(r["full"], r["red"]) + 0.012, i, f"{r['rel']:+.0f}%", va="center", fontsize=PCT,
            fontweight="bold" if abs(r["rel"]) > 15 else "normal")
ax.invert_yaxis()
finish(ax, order,
       [f"{d}  (n={int(S[S.domain == d]['n'].iloc[0])})" for d in order],
       "mean neighbour purity",
       "ES-GSS gene subsetting - Delile 2019 progenitor labels neighbourhood purity",
       [plt.Line2D([], [], marker="o", lw=0, color=COL_S[n], label=LAB_S[n])
        for n in ["full", "reduced"]]
       + [plt.Line2D([], [], marker="|", lw=0, color="#444444", label="chance")],
       "Progenitor_Domain_Purity_Two_Gene_Sets")


# ------------------------------------- 2  the three-way comparisons, in dorsoventral order
def method_panel(csv, title, name):
    ### CSV row order is the dorsoventral order its generator looped over, so it is kept
    R = pd.read_csv(result(csv))
    order = list(R["domain"])
    fig, ax = plt.subplots(figsize=FIGSIZE)
    for i, d in enumerate(order):
        r = R[R.domain == d].iloc[0]
        vals = [r[m] for m in METHODS]
        ax.plot([min(vals), max(vals)], [i, i], color="#999999", lw=1.6, zorder=1)
        ax.scatter(r["chance"], i, marker="|", s=90, color="#444444", zorder=3, linewidth=1.3)
        for m in METHODS:
            ax.scatter(r[m], i, s=52, color=COL_M[m], zorder=2, edgecolor="black",
                       linewidth=0.4)
        best = max(r["Seurat"], r["Scanpy"])
        rel = 100 * (r["ESFS"] - best) / best
        ax.text(max(vals) + 0.015, i, f"{rel:+.0f}%", va="center", fontsize=PCT,
                fontweight="bold" if abs(rel) > 15 else "normal")
    ax.invert_yaxis()
    handles = [plt.Line2D([], [], marker="o", lw=0, color=COL_M[m], label=m) for m in METHODS]
    handles.append(plt.Line2D([], [], marker="|", lw=0, color="#444444", label="chance"))
    finish(ax, order,
           [f"{d}  (n={int(R[R.domain == d]['n'].iloc[0])})" for d in order],
           "mean neighbour purity", title, handles, name)


method_panel("progenitor_domain_coherence_Delile.csv",
             "Scanpy/Seurat/ESFS comparison - Delile 2019 progenitor labels "
             "neighbourhood purity", "Progenitor_Domain_Purity")
method_panel("neuron_domain_coherence.csv",
             "Scanpy/Seurat/ESFS comparison - Radley interneuron labels "
             "neighbourhood purity", "Neuron_Domain_Purity")

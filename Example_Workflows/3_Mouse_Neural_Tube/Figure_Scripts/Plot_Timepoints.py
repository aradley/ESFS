"""The ESFS cell embedding coloured by embryo timepoint, with the key inside the panel.

Same panel code as the embedding panels of Mouse_Neural_Tube_Plotting.ipynb: 2.33in, 600 dpi,
Dark24 palette, s=0.5, groups drawn in ascending timepoint order, axis limits from the embedding.
The legend sits inside the axes as a framed box.

WHERE THE LEGEND GOES IS MEASURED, NOT CHOSEN. A corner hardcoded to suit one embedding lands
on the cells of the next. So each candidate SHAPE is rendered once to get its true size, every
position it could occupy is scored by the fraction of cells it would cover, and the emptiest
wins. The chosen coverage is printed, which turns "it does not overlap" into a number that can
be checked rather than taken on trust.

The column count is part of the search, not a style choice. Six entries in one column make a
box 0.39 axes units tall, and no empty region of this embedding is that tall -- the best single
column still sits on 1.3% of the cells. Laying the same entries out wider and shorter lets the
box fit where the cells are not.

Output: Outputs/Figure_Panels/Timepoints.png
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from workflow_paths import data, result, out
import numpy as np
import anndata as ad
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import plotly.express as px

PANEL_SIZE, PANEL_DPI, PANEL_TITLE_SIZE = (2.33, 2.33), 600, 9.5
### the cells are drawn at s=0.5, so a legend handle at markerscale 1 is under a point across
### and reads as no colour at all; 9 brings it to roughly 2pt.
### LEG_SCALE shrinks the whole key at once -- matplotlib expresses borderpad, labelspacing,
### handletextpad and columnspacing in font-size units, so scaling the font scales the padding
### with it and the box keeps its proportions.
LEG_SCALE = 0.85
LEG_FONT, LEG_MARKER = 6.0 * LEG_SCALE, 6.5 * LEG_SCALE
MARGIN = 0.045          # white space left between the box and the spines
GRID = 60               # candidate positions per axis
### large enough to drive the box into the bottom-left corner; the clamp below pins it against
### the left margin, and the coverage is re-scored there rather than assumed
NUDGE_X = -0.25
FRAME_LW = 0.6

Colours = px.colors.qualitative.Dark24
Colours.remove('#222A2A')
plt.rcParams['axes.prop_cycle'] = plt.cycler(color=Colours)

A = ad.read_h5ad(data("Delile2019_Raw_Counts.h5ad"), backed="r")
Timepoint = np.asarray(A.obs["timepoint"])
A.file.close()
E = np.load(result("ES_UMAP_Embedding.npy"), allow_pickle=True)

fig, ax = plt.subplots(figsize=PANEL_SIZE)
ax.set_title("Embryo timepoints", fontsize=PANEL_TITLE_SIZE)
for g in np.unique(Timepoint):
    i = np.where(Timepoint == g)[0]
    ax.scatter(E[i, 0], E[i, 1], s=0.5, linewidths=0, label=str(g))
ax.set_xticks([]); ax.set_yticks([])
xp, yp = 0.03 * np.ptp(E[:, 0]), 0.03 * np.ptp(E[:, 1])
ax.set_xlim(E[:, 0].min() - xp, E[:, 0].max() + xp)
ax.set_ylim(E[:, 1].min() - yp, E[:, 1].max() + yp)
fig.subplots_adjust(0.02, 0.02, 0.98, 0.9)


def legend_at(cx, cy, ncol):
    return ax.legend(loc="center", bbox_to_anchor=(cx, cy), ncol=ncol, fontsize=LEG_FONT,
                     markerscale=LEG_MARKER, frameon=True, borderpad=0.45,
                     labelspacing=0.45, handletextpad=0.4, columnspacing=0.9,
                     framealpha=1.0, edgecolor="#AAAAAA", fancybox=True)


inv = ax.transAxes.inverted()
### cells in axes coordinates, so coverage is a straight box test
pts = inv.transform(ax.transData.transform(E))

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
            ### ties broken towards the lower right, the conventional place for a key, then
            ### towards the squarest box so a 6-wide strip does not win a tie on shape alone
            key = (round(inside, 6), -(cx + (1 - cy)), abs(np.log(w / h)))
            if best is None or key < best[0]:
                best = (key, cx, cy, ncol, w, h)
(cov, _, _), cx, cy, ncol, w, h = best

### a requested nudge off the scored position, clamped inside the axes and re-scored -- a
### manual shift that silently started covering cells would defeat the point of measuring
cx = float(np.clip(cx + NUDGE_X, MARGIN + w / 2, 1 - MARGIN - w / 2))
cov = ((np.abs(pts[:, 0] - cx) <= w / 2) & (np.abs(pts[:, 1] - cy) <= h / 2)).mean()

leg = legend_at(cx, cy, ncol)
leg.get_frame().set_linewidth(FRAME_LW)

out_file = out("Figure_Panels", "Timepoints.png")
fig.savefig(out_file, dpi=PANEL_DPI, bbox_inches="tight")
plt.close()
print(f"legend box {w:.3f} x {h:.3f} axes units, ncol={ncol}, at ({cx:.3f}, {cy:.3f})")
print(f"cells covered by the legend: {cov * 100:.3f}%  ({int(round(cov * len(E)))} of {len(E)})")
print("written:", out_file)

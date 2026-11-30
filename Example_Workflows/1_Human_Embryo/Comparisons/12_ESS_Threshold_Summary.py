"""Summary of the ESS threshold sweep: the numbers of the sweep, their self-checks, and a working figure.

Claims the sweep must support (every number in the title is recomputed from the drawn series and
asserted at the end):

  C1  Batch ASW improves as the threshold tightens. Measured as the Spearman correlation
      between threshold and batch_ASW_within_tp over the 18 swept thresholds, together with the
      count of adjacent steps that move the other way -- so "improves" is a reported rho and a
      reported exception count, not a shape word.
  C2  The workflow's t = 0.01 is not the within-timepoint optimum; the sweep's best
      within-timepoint value sits at a tighter threshold. The argmax is read off the drawn data.
  C3  The unconditioned batch ASW behaves differently from the two conditioned ones: its
      maximum is interior to the swept range and falls at t = 0.01, which the
      within-timepoint and cell-state series do not. Both facts are read off the drawn data.
  C4  Conditioning on cell state rather than timepoint does not change the direction: its own
      Spearman correlation against threshold is reported next to the within-timepoint one.

The bottom row shows the embedding itself at five of the swept thresholds, a factor of
~sqrt(10) apart and including the workflow's 0.01, coloured by dataset in the palette of the other dataset panels.
UMAP orientation is arbitrary per run, so the five are rigidly rotated onto the t = 0.01 panel (see
11_ESS_Threshold_UMAPs.py) -- a rotation cannot move a cell relative to its neighbours, and the
panels would otherwise differ by orientation alone.

The print-size panel of the sweep is drawn by
Figure_Scripts/Plot_ESS_Threshold_Panel.py, which checks its numbers against the record
written here.

Reads   ESS_Threshold_Sweep.csv, ESS_Threshold_UMAPs.npz
Writes  ESS_Threshold_Sweep_Record.json, Figure_Panels/ESS_Threshold_Summary.png
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from workflow_paths import data, result, out
import os, json, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.transforms import blended_transform_factory
from scipy.stats import spearmanr

R = pd.read_csv(result("ESS_Threshold_Sweep.csv")).sort_values("threshold").reset_index(drop=True)
U = np.load(result("ESS_Threshold_UMAPs.npz"), allow_pickle=True)
U_DS = U["dataset"].astype(str)
U_T = [f"{v:g}" for v in U["thresholds"]]
WORKFLOW_T, POOL = 0.01, 16527
# the dataset palette: plotly Dark24 minus '#222A2A', alphabetical dataset order
DARK24_NO_BLACK = ["#2E91E5", "#E15F99", "#1CA71C", "#FB0D0D", "#DA16FF", "#B68100",
                   "#750D86", "#EB663B", "#511CFB", "#00A08B", "#FB00D1", "#FC0080",
                   "#B2828D", "#6C7C32", "#778AAE", "#862A16", "#A777F1", "#620042",
                   "#1616A7", "#DA60CA", "#6C4516", "#0D2A63", "#AF0038"]
UDS = sorted(set(U_DS))
DSCOL = {d: DARK24_NO_BLACK[i % len(DARK24_NO_BLACK)] for i, d in enumerate(UDS)}

BLUE, ORANGE, GREEN, GREY, ANCHOR = "#0072B2", "#E69F00", "#009E73", "#BBBBBB", "#555555"
t = R.threshold.values
y_w = R.batch_ASW_within_tp.values          # the quantity of the batch ASW barplot
y_u = R.batch_ASW.values                    # unconditioned, for contrast
y_s = R.batch_ASW_within_state.values       # conditioned on the cell states of 06_Cell_States.py

rho, pval = spearmanr(t, y_w)
rho_s, pval_s = spearmanr(t, y_s)
reversals = int(np.sum(np.diff(y_w[::-1]) < 0))      # steps, tightening, that LOWER the score
i_w, i_u, i_s = int(np.argmax(y_w)), int(np.argmax(y_u)), int(np.argmax(y_s))
v_nofilter = float(y_w[-1]); v_work = float(y_w[t == WORKFLOW_T][0])

def fit_text(fig, x, y, s, fs, frac=0.96, **kw):
    """Place figure text, shrinking the point size until it fits `frac` of the figure width.

    A hard-coded point size is a paper distance that silently overflows when the figure is
    reproportioned; measuring the rendered box is the only thing that survives a resize.
    """
    tt = fig.text(x, y, s, fontsize=fs, **kw)
    r = fig.canvas.get_renderer()
    while fs > 5.5 and tt.get_window_extent(r).width > frac * fig.bbox.width:
        fs -= 0.25
        tt.set_fontsize(fs)
    return tt


fig = plt.figure(figsize=(8.8, 8.5))
gs = fig.add_gridspec(2, 1, height_ratios=[1.9, 1.0], hspace=0.26,
                      left=0.098, right=0.978, top=0.876, bottom=0.215)
ax = fig.add_subplot(gs[0])
ug = gs[1].subgridspec(1, len(U_T), wspace=0.06)
uaxes = [fig.add_subplot(ug[0, i]) for i in range(len(U_T))]
XLIM = (7.5e-4, 1.05)

# ---- panel a: the two headline series -------------------------------------------------------
ax.plot(t, y_u, "--", color=ORANGE, lw=1.4, zorder=2)
ax.plot(t, y_u, "s", color=ORANGE, ms=5.5, mec="black", mew=0.5, zorder=3,
        label="all cells (unconditioned)")
ax.plot(t, y_s, "-.", color=GREEN, lw=1.4, zorder=2)
ax.plot(t, y_s, "^", color=GREEN, ms=6.0, mec="black", mew=0.5, zorder=3,
        label="within cell state")
ax.plot(t, y_w, "-", color=BLUE, lw=1.8, zorder=4)
ax.plot(t, y_w, "o", color=BLUE, ms=6.5, mec="black", mew=0.5, zorder=5,
        label="within timepoint  (the score in the barplot)")
for yy, cc in ((y_w, BLUE), (y_u, ORANGE), (y_s, GREEN)):
    ax.plot([WORKFLOW_T], [yy[t == WORKFLOW_T][0]], "*", color=cc, ms=17,
            mec="black", mew=0.7, zorder=6)
ax.set_xscale("log"); ax.set_xlim(*XLIM)
lo = min(y_w.min(), y_u.min(), y_s.min()); hi = max(y_w.max(), y_u.max(), y_s.max())
ax.set_ylim(lo - 0.035 * (hi - lo), hi + 0.22 * (hi - lo))   # headroom for the anchor label
ax.set_ylabel("Batch Average Silhouette Width\n(higher = datasets better mixed)", fontsize=10.5)
ax.grid(alpha=0.25); ax.tick_params(labelsize=9); ax.tick_params(axis="x", labelbottom=False)
ax.legend(loc="lower left", fontsize=9.0, frameon=True, framealpha=0.95, edgecolor="0.8",
          handletextpad=0.5, borderpad=0.5)
# the declared threshold is carried by a LINE, capped short of its own label (rule: a rule must
# not run through the glyphs it names)
ax.axvline(WORKFLOW_T, color=ANCHOR, lw=1.2, ls="--", ymax=0.885, zorder=1)
ax.text(WORKFLOW_T, 0.962, f"finalised workflow:  t = {WORKFLOW_T}",
        transform=blended_transform_factory(ax.transData, ax.transAxes),
        ha="center", va="top", fontsize=9.5, fontweight="bold")
ax.text(0.030, 0.885, "more\nfiltering", transform=ax.transAxes,
        ha="center", va="top", fontsize=8.5, color=ANCHOR)
ax.text(0.905, 0.885, "less\nfiltering", transform=ax.transAxes,
        ha="center", va="top", fontsize=8.5, color=ANCHOR)
ax.annotate("no genes filtered", xy=(t[-1], y_u[-1]), xytext=(-10, 30),
            textcoords="offset points", ha="right", va="bottom", fontsize=8.5, color=ANCHOR,
            arrowprops=dict(arrowstyle="-", lw=0.8, color=ANCHOR, shrinkA=0, shrinkB=4))

# second x axis: what each threshold costs in genes
TICKS = [0.001, 0.005, 0.01, 0.03, 0.1, 0.3]
excl = dict(zip(R.threshold, R.n_excluded_pool))
pct = lambda v: (f"{v:.0f}%" if v >= 1 else f"{v:.1f}%")
tx = ax.twiny(); tx.set_xscale("log"); tx.set_xlim(*XLIM)
tx.set_xticks(TICKS); tx.set_xticklabels([pct(100 * excl[v] / POOL) for v in TICKS], fontsize=8.5)
tx.set_xlabel(f"genes removed from the {POOL:,}-gene pool", fontsize=9.5, labelpad=4)
tx.tick_params(length=3)

# ---- bottom row: the embedding at five of the swept thresholds -----------------------------
UM_T = [float(v) for v in U_T]
assert WORKFLOW_T in UM_T, "the chosen threshold must be one of the shown UMAPs"
# the five are marked on panel a's own axis so each UMAP can be traced to its score
for v in UM_T:
    ax.plot([v], [0.0], marker="v", color=ANCHOR, ms=6, clip_on=False,
            transform=blended_transform_factory(ax.transData, ax.transAxes), zorder=7)
ywd = dict(zip(R.threshold.round(6), y_w))
for i, (axu, key) in enumerate(zip(uaxes, U_T)):
    X = U[f"aligned_{key}"]
    for d in UDS:
        m = U_DS == d
        axu.scatter(X[m, 0], X[m, 1], s=0.7, linewidths=0, color=DSCOL[d],
                    zorder=-1 if d == "Zhou2019" else 1, rasterized=True)
    xp, yp = 0.03 * np.ptp(X[:, 0]), 0.03 * np.ptp(X[:, 1])
    axu.set_xlim(X[:, 0].min() - xp, X[:, 0].max() + xp)
    axu.set_ylim(X[:, 1].min() - yp, X[:, 1].max() + yp)
    axu.set_xticks([]); axu.set_yticks([])
    chosen = float(key) == WORKFLOW_T
    for sp_ in axu.spines.values():
        sp_.set_color("black" if chosen else "0.7")
        sp_.set_linewidth(1.6 if chosen else 0.8)
    axu.set_title(f"t = {key}" + ("   (workflow)" if chosen else ""),
                  fontsize=8.5, fontweight="bold" if chosen else "normal", pad=3)
    axu.text(0.5, -0.045, f"batch ASW {ywd[round(float(key), 6)]:.3f}",
             transform=axu.transAxes, ha="center", va="top", fontsize=7.2, color="0.3")
# placed provisionally; moved below the UMAP value labels once they have been measured, since
# an equal-aspect axes does not fill its slot and its bottom edge is not known in advance
rowcap = fig.text(0.5, 0.20, "ESFS embedding at five thresholds, coloured by dataset   "
                  "(rigidly rotated onto the t = 0.01 panel; UMAP axes carry no units)",
                  ha="center", va="top", fontsize=8.5)
ax.set_xlabel("ESS batch-gene filter threshold  t      "
              "(a gene is excluded when its ESS against any dataset exceeds t)", fontsize=10.5)
ax.tick_params(axis="x", labelbottom=True)

# ---- titles and caption, every number taken from the arrays plotted above -------------------
T1 = "Tightening the ESS batch-gene filter improves dataset mixing"
T2 = (f"within timepoint: batch ASW {v_nofilter:.3f} unfiltered \u2192 {v_work:.3f} at the "
      f"workflow's t = {WORKFLOW_T} \u2192 {y_w[i_w]:.3f} at t = {t[i_w]:g}   "
      f"(Spearman \u03c1 = {rho:.2f} over {len(t)} thresholds, p = {pval:.0e})")
for j, (txt, fs, fw) in enumerate(((T1, 14.5, "bold"), (T2, 9.8, "normal"))):
    fit_text(fig, 0.5, 0.984 - j * 0.038, txt, fs, ha="center", va="top", fontweight=fw)
CAP = [f"ESFS conditions only: top 750 seurat_v3 HVGs from the {POOL:,}-gene pool after "
       f"exclusion, normalise + scale + log2, correlation distance. Scored in that same "
       f"correlation geometry (cells z-scored).",
       f"Spearman \u03c1 against threshold: within timepoint {rho:.2f} (p = {pval:.0e}), "
       f"within cell state {rho_s:.2f} (p = {pval_s:.0e}). {reversals} of {len(t)-1} "
       f"within-timepoint steps move the other way, so neither trend is strictly monotone.",
       f"Best value of each series: within timepoint {y_w[i_w]:.3f} at t = {t[i_w]:g}, within "
       f"cell state {y_s[i_s]:.3f} at t = {t[i_s]:g}, all cells {y_u[i_u]:.3f} at "
       f"t = {t[i_u]:g} \u2014 the declared threshold is the maximum of the unconditioned "
       f"score only.",
       f"At t = {WORKFLOW_T} the gene set is exactly the published ES_GSS 750; at t = {t[0]:g} "
       f"only {int(R.n_in_published[0])} of those genes survive, with no filter "
       f"{int(R.n_in_published.values[-1])}. Swept t \u2265 {t[0]:g}: below it fewer than 775 "
       f"genes remain and 750 is no longer a free choice."]
for j, line in enumerate(CAP):
    fit_text(fig, 0.5, 0.093 - j * 0.0235, line, 7.8, ha="center", va="top", color="0.25")
dleg = fig.legend(handles=[plt.Line2D([], [], marker="o", ls="", ms=4.5, color=DSCOL[d],
                                      label=d) for d in UDS],
                  loc="lower center", bbox_to_anchor=(0.5, 0.108), ncol=len(UDS), fontsize=7.2,
                  frameon=False, handletextpad=0.25, columnspacing=1.1)

# All geometry checks run against THIS draw, at the figure's own dpi. Measuring after
# savefig(dpi=300) reads back positions that the 300-dpi draw left cached on the axis-label
# artists, so every box comes out 3x too large and the assertions fire on nothing.
fig.canvas.draw()
_r = fig.canvas.get_renderer()
# Equal aspect by padding the limits, not by shrinking the axes: set_aspect("equal") leaves
# each panel a different size, so the row's titles and value labels land at five different
# heights. Expanding the short axis about its centre to the slot's own ratio keeps every
# embedding isotropic AND every box identical.
for axu in uaxes:
    pos = axu.get_position()
    want = (pos.width * fig.get_figwidth()) / (pos.height * fig.get_figheight())
    (x0, x1), (y0, y1) = axu.get_xlim(), axu.get_ylim()
    sx, sy = x1 - x0, y1 - y0
    if sx / sy < want:
        cx, half = (x0 + x1) / 2, want * sy / 2
        axu.set_xlim(cx - half, cx + half)
    else:
        cy, half = (y0 + y1) / 2, sx / want / 2
        axu.set_ylim(cy - half, cy + half)
fig.canvas.draw()
_ubot = min(o.get_window_extent(_r).y0 for a_ in uaxes for o in a_.texts)
rowcap.set_y((_ubot - 9) / fig.bbox.height)
_fs = ax.xaxis.label.get_fontsize()
while _fs > 6 and ax.xaxis.label.get_window_extent(_r).width > 0.96 * fig.bbox.width:
    _fs -= 0.25; ax.xaxis.label.set_fontsize(_fs)
# ---- self-checks: the drawn claim must match the drawn data ---------------------------------
rec = dict(n_thresholds=int(len(t)), spearman_rho=float(rho), spearman_p=float(pval),
           reversals=reversals, within_tp_nofilter=v_nofilter, within_tp_workflow=v_work,
           within_tp_argmax_t=float(t[i_w]), within_tp_max=float(y_w[i_w]),
           uncond_argmax_t=float(t[i_u]), uncond_max=float(y_u[i_u]),
           spearman_rho_state=float(rho_s), spearman_p_state=float(pval_s),
           state_nofilter=float(y_s[-1]), state_workflow=float(y_s[t == WORKFLOW_T][0]),
           state_argmax_t=float(t[i_s]), state_max=float(y_s[i_s]))
assert f"{rec['within_tp_nofilter']:.3f}" in T2 and f"{rec['within_tp_workflow']:.3f}" in T2
assert f"{rec['within_tp_max']:.3f}" in T2 and f"{rec['within_tp_argmax_t']:g}" in T2
assert f"{rho:.2f}" in T2 and str(reversals) in CAP[1] and f"{rho_s:.2f}" in CAP[1]
assert rho_s < 0, "C4: the cell-state series does not share the direction the title claims"
assert 0 < i_u < len(t) - 1, "C3: the unconditioned maximum is not interior to the sweep"
assert t[i_u] == WORKFLOW_T, "C3: the unconditioned maximum is not at the declared threshold"
assert f"{y_s[i_s]:.3f}" in CAP[2] and f"{t[i_s]:g}" in CAP[2]
assert rho < 0, "title claims tightening improves mixing; rho is not negative"
assert rec["within_tp_argmax_t"] < WORKFLOW_T, "optimum is not at a tighter threshold"
assert f"{y_u[i_u]:.3f}" in CAP[2] and f"{t[i_u]:g}" in CAP[2]
json.dump(rec, open(out("ESS_Threshold_Sweep_Record.json"), "w"), indent=1)

# every text object must sit inside its own axes, and inside the figure
r = fig.canvas.get_renderer()
# the UMAP value labels sit just below their own axes by design, so only panel a is checked
# for containment; everything is checked against the figure and against every other label.
for ax_ in (ax,):
    ab = ax_.get_window_extent(r)
    for txt in ax_.texts:
        st = txt.get_text().strip()
        if not (st and txt.get_visible()):
            continue
        tb = txt.get_window_extent(r)
        assert ab.contains(tb.x0, tb.y0) and ab.contains(tb.x1, tb.y1), f"outside axes: {st[:40]}"
fb = fig.bbox
ulab = [o for a_ in uaxes for o in list(a_.texts) + [a_.title]]
for txt in fig.texts + ax.texts + ulab + [ax.xaxis.label, tx.xaxis.label, ax.yaxis.label]:
    st = txt.get_text().strip()
    if not st:
        continue
    tb = txt.get_window_extent(r)
    assert tb.x0 >= -1 and tb.x1 <= fb.x1 + 1 and tb.y0 >= -1 and tb.y1 <= fb.y1 + 1, \
        f"outside figure: {st[:50]}"
# text-vs-text overlap scan
boxes = [(o.get_text()[:30], o.get_window_extent(r))
         for o in fig.texts + ax.texts + ulab + [ax.xaxis.label, tx.xaxis.label]
         if o.get_text().strip()]
for i in range(len(boxes)):
    for j in range(i + 1, len(boxes)):
        (n1, b1), (n2, b2) = boxes[i], boxes[j]
        if b1.overlaps(b2):
            raise AssertionError(f"text overlap: {n1!r} / {n2!r}")
fig.savefig(out("Figure_Panels", "ESS_Threshold_Summary.png"), dpi=300, facecolor="white")
print("CHECKS PASSED")
print(json.dumps(rec, indent=1))
print("wrote Outputs/Figure_Panels/ESS_Threshold_Summary.png")

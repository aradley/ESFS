"""Dataset mixing against the threshold of ES batch gene filtering, at print size.

  A  batch ASW against the threshold t, three conditionings, with the percentage of the
     16,527-gene pool removed on the top axis
  B  the embedding at five thresholds coloured by dataset, rigidly rotated onto t = 0.01

Claims, stated before drawing; every number in the title is recomputed from the drawn series
and asserted at the end:
  C1  Within-timepoint batch ASW improves as the threshold tightens: Spearman rho between t and
      batch_ASW_within_tp over the 18 swept thresholds is negative, and the number of adjacent
      steps that move the other way is counted and reported (so "improves" is not a shape word).
  C2  The workflow's t = 0.01 is not the within-timepoint optimum: the best value sits at a
      tighter threshold, read off the drawn data.
  C3  The unconditioned batch ASW peaks inside the swept range, at the workflow's t = 0.01.
  C4  Within cell state the direction is the same (its own rho is negative).

The numbers are also checked against ESS_Threshold_Sweep_Record.json, the record written by
Comparisons/12_ESS_Threshold_Summary.py from the same data.

Reads   ESS_Threshold_Sweep.csv, ESS_Threshold_UMAPs.npz, ESS_Threshold_Sweep_Record.json
Writes  Figure_Panels/ESS_Threshold_Panel.png, ESS_Threshold_Panel_Geometry.json, ESS_Threshold_Panel_Record.json
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from workflow_paths import data, result, out
import os, json, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
from scipy.stats import spearmanr
from matplotlib.transforms import blended_transform_factory, Bbox
import manuscript_style as S
import matplotlib.pyplot as plt

R = pd.read_csv(result("ESS_Threshold_Sweep.csv")).sort_values("threshold").reset_index(drop=True)
U = np.load(result("ESS_Threshold_UMAPs.npz"), allow_pickle=True)
U_DS = U["dataset"].astype(str)
U_T = [f"{v:g}" for v in U["thresholds"]]
WORKFLOW_T, POOL, N_TOP, MIN_FREE = 0.01, 16527, 750, 775
UDS = sorted(set(U_DS))
DSCOL = {d: S.DARK24_NO_BLACK[i % len(S.DARK24_NO_BLACK)] for i, d in enumerate(UDS)}
BLUE, ORANGE, GREEN, ANCHOR = S.OKABE["blue"], S.OKABE["orange"], S.OKABE["green"], S.OKABE["anchor"]

t = R.threshold.values
y_w, y_u, y_s = R.batch_ASW_within_tp.values, R.batch_ASW.values, R.batch_ASW_within_state.values
rho, pval = spearmanr(t, y_w)
rho_s, pval_s = spearmanr(t, y_s)
reversals = int(np.sum(np.diff(y_w[::-1]) < 0))      # steps, tightening, that LOWER the score
i_w, i_u, i_s = int(np.argmax(y_w)), int(np.argmax(y_u)), int(np.argmax(y_s))
v_nofilter, v_work = float(y_w[-1]), float(y_w[t == WORKFLOW_T][0])
excl = dict(zip(R.threshold, R.n_excluded_pool))

S.setup()
fig = plt.figure(figsize=(S.WIDTH_IN, 4.42))
ax = S.axes_in(fig, 0.66, 1.75)
uaxes = S.umap_row(fig, 2.92, 1.10)

# ---- A: batch ASW against threshold -------------------------------------------------------
ax.axvspan(S.XLIM[0], t.min(), color="#EEEEEE", lw=0, zorder=0)
ax.plot(t, y_u, "--", color=ORANGE, lw=1.0, zorder=2)
ax.plot(t, y_u, "s", color=ORANGE, ms=3.6, mec="black", mew=0.35, zorder=3, label="all cells")
ax.plot(t, y_s, "-.", color=GREEN, lw=1.0, zorder=2)
ax.plot(t, y_s, "^", color=GREEN, ms=4.0, mec="black", mew=0.35, zorder=3, label="within cell state")
ax.plot(t, y_w, "-", color=BLUE, lw=1.3, zorder=4)
ax.plot(t, y_w, "o", color=BLUE, ms=4.0, mec="black", mew=0.35, zorder=5, label="within timepoint")
for yy, cc in ((y_w, BLUE), (y_u, ORANGE), (y_s, GREEN)):
    ax.plot([WORKFLOW_T], [yy[t == WORKFLOW_T][0]], "*", color=cc, ms=10, mec="black", mew=0.5, zorder=6)
ax.set_xscale("log"); ax.set_xlim(*S.XLIM)
lo, hi = min(y_w.min(), y_u.min(), y_s.min()), max(y_w.max(), y_u.max(), y_s.max())
ax.set_ylim(lo - 0.05 * (hi - lo), hi + 0.20 * (hi - lo))
ax.set_ylabel("batch ASW, dataset as batch\n(higher = better mixed)", fontsize=S.FS["label"])
ax.grid(alpha=0.25, lw=0.4)
ax.legend(loc="lower left", fontsize=S.FS["legend"], frameon=True, framealpha=0.95,
          edgecolor="0.8", handletextpad=0.4, borderpad=0.4, ncol=3, columnspacing=1.0)
ax.axvline(WORKFLOW_T, color=ANCHOR, lw=0.9, ls="--", ymin=0.13, ymax=0.865, zorder=1)
ax.text(WORKFLOW_T, 0.965, f"workflow t = {WORKFLOW_T:g}",
        transform=blended_transform_factory(ax.transData, ax.transAxes),
        ha="center", va="top", fontsize=S.FS["anchor"], fontweight="bold")
ax.set_xlabel("ESS batch-gene filter threshold t   (a gene is excluded when its ESS against "
              "any dataset exceeds t)", fontsize=S.FS["label"], labelpad=2)
tx = ax.twiny(); tx.set_xscale("log"); tx.set_xlim(*S.XLIM)
tx.set_xticks(S.TICKS_TOP)
tx.set_xticklabels([S.pct(100 * excl[v] / POOL) for v in S.TICKS_TOP], fontsize=S.FS["tick"])
tx.set_xlabel(f"genes removed from the {POOL:,}-gene pool", fontsize=S.FS["label"], labelpad=3)
tx.tick_params(length=2.5)
tx.minorticks_off()

# ---- B: the embedding at five thresholds ----------------------------------------------------
UM_T = [float(v) for v in U_T]
assert WORKFLOW_T in UM_T
for v in UM_T:
    ax.plot([v], [0.0], marker="v", color=ANCHOR, ms=4, clip_on=False,
            transform=blended_transform_factory(ax.transData, ax.transAxes), zorder=7)
ywd = dict(zip(R.threshold.round(6), y_w))
for axu, key in zip(uaxes, U_T):
    X = U[f"aligned_{key}"]
    for d in UDS:
        m = U_DS == d
        axu.scatter(X[m, 0], X[m, 1], s=0.25, linewidths=0, color=DSCOL[d],
                    zorder=-1 if d == "Zhou2019" else 1, rasterized=True)
    S.pad_equal(axu, X)
    chosen = float(key) == WORKFLOW_T
    for sp_ in axu.spines.values():
        sp_.set_color("black" if chosen else "0.7"); sp_.set_linewidth(1.1 if chosen else 0.6)
    axu.set_title(f"t = {key}" + ("  (workflow)" if chosen else ""), fontsize=S.FS["anchor"],
                  fontweight="bold" if chosen else "normal", pad=2)
    axu.text(0.5, -0.03, f"within-timepoint ASW {ywd[round(float(key), 6)]:.3f}",
             transform=axu.transAxes, ha="center", va="top", fontsize=S.FS["small"], color="0.3")
fig.legend(handles=[plt.Line2D([], [], marker="o", ls="", ms=3.2, color=DSCOL[d], label=d)
                    for d in UDS], loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=len(UDS),
           fontsize=S.FS["legend"], frameon=False, handletextpad=0.15, columnspacing=0.9)

# ---- title, every number from the arrays drawn above ----------------------------------------
T1 = ("Human preimplantation embryo, 8 datasets: tightening the ESS batch-gene filter "
      "improves dataset mixing")
T2 = (f"within timepoint: batch ASW {v_nofilter:.3f} with no filter, {v_work:.3f} at "
      f"t = {WORKFLOW_T:g}, {y_w[i_w]:.3f} at t = {t[i_w]:g}  (Spearman ρ = {rho:.2f} over "
      f"{len(t)} thresholds, {reversals} of {len(t) - 1} steps reverse)")
title = fig.text(0.5, 1 - 0.05 / fig.get_figheight(), T1, ha="center", va="top",
         fontsize=S.FS["title"], fontweight="bold")
fig.text(0.5, 1 - 0.22 / fig.get_figheight(), T2, ha="center", va="top", fontsize=S.FS["anchor"])

# ---- self-checks ---------------------------------------------------------------------------
rec = dict(n_thresholds=int(len(t)), spearman_rho=float(rho), spearman_p=float(pval),
           reversals=reversals, within_tp_nofilter=v_nofilter, within_tp_workflow=v_work,
           within_tp_argmax_t=float(t[i_w]), within_tp_max=float(y_w[i_w]),
           uncond_argmax_t=float(t[i_u]), uncond_max=float(y_u[i_u]),
           uncond_nofilter=float(y_u[-1]), uncond_workflow=float(y_u[t == WORKFLOW_T][0]),
           spearman_rho_state=float(rho_s), spearman_p_state=float(pval_s),
           state_nofilter=float(y_s[-1]), state_workflow=float(y_s[t == WORKFLOW_T][0]),
           state_argmax_t=float(t[i_s]), state_max=float(y_s[i_s]),
           pct_removed_workflow=100 * excl[WORKFLOW_T] / POOL,
           pct_removed_tightest=100 * excl[t.min()] / POOL, tightest_t=float(t.min()),
           n_published_kept_tightest=int(R.n_in_published.iloc[0]),
           n_published_kept_nofilter=int(R.n_in_published.iloc[-1]),
           gain_workflow_within_tp=float((v_work - v_nofilter) / (y_w[i_w] - v_nofilter)),
           n_excluded_workflow=int(excl[WORKFLOW_T]), pool=POOL)
for v in (v_nofilter, v_work, y_w[i_w]):
    assert f"{v:.3f}" in T2
assert f"t = {t[i_w]:g}" in T2 and f"{rho:.2f}" in T2 and f"{reversals} of" in T2
assert rho < 0, "C1: rho is not negative"
assert rec["within_tp_argmax_t"] < WORKFLOW_T, "C2: optimum is not at a tighter threshold"
assert 0 < i_u < len(t) - 1 and t[i_u] == WORKFLOW_T, "C3: unconditioned peak is not interior at 0.01"
assert rho_s < 0, "C4: within-cell-state rho is not negative"
# the record must agree with the record written by Comparisons/12_ESS_Threshold_Summary.py
orig = json.load(open(result("ESS_Threshold_Sweep_Record.json")))
for k, v in orig.items():
    assert abs(rec[k] - v) < 1e-9, f"{k}: {rec[k]} vs sweep record {v}"
r = S.check_text(fig)
S.write_geometry(out("ESS_Threshold_Panel_Geometry.json"), fig,
                 {"A": Bbox.union([title.get_window_extent(r), ax.get_tightbbox(r),
                                   tx.get_tightbbox(r)]),
                  "B": uaxes[0].get_tightbbox(r)}, r)
json.dump(rec, open(out("ESS_Threshold_Panel_Record.json"), "w"), indent=1)
fig.savefig(out("Figure_Panels", "ESS_Threshold_Panel.png"), dpi=S.DPI, facecolor="white")
print("CHECKS PASSED")
print(json.dumps(rec, indent=1))
print("wrote Outputs/Figure_Panels/ESS_Threshold_Panel.png")

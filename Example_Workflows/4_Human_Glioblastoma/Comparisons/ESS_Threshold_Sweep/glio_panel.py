"""Drawing and claim bookkeeping for the glioblastoma threshold figure.

Used for both renders of 05_Plot_Glioblastoma_Threshold.py, the published panel and the version
with footnote lines, so the two cannot drift apart. Neither the claims nor the numbers are decided
here: numbers() reads every quantity off the arrays that draw() plots, and 05 asserts its own
titles and footnotes against them.

Inputs: ESS_Threshold_Sweep.csv and _PerProgram.csv (04_Merge_Sweep.py),
ESS_Threshold_UMAPs.npz (03_Threshold_UMAPs.py), Sweep_Gene_Sets.npz (01).
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from workflow_paths import data, result, out
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from matplotlib.transforms import blended_transform_factory, Bbox
import matplotlib.pyplot as plt
import manuscript_style as S

SW = "ESS_Threshold_Sweep"          # sub-folder that holds the sweep's files
WORKFLOW_T, N_TOP = 0.01, 6000
PROGRAMS = ["Radial glia", "Reactive immune", "Regional NPC", "Regional OPC", "Reactive hypoxia"]
ORANGE, GREEN, VERM, GREY, ANCHOR = (S.OKABE["orange"], S.OKABE["green"], S.OKABE["vermillion"],
                                     "#8C8C8C", S.OKABE["anchor"])
SHADE = "#F6E3D8"            # thresholds tighter than the mixing peak


def load():
    R = pd.read_csv(result(SW, "ESS_Threshold_Sweep.csv")).sort_values("threshold").reset_index(drop=True)
    P = pd.read_csv(result(SW, "ESS_Threshold_Sweep_PerProgram.csv"))
    U = np.load(result(SW, "ESS_Threshold_UMAPs.npz"), allow_pickle=True)
    G = np.load(result(SW, "Sweep_Gene_Sets.npz"), allow_pickle=True)
    return R, P, U, G


def numbers(R, P):
    """Every number a title or caption may quote, read off the drawn series."""
    t = R.threshold.values
    a, al, i6, a6, itc = (R.batch_ASW.values, R.batch_ASW_within_label.values,
                          R.I_tc_top6000.values, R.batch_ASW_top6000.values, R.I_tc.values)
    k = int(np.argmax(a))
    w = int(np.where(t == WORKFLOW_T)[0][0])
    # the loosest threshold from which every tighter step lowers I_tc. t is ascending, so
    # lowered[s] is True when tightening from t[s+1] to t[s] lowers I_tc; count the unbroken run
    # of such steps upward from the tightest threshold
    lowered = np.diff(itc) > 0
    fall_from = 0
    while fall_from < len(lowered) and lowered[fall_from]:
        fall_from += 1                # I_tc falls at every step from t[fall_from] down to t[0]
    E = P[P.space == "ES_GSS"].pivot(index="threshold", columns="program", values="I_tc").loc[t]
    loose = t >= t[fall_from]
    n = dict(
        n_t=len(t), t_min=float(t.min()), t_max=float(t.max()),
        asw_nofilter=float(a[-1]), asw_workflow=float(a[w]), asw_peak=float(a[k]), t_peak=float(t[k]),
        n_tighter_than_peak=int(k), asw_tighter_max=float(a[:k].max()) if k else np.nan,
        gain_workflow=float((a[w] - a[-1]) / (a[k] - a[-1])),
        t_peak_label=float(t[int(np.argmax(al))]), asw_label_peak=float(al.max()),
        asw_label_nofilter=float(al[-1]), asw_label_workflow=float(al[w]),
        itc_nofilter=float(itc[-1]), itc_workflow=float(itc[w]), itc_tightest=float(itc[0]),
        itc_keep_workflow=float(itc[w] / itc[-1]), itc_keep_tightest=float(itc[0] / itc[-1]),
        t_fall_from=float(t[fall_from]), n_fall_steps=int(fall_from),
        itc_loose_lo=float(itc[loose].min()), itc_loose_hi=float(itc[loose].max()),
        rho_itc=float(spearmanr(t, itc)[0]), rho_itc6=float(spearmanr(t, i6)[0]),
        rho_asw=float(spearmanr(t, a)[0]),
        itc6_nofilter=float(i6[-1]), itc6_tightest=float(i6[0]),
        t_peak6=float(t[int(np.argmax(a6))]), asw6_peak=float(a6.max()), asw6_nofilter=float(a6[-1]),
        n_programs_falling=int(np.sum(E.iloc[0].values < E.iloc[-1].values)),
        pct_removed_workflow=float(R.pct_excluded_pool[w]), pct_removed_tightest=float(R.pct_excluded_pool[0]),
        pct_removed_peak=float(R.pct_excluded_pool[k]),
        n_gss_min=int(R.n_gss.min()), n_gss_max=int(R.n_gss.max()),
        anchor_min=float(R.anchor_share.min()), n_spots=int(R.n_spots.iloc[0]),
        null_sd_max=float(P.null_tc_sd.max()), null_mean_absmax=float(P.null_tc_mean.abs().max()))
    return n


def draw(fig, top_in, R, P, U, G, umap_top_in=None):
    """Both threshold axes and the UMAP row; returns the axes and the sub-panel boxes."""
    t = R.threshold.values
    a, al, a6 = R.batch_ASW.values, R.batch_ASW_within_label.values, R.batch_ASW_top6000.values
    itc, i6 = R.I_tc.values, R.I_tc_top6000.values
    N = numbers(R, P)
    POOL = int(G["pool"])
    ess_max = G["ess_max"]

    ax = S.axes_in(fig, top_in, 1.75)
    bx = S.axes_in(fig, top_in + 1.83, 1.05)
    for x_ in (ax, bx):
        x_.set_xscale("log"); x_.set_xlim(*S.XLIM)
        x_.axvspan(S.XLIM[0], t.min(), color="#EEEEEE", lw=0, zorder=0)
        x_.axvspan(t.min(), N["t_peak"], color=SHADE, lw=0, zorder=0)
        x_.grid(alpha=0.25, lw=0.4)
        x_.axvline(WORKFLOW_T, color=ANCHOR, lw=0.9, ls="--", zorder=1)
    ax.tick_params(axis="x", labelbottom=False)

    # ---- batch ASW -----------------------------------------------------------------------
    ax.plot(t, a6, ":", color=GREY, lw=0.9, zorder=2)
    ax.plot(t, a6, "s", mfc="white", mec=GREY, mew=0.6, ms=3.2, zorder=2,
            label="all 6000 genes (no cluster chosen)")
    ax.plot(t, al, "-.", color=GREEN, lw=1.0, zorder=3)
    ax.plot(t, al, "^", color=GREEN, ms=4.0, mec="black", mew=0.35, zorder=3,
            label="within program label")
    ax.plot(t, a, "--", color=ORANGE, lw=1.3, zorder=4)
    ax.plot(t, a, "s", color=ORANGE, ms=3.8, mec="black", mew=0.35, zorder=5, label="all spots")
    for yy, cc in ((a, ORANGE), (al, GREEN)):
        ax.plot([WORKFLOW_T], [yy[t == WORKFLOW_T][0]], "*", color=cc, ms=10, mec="black",
                mew=0.5, zorder=6)
    lo, hi = min(a.min(), al.min(), a6.min()), max(a.max(), al.max(), a6.max())
    ax.set_ylim(lo - 0.42 * (hi - lo), hi + 0.24 * (hi - lo))
    ax.set_ylabel("batch ASW, tumour as batch\n(higher = better mixed)", fontsize=S.FS["label"])
    ax.legend(loc="lower left", fontsize=S.FS["legend"], frameon=True, framealpha=0.95,
              edgecolor="0.8", handletextpad=0.4, borderpad=0.4, ncol=3, columnspacing=1.0,
              bbox_to_anchor=(0.215, 0.0))
    tr = blended_transform_factory(ax.transData, ax.transAxes)
    ax.text(WORKFLOW_T * 1.07, 0.965, f"workflow t = {WORKFLOW_T:g}", transform=tr, ha="left",
            va="top", fontsize=S.FS["anchor"], fontweight="bold")
    ax.annotate(f"mixing peak, t = {N['t_peak']:g}", xy=(N["t_peak"], N["asw_peak"]),
                xytext=(N["t_peak"] / 1.9, N["asw_peak"] + 0.14 * (hi - lo)), textcoords="data",
                ha="right", va="center", fontsize=S.FS["small"], color=ANCHOR,
                arrowprops=dict(arrowstyle="-", lw=0.6, color=ANCHOR, shrinkA=1, shrinkB=3))
    ax.text(np.sqrt(S.XLIM[0] * t.min()), 0.60, f"fewer than\n{N_TOP:,} genes\nremain",
            transform=tr, ha="center", va="center", fontsize=S.FS["small"], color="0.45")
    ax.annotate("no genes filtered", xy=(t[-1], a[-1]), xytext=(-6, -12),
                textcoords="offset points", ha="right", va="top", fontsize=S.FS["small"],
                color=ANCHOR, arrowprops=dict(arrowstyle="-", lw=0.6, color=ANCHOR, shrinkA=0, shrinkB=3))

    # top axis: genes removed, read off the pool's own max-over-tumours ESS
    tx = ax.twiny(); tx.set_xscale("log"); tx.set_xlim(*S.XLIM)
    tx.set_xticks(S.TICKS_TOP)
    tx.set_xticklabels([S.pct(100 * float(np.sum(ess_max > v)) / POOL) for v in S.TICKS_TOP],
                       fontsize=S.FS["tick"])
    tx.set_xlabel(f"genes removed from the {POOL:,}-gene pool", fontsize=S.FS["label"], labelpad=3)
    tx.tick_params(length=2.5); tx.minorticks_off()

    # ---- program structure (tumour-centred Moran's I) -----------------------------------------
    E = P[P.space == "ES_GSS"].pivot(index="threshold", columns="program", values="I_tc").loc[t]
    for j, p in enumerate(PROGRAMS):
        bx.plot(t, E[p].values, "-", color=VERM, lw=0.6, alpha=0.35, zorder=2,
                label="each of the five programs" if j == 0 else None)
    bx.plot(t, i6, ":", color=GREY, lw=0.9, zorder=3)
    bx.plot(t, i6, "o", mfc="white", mec=GREY, mew=0.6, ms=3.2, zorder=3,
            label="all 6000 genes (no cluster chosen)")
    bx.plot(t, itc, "-", color=VERM, lw=1.3, zorder=4)
    bx.plot(t, itc, "o", color=VERM, ms=4.0, mec="black", mew=0.35, zorder=5,
            label="mean of the five programs")
    bx.plot([WORKFLOW_T], [itc[t == WORKFLOW_T][0]], "*", color=VERM, ms=10, mec="black",
            mew=0.5, zorder=6)
    bx.axhline(0, color="black", lw=0.5, zorder=1)
    top_ = float(np.nanmax(E.values))
    bx.set_ylim(-0.04, top_ * 1.08)
    bx.set_ylabel("program structure\n(Moran's I, tumour-centred)", fontsize=S.FS["label"])
    bx.legend(loc="upper left", fontsize=S.FS["legend"], frameon=True, framealpha=0.95,
              edgecolor="0.8", handletextpad=0.4, borderpad=0.4, ncol=1)
    bx.set_xlabel("ESS batch-gene filter threshold t   (a gene is excluded when its ESS against "
                  "any tumour exceeds t)", fontsize=S.FS["label"], labelpad=2)

    # ---- UMAP row --------------------------------------------------------------------------
    U_T = [f"{v:g}" for v in U["thresholds"]]
    TUM = U["tumour"].astype(str)
    UT = sorted(set(TUM))
    COL = {d: S.DARK24_NO_BLACK[i % len(S.DARK24_NO_BLACK)] for i, d in enumerate(UT)}
    uaxes = S.umap_row(fig, umap_top_in if umap_top_in else top_in + 3.42, 1.10)
    for v in [float(x) for x in U_T]:
        bx.plot([v], [0.0], marker="v", color=ANCHOR, ms=4, clip_on=False,
                transform=blended_transform_factory(bx.transData, bx.transAxes), zorder=7)
    av = dict(zip(R.threshold.round(6), a)); iv = dict(zip(R.threshold.round(6), itc))
    order = np.random.default_rng(0).permutation(len(TUM))   # no tumour drawn wholly on top
    for axu, key in zip(uaxes, U_T):
        X = U[f"aligned_{key}"]
        axu.scatter(X[order, 0], X[order, 1], s=0.12, linewidths=0,
                    c=[COL[d] for d in TUM[order]], rasterized=True)
        S.pad_equal(axu, X)
        chosen = float(key) == WORKFLOW_T
        for sp_ in axu.spines.values():
            sp_.set_color("black" if chosen else "0.7"); sp_.set_linewidth(1.1 if chosen else 0.6)
        lab = f"t = {key}" + ("  (workflow)" if chosen else "") + \
              ("  (no filter)" if float(key) >= ess_max.max() else "")
        axu.set_title(lab, fontsize=S.FS["anchor"], fontweight="bold" if chosen else "normal", pad=2)
        k6 = round(float(key), 6)
        axu.text(0.5, -0.03, f"ASW {av[k6]:.3f}, I_tc {iv[k6]:.2f}", transform=axu.transAxes,
                 ha="center", va="top", fontsize=S.FS["small"], color="0.3")
    short = lambda s: s.replace("#", "").replace("_ST", "")
    H = fig.get_figheight()
    umap_bottom_in = H * (1 - uaxes[0].get_position().y0)
    leg = fig.legend(handles=[plt.Line2D([], [], marker="o", ls="", ms=3.2, color=COL[d],
                                         label=short(d)) for d in UT],
                     loc="upper center", ncol=8, fontsize=S.FS["legend"], frameon=False,
                     handletextpad=0.15, columnspacing=0.9,
                     bbox_to_anchor=(0.5, 1 - (umap_bottom_in + 0.15) / H))
    return dict(ax=ax, bx=bx, tx=tx, uaxes=uaxes, legend=leg, numbers=N)


def sub_boxes(D, title, r):
    """Boxes the panel letters are aligned to: the title and mixing axes, the program-structure
    axes, and the UMAP row."""
    return {"mixing": Bbox.union([title.get_window_extent(r), D["ax"].get_tightbbox(r),
                                  D["tx"].get_tightbbox(r)]),
            "program_structure": D["bx"].get_tightbbox(r),
            "umaps": D["uaxes"][0].get_tightbbox(r)}

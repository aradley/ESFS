"""Glioblastoma: the threshold of ES batch gene filtering against tumour mixing and retained program
structure.

Draws two versions from one layout (glio_panel.py):
  Panel_Glioblastoma.png                 the published panel: the mixing axes, the program-structure
                                         axes and the UMAP row
  Panel_Glioblastoma_With_Footnotes.png  the same with footnote lines under the panel
and Panel_Glioblastoma_Geometry.json (the boxes of the three parts, for placing the panel letters) and
Panel_Glioblastoma_Record.json (every number the title and the caption quote).

Differences between tumours are partly real biology (tumour-specific spatial niches), so a
threshold can over-filter. The figure therefore carries a second series, retained program
structure, and its point is to show where mixing stops improving and where program structure
starts to be lost.

  mixing      batch ASW with tumour as batch (Batch_ASW.py), in the ES-GSS space the threshold
              produces, over all spots and within each spot's program label
  structure   tumour-centred Moran's I (I_tc) of the five Ravi et al. 2022 program scores on
              the k = 50 neighbour graph of the same space (Program_Autocorrelation.py), mean of
              the five, with each program drawn thin
  grey        both statistics in the all-6000-gene space, where no gene cluster is chosen, to
              show the trend is not made by the cluster-matching rule of 01_Prepare_Sweep.py

Claims, stated before drawing. Every number in the titles and footnotes is recomputed from the
drawn series (glio_panel.numbers) and asserted at the end.
  G1  Mixing stops improving: batch ASW over all spots peaks at an interior threshold t_peak,
      and every threshold tighter than t_peak scores lower than the peak. The workflow's
      t = 0.01 reaches a stated share of the gain from no filter to the peak.
  G2  Conditioning on program label does not move the peak: the within-label series peaks at
      the same threshold.
  G3  Program structure is lost as t tightens: I_tc falls at every one of at least eight
      consecutive tightening steps, down to the tightest threshold. At t = 0.01 it keeps a
      stated share of its no-filter value. All five programs end lower at the tightest t than
      with no filter.
  G4  The loss is not made by the cluster-matching rule: in the all-6000-gene arm I_tc also
      falls (Spearman rho with t positive, tightest value below half the no-filter value).

Reads:  ESS_Threshold_Sweep/ESS_Threshold_Sweep.csv and ESS_Threshold_Sweep_PerProgram.csv
        (04_Merge_Sweep.py), ESS_Threshold_UMAPs.npz (03), Sweep_Gene_Sets.npz (01)
Writes: Outputs/Figure_Panels/ESS_Threshold_Sweep/ (the two PNGs) and
        Outputs/ESS_Threshold_Sweep/ (the two JSONs)

    python Comparisons/ESS_Threshold_Sweep/05_Plot_Glioblastoma_Threshold.py
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from workflow_paths import data, result, out
import json, warnings
import numpy as np
warnings.filterwarnings("ignore")
import matplotlib.pyplot as plt
import manuscript_style as S
import glio_panel as GP

SW = GP.SW
R, P, U, G = GP.load()
N = GP.numbers(R, P)
WT = GP.WORKFLOW_T

T1 = (f"Glioblastoma, 15 tumours: tumour mixing peaks at t = {N['t_peak']:g}, program structure "
      f"falls at every step tighter than t = {N['t_fall_from']:g}")
T2 = (f"batch ASW {N['asw_nofilter']:.3f} with no filter, {N['asw_workflow']:.3f} at the workflow's "
      f"t = {WT:g}, {N['asw_peak']:.3f} at the peak     I_tc {N['itc_nofilter']:.3f} with no filter, "
      f"{N['itc_workflow']:.3f} at t = {WT:g} ({100 * N['itc_keep_workflow']:.0f}% kept), "
      f"{N['itc_tightest']:.3f} at t = {N['t_min']:g}")
ANCHOR_PCT = 100 * np.floor(100 * N["anchor_min"]) / 100
FOOT = [
    (f"ES-GSS is re-run at every t as the workflow runs it: top {GP.N_TOP:,} 'seurat' HVGs after "
     f"exclusion, Self-ESS gene UMAP, KMeans 4."),
    (f"Kept cluster: the one holding most of the workflow's 894 ES-GSS genes ({N['n_gss_min']}-"
     f"{N['n_gss_max']} genes, holding ≥ {ANCHOR_PCT:.0f}% of those that survive the filter)."),
    (f"Scored on the {N['n_spots']:,} spots common to every threshold. At t = {WT:g} mixing reaches "
     f"{100 * N['gain_workflow']:.0f}% of the gain from no filter to the peak. I_tc for "
     f"t ≥ {N['t_fall_from']:g} spans {N['itc_loose_lo']:.3f}-{N['itc_loose_hi']:.3f}."),
    (f"All 6000 genes (grey): mixing peaks at t = {N['t_peak6']:g}, I_tc falls from "
     f"{N['itc6_nofilter']:.3f} with no filter to {N['itc6_tightest']:.3f} at t = {N['t_min']:g}. "
     f"Spearman ρ of I_tc with t: {N['rho_itc6']:.2f} (ES-GSS {N['rho_itc']:.2f})."),
    (f"Permutation null of I_tc: |mean| ≤ {N['null_mean_absmax']:.3f}. At t = {WT:g} the gene set is "
     f"the published ES-GSS 894 and both statistics reproduce the workflow's values exactly."),
    (f"Swept t ≥ {N['t_min']:g}: below it fewer than {GP.N_TOP:,} genes remain and the "
     f"{GP.N_TOP:,}-gene cut is no longer a free choice."),
]


def render(footnotes):
    S.setup()
    H = 5.70 + (0.86 if footnotes else 0.0)
    fig = plt.figure(figsize=(S.WIDTH_IN, H))
    D = GP.draw(fig, 0.66, R, P, U, G)
    title = S.fit_text(fig, 0.5, 1 - 0.05 / H, T1, S.FS["title"], ha="center", va="top",
                       fontweight="bold")
    S.fit_text(fig, 0.5, 1 - 0.22 / H, T2, S.FS["anchor"], ha="center", va="top")
    if footnotes:
        for j, line in enumerate(FOOT):
            S.fit_text(fig, 0.5, (0.80 - 0.13 * j) / H, line, S.FS["small"] - 0.5, ha="center",
                       va="top", color="0.25")
    r = S.check_text(fig)
    return fig, D, title, r


# ---- self-checks: the drawn claims must match the drawn data ---------------------------------
t = R.threshold.values
a, al, itc = R.batch_ASW.values, R.batch_ASW_within_label.values, R.I_tc.values
k = int(np.argmax(a))
assert 0 < k < len(t) - 1, "G1: the mixing peak is not interior to the sweep"
assert np.all(a[:k] < a[k]), "G1: a threshold tighter than the peak scores higher"
assert N["t_peak_label"] == N["t_peak"], "G2: the within-label series peaks elsewhere"
assert N["n_fall_steps"] >= 8 and N["t_min"] == t[0], "G3: fewer than eight consecutive falling steps"
assert np.all(np.diff(itc[:N["n_fall_steps"] + 1]) > 0), "G3: I_tc does not fall at every step"
assert N["n_programs_falling"] == 5, "G3: not every program loses structure"
assert N["rho_itc6"] > 0 and N["itc6_tightest"] < 0.5 * N["itc6_nofilter"], "G4 fails"
for v in (N["asw_nofilter"], N["asw_workflow"], N["asw_peak"]):
    assert f"{v:.3f}" in T2
for v in (N["itc_nofilter"], N["itc_workflow"], N["itc_tightest"]):
    assert f"{v:.3f}" in T2
assert f"{100 * N['itc_keep_workflow']:.0f}% kept" in T2
assert f"t = {N['t_peak']:g}" in T1 and f"t = {N['t_fall_from']:g}" in T1
assert f"{N['rho_itc6']:.2f}" in FOOT[3] and f"{N['rho_itc']:.2f}" in FOOT[3]
assert f"{100 * N['gain_workflow']:.0f}%" in FOOT[2]
assert N["anchor_min"] >= np.floor(100 * N["anchor_min"]) / 100

fig, D, title, r = render(footnotes=True)
fig.savefig(out("Figure_Panels", SW, "Panel_Glioblastoma_With_Footnotes.png"), dpi=300, facecolor="white")
plt.close(fig)
fig, D, title, r = render(footnotes=False)
S.write_geometry(out(SW, "Panel_Glioblastoma_Geometry.json"), fig, GP.sub_boxes(D, title, r), r)
fig.savefig(out("Figure_Panels", SW, "Panel_Glioblastoma.png"), dpi=S.DPI, facecolor="white")
json.dump({k_: (float(v) if isinstance(v, (float, np.floating)) else v) for k_, v in N.items()},
          open(out(SW, "Panel_Glioblastoma_Record.json"), "w"), indent=1)
print("CHECKS PASSED")
print(json.dumps(N, indent=1, default=float))
print("wrote Panel_Glioblastoma_With_Footnotes.png and Panel_Glioblastoma.png")

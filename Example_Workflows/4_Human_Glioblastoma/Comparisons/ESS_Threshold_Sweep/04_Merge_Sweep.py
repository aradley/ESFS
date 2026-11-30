"""Collect the sweep into one table and check it against the workflow's own numbers.

Sources
  batch ASW (all spots, within program label, all-6000-gene arm)
      cluster_scores/score_<t>.json    02_Score_Threshold.py
  Moran's I of the program scores (I_tc, I, I_cross, cross-tumour edge share, null)
      Program_Structure_Local.csv   02b_Program_Structure_Local.py, built exactly as
                                    Program_Autocorrelation.py builds it
  gene-set bookkeeping
      Sweep_Gene_Sets.csv           01_Prepare_Sweep.py

Self-checks, all must pass:
  - every threshold was scored, all on one spot set
  - at the workflow's t = 0.01, on the workflow's own scored spots, batch ASW reproduces the
    ESFS row of batch_asw.csv (Batch_ASW.py) to 1e-6
  - at t = 0.01, on the workflow's spots, every program's I_tc, I and I_cross reproduce the
    ESFS_ES_GSS and ESFS_Top6000 rows of program_autocorrelation.csv (k = 50, count-weighted)
    to 1e-6, as does the cross-tumour edge share
  - the permutation null of I_tc sits at 0 (|mean| < 0.005) at every threshold and space
The I_tc values of 02_Score_Threshold.py (log2 in float64, kNN to 50, possibly another BLAS) are
compared with those of 02b and the largest difference is printed: it is the numerical floor of
the statistic. The columns that hold them are named *_cluster_run.

Outputs (Outputs/ESS_Threshold_Sweep/)
  ESS_Threshold_Sweep.csv              one row per threshold
  ESS_Threshold_Sweep_PerProgram.csv   I_tc and its null per threshold, space and program
  ESS_Threshold_Sweep_PerLabel.csv     within-label batch ASW per threshold and label

    python Comparisons/ESS_Threshold_Sweep/04_Merge_Sweep.py
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from workflow_paths import data, result, out
import json, glob
import numpy as np, pandas as pd

SW = "ESS_Threshold_Sweep"          # sub-folder that holds the sweep's files
PROGRAMS = ["Radial glia", "Reactive immune", "Regional NPC", "Regional OPC", "Reactive hypoxia"]

G = pd.read_csv(result(SW, "Sweep_Gene_Sets.csv"))
J = {}
for f in glob.glob(os.path.join(result(SW, "cluster_scores"), "score_*.json")):
    j = json.load(open(f))
    J[round(j["threshold"], 6)] = j
assert sorted(J) == sorted(G.threshold.round(6)), f"scored {sorted(J)} vs swept {list(G.threshold)}"
assert len({j["n_spots"] for j in J.values()}) == 1, "thresholds were scored on different spots"
L_ = pd.read_csv(result(SW, "Program_Structure_Local.csv"))
LC = L_[L_.spots == "common"]
assert sorted(LC.threshold.round(6).unique()) == sorted(J), "local Moran run is missing thresholds"
assert LC.n_spots.nunique() == 1 and int(LC.n_spots.iloc[0]) == next(iter(J.values()))["n_spots"]

rows, per_lab = [], []
for _, g in G.sort_values("threshold").iterrows():
    j = J[round(g.threshold, 6)]
    assert j["n_gss"] == g.n_gss
    m = LC[np.isclose(LC.threshold, g.threshold)]
    e, s6 = m[m.space == "ES_GSS"].set_index("program"), m[m.space == "Top6000"].set_index("program")
    rows.append(dict(threshold=g.threshold, n_excluded_pool=int(g.n_excluded_pool),
                     pct_excluded_pool=g.pct_excluded_pool, n_available=int(g.n_available),
                     n_gss=int(g.n_gss), n_published_in_gss=int(g.n_published_in_gss),
                     anchor_share=g.anchor_share, jaccard_with_published=g.jaccard_with_published,
                     n_spots=j["n_spots"], batch_ASW=j["batch_ASW"],
                     batch_ASW_within_label=j["batch_ASW_within_label"],
                     I_tc=float(e.loc[PROGRAMS, "I_tc"].mean()), cross_share=float(e.cross_share.iloc[0]),
                     batch_ASW_top6000=j["batch_ASW_top6000"],
                     I_tc_top6000=float(s6.loc[PROGRAMS, "I_tc"].mean()),
                     cross_share_top6000=float(s6.cross_share.iloc[0]),
                     I_tc_cluster_run=j["I_tc"], I_tc_top6000_cluster_run=j["I_tc_top6000"]))
    for L, v in j["batch_ASW_per_label"].items():
        per_lab.append(dict(threshold=g.threshold, label=L, batch_ASW=v))
R, LB = pd.DataFrame(rows), pd.DataFrame(per_lab)
P = LC.drop(columns=["spots"]).copy()

# ---- checks against the workflow's own numbers ------------------------------------------------
c = J[0.01]["check"]
ref = pd.read_csv(result("batch_asw.csv")).set_index("condition").loc["ESFS"]
assert c["n_spots"] == int(ref.n_spots)
assert abs(c["batch_ASW"] - ref.batch_ASW) < 1e-6, f"batch ASW {c['batch_ASW']} != {ref.batch_ASW}"
print(f"CHECK batch ASW at t=0.01: {c['batch_ASW']:.8f} vs batch_asw.csv {ref.batch_ASW:.8f}")
A = pd.read_csv(result("program_autocorrelation.csv"))
A = A[(A.k == 50) & (A.weighting == "count")].set_index(["space", "program"])
W = L_[(L_.spots == "workflow") & np.isclose(L_.threshold, 0.01)]
assert int(W.n_spots.iloc[0]) == int(ref.n_spots)
worst = 0.0
for space, aspace in (("ES_GSS", "ESFS_ES_GSS"), ("Top6000", "ESFS_Top6000")):
    w = W[W.space == space].set_index("program")
    for p in PROGRAMS:
        for col in ("I_tc", "I", "I_cross", "cross_share"):
            d = abs(w.loc[p, col] - A.loc[(aspace, p), col])
            worst = max(worst, d)
            assert d < 1e-6, f"{aspace} {p} {col}: {w.loc[p, col]} vs {A.loc[(aspace, p), col]}"
print(f"CHECK Moran's I at t=0.01: largest difference from program_autocorrelation.csv {worst:.1e}")
assert P.null_tc_mean.abs().max() < 0.005, "the I_tc permutation null is not at 0"
print(f"CHECK null: largest |mean| of the I_tc permutation null {P.null_tc_mean.abs().max():.4f}, "
      f"largest sd {P.null_tc_sd.max():.4f}")
cluster_run_dev = max(np.abs(R.I_tc - R.I_tc_cluster_run).max(), np.abs(R.I_tc_top6000 - R.I_tc_top6000_cluster_run).max())
per_prog_dev = 0.0
for t_, j in J.items():
    m = LC[np.isclose(LC.threshold, t_)]
    for tag, space in (("", "ES_GSS"), ("_top6000", "Top6000")):
        e = m[m.space == space].set_index("program")
        for p in PROGRAMS:
            per_prog_dev = max(per_prog_dev, abs(j["per_program" + tag][p]["I_tc"] - e.loc[p, "I_tc"]))
print(f"numerical floor: I_tc of 02 minus I_tc of 02b, largest over thresholds: mean of five "
      f"programs {cluster_run_dev:.4f}, single program {per_prog_dev:.4f}")
R["numerical_floor_mean_I_tc"] = cluster_run_dev
R["numerical_floor_program_I_tc"] = per_prog_dev

R.to_csv(out(SW, "ESS_Threshold_Sweep.csv"), index=False)
P.to_csv(out(SW, "ESS_Threshold_Sweep_PerProgram.csv"), index=False)
LB.to_csv(out(SW, "ESS_Threshold_Sweep_PerLabel.csv"), index=False)
print("\nCHECKS PASSED")
print(R[["threshold", "pct_excluded_pool", "n_gss", "batch_ASW", "batch_ASW_within_label", "I_tc",
         "I_tc_cluster_run", "cross_share", "batch_ASW_top6000", "I_tc_top6000"]].round(4).to_string(index=False))

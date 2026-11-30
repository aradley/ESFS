"""cNMF, second step: choose k, run consensus, export the usage table.

Run after Step3_Ravi_cNMF.py, whose factorisation (26 values of k x 100 replicates) and combine
step it reads from the cNMF working directory. The k-selection statistics are read with cNMF's
own load_df_from_npz.

k follows cNMF's own stability score, the quantity k_selection_plot displays. The maximum sits at
the edge of the sweep (k = 5), where fewer components are trivially more stable, so the interior
local maxima are printed too. The paper uses the first of them, k = 7, set with the environment
variable CNMF_K:

    CNMF_K=7 python Comparisons/Step3b_cNMF_Resume.py

With CNMF_K unset or 0, k is the maximum of the stability score.

Reads:  Outputs/cnmf/ (the cNMF working directory written by Step3_Ravi_cNMF.py)
Writes: Outputs/ravi_cnmf_k_selection.csv, ravi_cnmf_usage_k<k>.csv, ravi_cnmf_gene_scores_k<k>.csv,
        ravi_cnmf_top_genes_k<k>.csv, ravi_cnmf_selected_k.txt
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from workflow_paths import data, result, out
import numpy as np, pandas as pd
from cnmf import cNMF
from cnmf.cnmf import load_df_from_npz

OUT = out("cnmf") + os.sep          # the cNMF working directory written by Step3_Ravi_cNMF.py
NAME = "ravi"
DENSITY = 0.10
K_REQUEST = int(os.environ.get("CNMF_K", "0"))   # 0 = choose by the stability criterion

C = cNMF(output_dir=OUT, name=NAME)
Stats = load_df_from_npz(f"{OUT}{NAME}/{NAME}.k_selection_stats.df.npz")
Stats.to_csv(out("ravi_cnmf_k_selection.csv"))
print("k selection stats:", flush=True)
print(Stats.to_string(), flush=True)

### cNMF names its stability score "silhouette"
Col = next(c for c in ("silhouette", "stability") if c in Stats.columns)
Best = int(Stats.loc[Stats[Col].idxmax(), "k"])
print(f"\nselected k = {Best} by maximum {Col} "
      f"({Stats[Col].max():.4f})", flush=True)
### the maximum sits at the edge of the sweep, where fewer components are trivially more stable,
### so the first interior local maximum is reported alongside it for comparison
V = Stats.sort_values("k").reset_index(drop=True)
Local = [int(V.k[i]) for i in range(1, len(V) - 1)
         if V[Col][i] > V[Col][i - 1] and V[Col][i] > V[Col][i + 1]]
print(f"  interior local maxima of {Col}: {Local}", flush=True)
if K_REQUEST:
    Best = K_REQUEST
    print(f"  overridden: running consensus at k = {Best}", flush=True)

C.consensus(k=Best, density_threshold=DENSITY)
Usage, Spectra_Scores, Spectra_TPM, TopGenes = C.load_results(K=Best, density_threshold=DENSITY)
### usage is the per-spot activity of each program, the analogue of a Hotspot module score
Usage.to_csv(out(f"ravi_cnmf_usage_k{Best}.csv"))
Spectra_Scores.to_csv(out(f"ravi_cnmf_gene_scores_k{Best}.csv"))
TopGenes.to_csv(out(f"ravi_cnmf_top_genes_k{Best}.csv"))
with open(out("ravi_cnmf_selected_k.txt"), "w") as f:
    f.write(str(Best))
print(f"usage {Usage.shape}, spectra {Spectra_Scores.shape}", flush=True)
print("Done.", flush=True)

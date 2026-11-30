"""Score dataset mixing in every condition against three baselines: global, within timepoint and within cell state.

Reads   KNN_Indices.npz, Cell_States.npz
Writes  Mixing_Scores_3way.csv, Conditions.csv
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from workflow_paths import data, result, out
import os, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
KMIX, MIN_RANGE = 30, 0.05
K = np.load(result("KNN_Indices.npz"), allow_pickle=True)
CS = np.load(result("Cell_States.npz"), allow_pickle=True)
ds = K["dataset"].astype(str); tp = K["timepoint"].astype(str); state = CS["state"].astype(str)
N = len(ds)
tags = sorted([k for k in K.files if k not in ("cells", "dataset", "timepoint")],
              key=lambda t: int(t.split("_")[0]))
SPEC = {
 "1_scanpy750_ESS_corr":  ("scanpy750_ESS", 750, "esfs", 0, "correlation", 50),
 "2_scanpy750_raw_corr":  ("scanpy750_raw", 750, "esfs", 0, "correlation", 50),
 "3_scanpy750_raw_pca":   ("scanpy750_raw", 750, "scanpy", 40, "euclidean", 50),
 "4_scanpy750_ESS_pca":   ("scanpy750_ESS", 750, "scanpy", 40, "euclidean", 50),
 "5_seurat750_raw_pca":   ("seurat750_raw", 750, "seurat", 20, "euclidean", 30),
 "6_seurat750_ESS_pca":   ("seurat750_ESS", 750, "seurat", 20, "euclidean", 30),
 "7_scanpy3000_default":  ("scanpy3000_raw", 3000, "scanpy", 40, "euclidean", 50),
 "8_seurat3000_default":  ("seurat3000_raw", 3000, "seurat", 20, "euclidean", 30),
 "9_scanpy3000_harmony":  ("scanpy3000_raw", 3000, "scanpy+harmony", 40, "euclidean", 50),
 "10_seurat3000_integrated": ("seurat3000_raw", 3000, "seurat+integrate", 30, "euclidean", 30),
}
nd = pd.Series(ds).value_counts().to_dict()
def bounds(grp):
    ct = pd.crosstab(pd.Series(ds), pd.Series(grp)); ng = pd.Series(grp).value_counts().to_dict()
    return (np.array([(ct.loc[ds[i], grp[i]] - 1) / max(ng[grp[i]] - 1, 1) for i in range(N)]),
            np.array([min(KMIX, ct.loc[ds[i], grp[i]] - 1) / KMIX for i in range(N)]))
BND = {"global": (np.array([(nd[ds[i]] - 1) / (N - 1) for i in range(N)]),
                  np.array([min(KMIX, nd[ds[i]] - 1) / KMIX for i in range(N)])),
       "timepoint": bounds(tp), "cellstate": bounds(state)}
rows, meta = [], []
for t in tags:
    ind = K[t]
    same = np.array([(ds[ind[i]] == ds[i]).mean() for i in range(N)])
    m_ = {}
    for d in sorted(set(ds)) + ["__ALL__"]:
        sel = np.ones(N, bool) if d == "__ALL__" else (ds == d)
        r = dict(condition=t, dataset=d, n_cells=int(sel.sum()), same_frac=float(same[sel].mean()))
        for k, (fl, ce) in BND.items():
            ok = sel & ((ce - fl) > MIN_RANGE)
            r[f"segregation_{k}"] = (float(((same[ok] - fl[ok]) / (ce[ok] - fl[ok])).mean())
                                     if ok.sum() else np.nan)
        rows.append(r)
        if d == "__ALL__": m_ = r
    gs, ng, st, pc, me, nn = SPEC[t]
    meta.append(dict(condition=t, gene_set=gs, n_genes=ng, style=st, n_pcs=pc, metric=me,
                     n_neighbors=nn, segregation_global=m_["segregation_global"],
                     segregation_timepoint=m_["segregation_timepoint"],
                     segregation_cellstate=m_["segregation_cellstate"]))
pd.DataFrame(rows).to_csv(out("Mixing_Scores_3way.csv"), index=False)
M = pd.DataFrame(meta); M.to_csv(out("Conditions.csv"), index=False)
print(M[["condition", "n_genes", "style", "segregation_global",
         "segregation_timepoint", "segregation_cellstate"]].round(3).to_string(index=False))

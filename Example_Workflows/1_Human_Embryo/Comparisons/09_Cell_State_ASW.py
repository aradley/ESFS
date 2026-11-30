"""Batch ASW conditioned on cell state, to sit alongside the unconditioned and timepoint-conditioned
versions in Standard_Metrics.csv.

Same statistic as the batch_ASW_within_tp of 08_Standard_Metrics.py, with the stratum changed from
timepoint to the cell state of 06_Cell_States.py: mean over strata of
mean(1 - |silhouette(Dataset)|) computed inside the stratum only. Strata with fewer than 32
cells or only one dataset carry no batch signal and are dropped. The states are assigned once, so
every condition uses the identical partition.

The two correlation-metric conditions get the same row z-scoring as in 08_Standard_Metrics.py: for
row-standardised vectors squared Euclidean distance is monotone in correlation distance, so
the Euclidean-only silhouette then scores the geometry the embedding was built with.

Reads   Latents.npz, Cell_States.npz, Standard_Metrics.csv
Writes  Standard_Metrics.csv (with the column batch_ASW_within_state added), Batch_ASW_PerCellState.csv
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from workflow_paths import data, result, out
import os, warnings
import numpy as np, pandas as pd
from sklearn.metrics import silhouette_samples
warnings.filterwarnings("ignore")

MIN_CELLS = 32
CORR_CONDS = {"1_scanpy750_ESS_corr", "2_scanpy750_raw_corr"}

Z = np.load(result("Latents.npz"), allow_pickle=True)
cells, ds = Z["cells"].astype(str), Z["dataset"].astype(str)
L = {k: Z[k] for k in Z.files if k not in ("cells", "dataset", "timepoint")}

C = np.load(result("Cell_States.npz"), allow_pickle=True)
assert np.array_equal(C["cells"].astype(str), cells), "cell order differs between the two files"
state = C["state"].astype(str)

keep = [s for s in sorted(set(state))
        if (state == s).sum() >= MIN_CELLS and len(set(ds[state == s])) >= 2]
drop = [s for s in sorted(set(state)) if s not in keep]
print(f"{len(keep)} usable states, {len(drop)} dropped {drop}")
for s in keep:
    m = state == s
    print(f"  {s:<10} {m.sum():5d} cells, {len(set(ds[m])):2d} datasets")

rows, per_state = [], []
for tag in sorted(L, key=lambda t: int(t.split("_")[0])):
    X = np.asarray(L[tag], np.float64)
    if tag in CORR_CONDS:
        X = X - X.mean(1, keepdims=True)
        X = X / np.maximum(X.std(1, keepdims=True), 1e-9)
    vals = []
    for s in keep:
        m = state == s
        v = float(np.mean(1 - np.abs(silhouette_samples(X[m], ds[m]))))
        vals.append(v)
        per_state.append(dict(condition=tag, state=s, n_cells=int(m.sum()), batch_ASW=v))
    rows.append(dict(condition=tag, batch_ASW_within_state=float(np.mean(vals)),
                     n_states=len(vals)))
    print(f"  {tag:<26} batch_ASW_within_state {rows[-1]['batch_ASW_within_state']:.4f}",
          flush=True)

N = pd.DataFrame(rows).set_index("condition")
S = pd.read_csv(result("Standard_Metrics.csv")).set_index("condition")
assert set(N.index) == set(S.index), "condition sets differ"
S["batch_ASW_within_state"] = N["batch_ASW_within_state"]
S.reset_index().to_csv(out("Standard_Metrics.csv"), index=False)
pd.DataFrame(per_state).to_csv(out("Batch_ASW_PerCellState.csv"), index=False)
print("\n" + S[["batch_ASW", "batch_ASW_within_tp", "batch_ASW_within_state"]]
      .round(4).to_string())

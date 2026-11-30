"""Sweep the threshold of ES batch gene filtering and re-measure dataset mixing.

The workflow excludes a gene when its Dataset_Secondary_Features_ESS exceeds 0.01 against any of the
eight dataset one-hot labels. At each threshold t the gene set is rebuilt as
02_Prepare_Gene_Sets.py builds condition 1 (seurat_v3 ranking over the 16,527 genes that pass
create_scaled_matrix, genes with max-dataset-ESS > t removed, first 750 kept), the ESFS latent space
is rebuilt, and batch ASW is recomputed in the correlation geometry the embedding uses.

Only the ESFS conditions are swept: 750 genes, normalize_total(exclude_highly_expressed) +
scale + log2, correlation distance. Everything except the threshold is held fixed.

  x  threshold t on max-over-datasets ESS. Lower t = more aggressive filtering.
  y  batch_ASW_within_tp -- mean over timepoints of mean(1 - |silhouette(Dataset)|), the quantity
     plotted by Figure_Scripts/Plot_Batch_Metric_Barplots.py. Higher = better mixed.
     batch_ASW (unconditioned) and batch_ASW_within_state (the same statistic stratified by the
     cell states of 06_Cell_States.py) are recorded alongside.

Domain of validity: t >= 0.001. Below that fewer than 775 genes survive the filter, so a
750-gene set is no longer a free choice from the ranking and the comparison stops being
like-for-like. The top of the sweep (t = 0.6 > max ESS 0.5048) excludes nothing and is exactly
condition 2 (no ES batch gene filtering).

Self-checks, both must pass:
  - at t = 0.01 the rebuilt gene set equals ES_GSS_Genes exactly
  - at t = 0.01 all three ASW variants reproduce Standard_Metrics.csv row 1 to 1e-6,
    and at t = 0.6 they reproduce row 2 (condition 2, no filter)

Reads   Data/Compiled_Embryo_Data.h5ad, ES_adata.h5ad (gene names and the dataset ESS matrix),
        ES_GSS_Genes.npy, HVG_Scanpy_seurat_v3.csv, Cell_States.npz, Standard_Metrics.csv
Writes  ESS_Threshold_Sweep.csv, ESS_Threshold_Sweep_PerTP.csv, ESS_Threshold_Sweep_PerState.csv
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from workflow_paths import data, result, out
import os, warnings, time
import numpy as np, pandas as pd, scanpy as sc, h5py, scipy.sparse as sp
from sklearn.metrics import silhouette_samples
warnings.filterwarnings("ignore")

N_TOP = 750
THRESHOLDS = [0.001, 0.0015, 0.002, 0.003, 0.004, 0.005, 0.0075, 0.01, 0.015, 0.02,
              0.03, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.6]

# ---- dataset-ESS matrix, genes x datasets ----
with h5py.File(result("ES_adata.h5ad"), "r") as f:
    es_var = f["var"]["_index"][:].astype(str)
    g = f["varm"]["Dataset_Secondary_Features_ESSs"]
    if isinstance(g, h5py.Group):
        M = sp.csc_matrix((g["data"][:], g["indices"][:], g["indptr"][:]),
                          shape=tuple(g.attrs["shape"])).toarray()
    else:
        M = np.asarray(g[:])
        if M.ndim == 1:
            M = M.reshape(len(es_var), -1)
ess_max = M.max(1)                      # the quantity the > t test is applied to
pool = es_var                           # 16,527-gene candidate pool
print(f"pool {len(pool)} genes, max-dataset-ESS in [{ess_max.min():.5g}, {ess_max.max():.5g}]")

# ---- the seurat_v3 ranking, as 02_Prepare_Gene_Sets.py wrote it ----
rank = pd.read_csv(result("HVG_Scanpy_seurat_v3.csv")).gene.astype(str).values
rank = rank[np.isin(rank, pool)]
ess_of = dict(zip(pool.tolist(), ess_max.tolist()))
rank_ess = np.array([ess_of[g] for g in rank])
print(f"ranking restricted to pool: {len(rank)} genes")

base = sc.read_h5ad(data("Compiled_Embryo_Data.h5ad"))
ds = base.obs["Dataset"].astype(str).values
tp = base.obs["Timepoint"].astype(str).values
gss = set(np.load(result("ES_GSS_Genes.npy"), allow_pickle=True).astype(str).tolist())
C = np.load(result("Cell_States.npz"), allow_pickle=True)
assert np.array_equal(C["cells"].astype(str), np.asarray(base.obs_names).astype(str)), \
    "Cell_States.npz is not in the same cell order as the counts object"
state = C["state"].astype(str)
STATES = [u for u in sorted(set(state))
          if (state == u).sum() >= 32 and len(set(ds[state == u])) >= 2]
print(f"{len(STATES)} usable cell states of {len(set(state))}")
ref_sets = {}


def genes_at(t):
    """The first 750 of the ranking after removing every gene with max-dataset-ESS > t."""
    return rank[rank_ess <= t][:N_TOP]


def latent(genes):
    a = base[:, list(genes)].copy()
    sc.pp.normalize_total(a, target_sum=1e4, exclude_highly_expressed=True)
    sc.pp.scale(a, max_value=10, zero_center=False)
    X = a.X.toarray() if sp.issparse(a.X) else np.asarray(a.X)
    X = np.log2(X + 1).astype(np.float64)
    # correlation distance is monotone in squared Euclidean distance between row-standardised
    # vectors, so z-score each CELL and the Euclidean-only silhouette scores the right geometry
    X = X - X.mean(1, keepdims=True)
    return X / np.maximum(X.std(1, keepdims=True), 1e-9)


rows, per_tp, per_state = [], [], []
for t in THRESHOLDS:
    t0 = time.time()
    gset = genes_at(t)
    n_avail = int((rank_ess <= t).sum())
    assert len(gset) == N_TOP, f"t={t}: only {len(gset)} genes available"
    X = latent(gset)
    asw = float(np.mean(1 - np.abs(silhouette_samples(X, ds))))
    aswt = []
    for u in sorted(set(tp)):
        m = tp == u
        if m.sum() < 32 or len(set(ds[m])) < 2:
            continue
        v = float(np.mean(1 - np.abs(silhouette_samples(X[m], ds[m]))))
        aswt.append(v)
        per_tp.append(dict(threshold=t, timepoint=u, n_cells=int(m.sum()),
                           n_datasets=len(set(ds[m])), batch_ASW=v))
    asws = []
    for u in STATES:
        m = state == u
        v = float(np.mean(1 - np.abs(silhouette_samples(X[m], ds[m]))))
        asws.append(v)
        per_state.append(dict(threshold=t, state=u, n_cells=int(m.sum()), batch_ASW=v))
    ref_sets[t] = set(gset.tolist())
    rows.append(dict(threshold=t, n_excluded_pool=int((ess_max > t).sum()),
                     n_available=n_avail, n_in_published=len(ref_sets[t] & gss),
                     batch_ASW=asw, batch_ASW_within_tp=float(np.mean(aswt)),
                     batch_ASW_within_state=float(np.mean(asws)),
                     n_timepoints=len(aswt), n_states=len(asws)))
    print(f"  t={t:<7} excl {rows[-1]['n_excluded_pool']:5d}  "
          f"overlap-with-published {rows[-1]['n_in_published']:3d}/750  "
          f"ASW {asw:.4f}  tp {rows[-1]['batch_ASW_within_tp']:.4f}  "
          f"state {rows[-1]['batch_ASW_within_state']:.4f}  "
          f"[{time.time()-t0:.0f}s]", flush=True)

R = pd.DataFrame(rows)
R.to_csv(out("ESS_Threshold_Sweep.csv"), index=False)
pd.DataFrame(per_tp).to_csv(out("ESS_Threshold_Sweep_PerTP.csv"), index=False)
pd.DataFrame(per_state).to_csv(out("ESS_Threshold_Sweep_PerState.csv"), index=False)

# ---- self-checks ----
assert ref_sets[0.01] == gss, "t=0.01 must rebuild ES_GSS_Genes exactly"
ref = pd.read_csv(result("Standard_Metrics.csv")).set_index("condition")
for col in ("batch_ASW", "batch_ASW_within_tp", "batch_ASW_within_state"):
    a = float(R.loc[R.threshold == 0.01, col].iloc[0])
    b = float(ref.loc["1_scanpy750_ESS_corr", col])
    assert abs(a - b) < 1e-6, f"{col}: sweep {a:.6f} != 08_Standard_Metrics {b:.6f}"
    c = float(R.loc[R.threshold == 0.6, col].iloc[0])
    d_ = float(ref.loc["2_scanpy750_raw_corr", col])
    assert abs(c - d_) < 1e-6, f"{col} no-filter: sweep {c:.6f} != condition 2 {d_:.6f}"
print("\nCHECK PASSED: t=0.01 reproduces ES_GSS_Genes and condition 1's ASW; "
      "t=0.6 reproduces condition 2")
print(R.round(4).to_string(index=False))

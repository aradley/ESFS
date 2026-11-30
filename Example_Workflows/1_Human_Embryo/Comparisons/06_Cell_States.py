"""Cell states for the cell-state-conditioned dataset mixing scores.

Each state is seeded on one marker gene (SEEDS) and extended with its strongest ESS partners from
adata.varm["Self_ESSs"]. Nothing is named from the literature: states carry their seed gene's name.
A cell is assigned to the state with the highest z-scored panel score.

The 12 seeds are near-orthogonal to each other (pairwise ESS 0.00-0.10), so they define
distinct states rather than redundant ones.

Panel scores are z-scored before the argmax: sc.tl.score_genes reflects absolute expression, so
without standardising, panels built on highly expressed genes win everywhere.

Reads   Data/Compiled_Embryo_Data.h5ad, ES_adata.h5ad (gene names and varm Self_ESSs), UMAPs.npz
Writes  Cell_States.npz, Figure_Panels/Cell_State_Validation.png
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from workflow_paths import data, result, out
import os, warnings
import numpy as np, pandas as pd, scanpy as sc, h5py
warnings.filterwarnings("ignore")
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

KMIX, MIN_RANGE, N_PARTNERS = 30, 0.05, 8
SEEDS = ["BMP15", "CCL15", "PRSS3", "CDHR1", "FGF2", "PDGFRA",
         "ENC1", "ATP6V0D2", "FABP3", "CCKBR", "JAM3", "CREB3L2"]

with h5py.File(result("ES_adata.h5ad"), "r") as f:
    v = f["var"]["_index"][:].astype(str); idx = {g: i for i, g in enumerate(v)}
    ess = {g: np.asarray(f["varm"]["Self_ESSs"][:, idx[g]]).ravel() for g in SEEDS}
E = pd.DataFrame(ess, index=v)
PANELS = {}
for g in SEEDS:
    s = E[g].drop(labels=[x for x in SEEDS if x in E.index], errors="ignore")
    PANELS[g] = [g] + list(s.sort_values(ascending=False).head(N_PARTNERS).index)

a = sc.read_h5ad(data("Compiled_Embryo_Data.h5ad"))
cells = np.asarray(a.obs_names).astype(str)
ds = a.obs["Dataset"].astype(str).values
tp = a.obs["Timepoint"].astype(str).values
N = len(cells)
sc.pp.normalize_total(a, target_sum=1e4); sc.pp.log1p(a)
have = set(np.asarray(a.var_names).astype(str))
print("ESS-derived panels (seed + top ESS partners):")
S = {}
for k, gl in PANELS.items():
    g = [x for x in gl if x in have]
    sc.tl.score_genes(a, g, score_name=f"s_{k}", random_state=0)
    S[k] = np.asarray(a.obs[f"s_{k}"].values)
    print(f"  {k:<10} {', '.join(g)}")

M = pd.DataFrame(S, index=cells)
M = (M - M.mean()) / M.std()
S = {k: M[k].values for k in M.columns}
state = M.idxmax(1).values
margin = np.sort(M.values, 1)[:, -1] - np.sort(M.values, 1)[:, -2]
T = pd.crosstab(pd.Series(state, name="state"), pd.Series(ds, name="dataset")).reindex(SEEDS).fillna(0).astype(int)
print("\nSTATE x DATASET:"); print(T.to_string())
print(f"\nstates in only one dataset: {int(((T > 0).sum(1) == 1).sum())} of {(T.sum(1) > 0).sum()}")
print(f"margin: median {np.median(margin):.3f}, {100*np.mean(margin < 0.05):.1f}% near-tie")
# ordering check: mean timepoint index per state should track the progression
ti = {t: i for i, t in enumerate(["E2","E3","E4","E5","E6","E7","E8","E9","E10","E12","E14"])}
tn = np.array([ti.get(x, np.nan) for x in tp], float)
mt = {s: np.nanmean(tn[state == s]) for s in SEEDS if (state == s).sum()}
print("\nmean timepoint index per state (checks the progression ordering):")
for s, m_ in sorted(mt.items(), key=lambda kv: kv[1]):
    print(f"  {s:<10} {m_:5.2f}   n={int((state == s).sum())}")
np.savez_compressed(out("Cell_States.npz"), cells=cells, state=state.astype(str),
                    margin=margin, **{f"score_{k}": v_ for k, v_ in S.items()})

U = np.load(result("UMAPs.npz"), allow_pickle=True)
X = U["1_scanpy750_ESS_corr"]
order = [s for s in SEEDS if (state == s).sum()]
fig = plt.figure(figsize=(25, 11))
gs = fig.add_gridspec(3, 7)
ax = fig.add_subplot(gs[0:3, 0:3])
cm = plt.get_cmap("tab20")
for i, s_ in enumerate(order):
    m = state == s_
    ax.scatter(X[m, 0], X[m, 1], s=4, color=cm(i), linewidths=0, alpha=0.85,
               label=f"{s_} ({m.sum()})")
ax.set_xticks([]); ax.set_yticks([])
ax.legend(fontsize=10, frameon=False, markerscale=3.5, ncol=2)
ax.set_title("Cell states from the seed marker genes, each seeded on one marker and extended\n"
             "by its strongest ESS partners; argmax of z-scored panel scores\n"
             "plotted on the ESFS embedding, condition (1)", fontsize=12)
for j, s_ in enumerate(order):
    axp = fig.add_subplot(gs[j // 4, 3 + j % 4])
    v_ = S[s_]; o = np.argsort(v_)
    sct = axp.scatter(X[o, 0], X[o, 1], c=v_[o], s=1.8, linewidths=0, cmap="bwr")
    axp.set_title(f"{s_}  (n={int((state == s_).sum())})", fontsize=9.5, fontweight="bold")
    axp.set_xticks([]); axp.set_yticks([])
    plt.colorbar(sct, ax=axp, fraction=0.045)
fig.suptitle("Validation of the ESS-derived cell-state conditioning", fontsize=14)
fig.tight_layout()
fig.savefig(out("Figure_Panels", "Cell_State_Validation.png"), dpi=150, bbox_inches="tight", facecolor="white")
plt.close(fig)
print("\nwrote Outputs/Figure_Panels/Cell_State_Validation.png")

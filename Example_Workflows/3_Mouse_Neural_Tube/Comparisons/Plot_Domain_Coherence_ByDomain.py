"""Per-domain view of the gene-set comparison: neighbourhood purity of the Delile et al. 2019
domain labels among progenitors, for all 1000 genes and for the 732 ES-GSS genes.

Writes domain_coherence_by_domain.csv, the two-set table that Domain_Coherence_Three_Sets.py
is checked against.

Pooling across domains averages away effects that differ between them, and plotting two
overlapping distributions whose means differ by 0.03 makes a real effect look negligible.
Neither is solved by stretching an axis. What is plotted instead is the quantity the
comparison is actually about -- the PAIRED per-cell difference -- which is centred on zero,
so a truncated range around zero is honest rather than flattering, and carries bootstrap
confidence intervals so the reader can see the uncertainty rather than infer it from n.

  A  dumbbell per domain: mean purity under each gene set, joined. One line per domain, so a
     difference that is small against the unit interval is still legible against its own pair.
  B  forest plot of the paired difference per domain, with 95% bootstrap CIs, for both the
     unstratified and temporally stratified neighbourhoods. CIs crossing zero are the domains
     where the gene set genuinely does not matter.

Output: Outputs/domain_coherence_by_domain.csv, Outputs/Plots/domain_coherence_by_domain.png
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from workflow_paths import data, result, out
import numpy as np, pandas as pd, anndata as ad
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.neighbors import NearestNeighbors

K, THR, NBOOT, MIN_N = 50, 0.5, 2000, 40
SETS = {"reduced": [2, 3, 5, 4], "full": [2, 3, 5, 4, 0, 1]}
TEMPORAL = ["Ccnd2", "BC049730", "Npas3", "Hopx"]
COL = {"full": "#C44E52", "reduced": "#4C72B0"}
RNG = np.random.default_rng(0)

A = ad.read_h5ad(result("ES_adata.h5ad"))
Top = np.load(result("ESFS_Top_ESS_Genes.npy"), allow_pickle=True).astype(str)
Lab = np.load(result("ESFS_Gene_Clust_Labels.npy"), allow_pickle=True)
Dom = np.asarray(A.obs["Delile_domains"]).astype(str)
vec = lambda g: np.asarray(A[:, g].layers["Smoothed_Expression"]).ravel()
Pr = np.vstack([vec(g).argsort().argsort() / (A.n_obs - 1) for g in TEMPORAL])
TG = np.array(TEMPORAL)[Pr.argmax(0)]
valid = (vec("Sox2") > THR) & (Dom != "Null_Domain")

def nb(X, k):
    Z = X - X.mean(1, keepdims=True); Z /= np.maximum(np.linalg.norm(Z, axis=1, keepdims=True), 1e-12)
    k = min(k, len(Z) - 1)
    return NearestNeighbors(n_neighbors=k+1, algorithm="brute", metric="euclidean").fit(Z).kneighbors(Z)[1][:, 1:]

def purity(idx, labels):
    _, inv = np.unique(labels, return_inverse=True)
    return (inv[idx] == inv[:, None]).mean(1)

Expr = {n: np.log2(np.asarray(A[:, Top[np.isin(Lab, cl)]].X.todense(), dtype=np.float32) + 1)
        for n, cl in SETS.items()}

Pu, Idx = {}, np.where(valid)[0]
for n in SETS:
    Pu[("unstratified", n)] = pd.Series(purity(nb(Expr[n][valid], K), Dom[valid]), index=Idx)
    s = pd.Series(index=Idx, dtype=float)
    for g in TEMPORAL:
        m = valid & (TG == g)
        s.loc[np.where(m)[0]] = purity(nb(Expr[n][m], K), Dom[m])
    Pu[("stratified", n)] = s
DomV = pd.Series(Dom[valid], index=Idx)

### Chance: the purity a neighbourhood drawn at random from the same pool would give. It must
### be computed in the frame the purity was measured in. Unstratified, that pool is every valid
### cell. Stratified, a cell's neighbours can only come from its OWN temporal group, so the
### pool is that group -- using the global frequency there would put a reference line on the
### panel that does not correspond to the numbers above it. Leave-one-out throughout, because
### a cell is never its own neighbour.
def _loo(a, b):
    return (a - 1) / (b - 1) if b > 1 else 0.0


Chance = {}
for dom in sorted(DomV.unique()):
    nd = int((Dom[valid] == dom).sum())
    Chance[("unstratified", dom)] = _loo(nd, int(valid.sum()))
    Acc = 0.0
    for g in TEMPORAL:
        m = valid & (TG == g)
        ndg = int((Dom[m] == dom).sum())
        if ndg:
            Acc += ndg * _loo(ndg, int(m.sum()))
    Chance[("stratified", dom)] = Acc / nd if nd else 0.0

Rows = []
for mode in ["unstratified", "stratified"]:
    d = Pu[(mode, "reduced")] - Pu[(mode, "full")]
    for dom in sorted(DomV.unique()):
        sel = DomV == dom
        if sel.sum() < MIN_N: continue
        v = d[sel].values
        bs = np.array([v[RNG.integers(0, len(v), len(v))].mean() for _ in range(NBOOT)])
        Rows.append(dict(mode=mode, domain=dom, n=int(sel.sum()),
                         chance=Chance[(mode, dom)],
                         full=Pu[(mode,"full")][sel].mean(), red=Pu[(mode,"reduced")][sel].mean(),
                         diff=v.mean(), lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5)))
R = pd.DataFrame(Rows); R["rel"] = 100 * R["diff"] / R["full"]
R.to_csv(out("domain_coherence_by_domain.csv"), index=False)

S = R[R["mode"] == "stratified"].sort_values("diff")
order = list(S["domain"]); y = np.arange(len(order))
fig, axs = plt.subplots(1, 2, figsize=(12.5, 5.2), gridspec_kw={"width_ratios": [1, 1.15]})

ax = axs[0]
for i, dom in enumerate(order):
    r = S[S.domain == dom].iloc[0]
    ax.plot([r["full"], r["red"]], [i, i], color="#999999", lw=1.6, zorder=1)
    ax.scatter(r["full"], i, s=52, color=COL["full"], zorder=2, edgecolor="black", linewidth=0.4)
    ax.scatter(r["red"], i, s=52, color=COL["reduced"], zorder=2, edgecolor="black", linewidth=0.4)
    ax.text(max(r["full"], r["red"]) + 0.012, i, f"{r['rel']:+.0f}%", va="center", fontsize=8,
            fontweight="bold" if abs(r["rel"]) > 15 else "normal")
ax.set_yticks(y); ax.set_yticklabels([f"{d}  (n={int(S[S.domain==d]['n'].iloc[0])})" for d in order], fontsize=8)
ax.set_xlabel("mean neighbour purity"); ax.set_title("A  per domain, temporally stratified", fontsize=10, loc="left")
ax.legend(handles=[plt.Line2D([],[],marker="o",lw=0,color=COL[n],label=n) for n in ["full","reduced"]],
          fontsize=8, frameon=False, loc="lower right")
ax.spines[["top","right"]].set_visible(False); ax.set_xlim(0, None)

ax = axs[1]
for j, (mode, off, mk) in enumerate([("unstratified", -0.17, "o"), ("stratified", 0.17, "s")]):
    M = R[R["mode"] == mode].set_index("domain").loc[order]
    c = "#55A868" if mode == "stratified" else "#8172B2"
    ax.errorbar(M["diff"], y + off, xerr=[M["diff"]-M["lo"], M["hi"]-M["diff"]],
                fmt=mk, ms=5, color=c, ecolor=c, elinewidth=1.4, capsize=2.5, lw=0, label=mode)
ax.axvline(0, color="k", lw=1, ls="--")
ax.set_yticks(y); ax.set_yticklabels(order, fontsize=8)
ax.set_xlabel("purity change (reduced - full), 95% bootstrap CI")
ax.set_title("B  paired difference per domain", fontsize=10, loc="left")
ax.legend(fontsize=8, frameon=False, loc="lower right"); ax.spines[["top","right"]].set_visible(False)

fig.suptitle(f"Reduced [2,3,5,4] vs full [2,3,5,4,0,1] by spatial domain  (Sox2 > {THR}, k={K})", fontsize=11)
fig.tight_layout(rect=[0,0,1,0.95])
fig.savefig(out("Plots", "domain_coherence_by_domain.png"), dpi=250, bbox_inches="tight", facecolor="white")
sig = R[(R["mode"]=="stratified")]
print("stratified: domains whose 95% CI excludes zero -- "
      f"better {int(((sig.lo>0)).sum())}, worse {int(((sig.hi<0)).sum())}, of {len(sig)}")
print(S[["domain","n","full","red","diff","rel","lo","hi"]].round(3).to_string(index=False))

"""Three-gene-set version of the per-domain neighbourhood purity measurement. Writes the table
that Plot_Neighbourhood_Purity_Gene_Sets.py draws.

Plot_Domain_Coherence_ByDomain.py compares two gene sets, all 1000 genes and the ES-GSS 732.
The 881-gene set of UMAP_881Genes_Domain.png -- clusters [0,2,3,4,5], the cell-cycle cluster 1 removed -- sits
between them, so the same measurement over all three separates what dropping the cell cycle
does from what dropping cluster 0 does.

Everything else is held identical to that script on purpose: same k, same Sox2 gate, same
correlation-distance neighbourhoods, same leave-one-out chance in the frame the purity was
measured in. The two shared columns must therefore reproduce it exactly, and the script
asserts that against the saved domain_coherence_by_domain.csv rather than taking it on trust.

Output: Outputs/domain_coherence_three_sets.csv
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from workflow_paths import data, result, out
import numpy as np, pandas as pd, anndata as ad
from sklearn.neighbors import NearestNeighbors

K, THR, MIN_N = 50, 0.5, 40
### names kept from the two-set script so the shared columns stay comparable; "mid" is the
### 881-gene set, clusters [0,2,3,4,5]
SETS = {"full": [2, 3, 5, 4, 0, 1], "mid": [2, 3, 5, 4, 0], "reduced": [2, 3, 5, 4]}
TEMPORAL = ["Ccnd2", "BC049730", "Npas3", "Hopx"]

A = ad.read_h5ad(result("ES_adata.h5ad"))
Top = np.load(result("ESFS_Top_ESS_Genes.npy"), allow_pickle=True).astype(str)
Lab = np.load(result("ESFS_Gene_Clust_Labels.npy"), allow_pickle=True)
Dom = np.asarray(A.obs["Delile_domains"]).astype(str)
vec = lambda g: np.asarray(A[:, g].layers["Smoothed_Expression"]).ravel()
Pr = np.vstack([vec(g).argsort().argsort() / (A.n_obs - 1) for g in TEMPORAL])
TG = np.array(TEMPORAL)[Pr.argmax(0)]
valid = (vec("Sox2") > THR) & (Dom != "Null_Domain")

SIZES = {n: int(np.isin(Lab, cl).sum()) for n, cl in SETS.items()}
print("gene set sizes:", SIZES)
assert SIZES == {"full": 1000, "mid": 881, "reduced": 732}, SIZES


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
    print("done:", n)
DomV = pd.Series(Dom[valid], index=Idx)

_loo = lambda a, b: (a - 1) / (b - 1) if b > 1 else 0.0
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
    for dom in sorted(DomV.unique()):
        sel = DomV == dom
        if sel.sum() < MIN_N: continue
        Rows.append(dict(mode=mode, domain=dom, n=int(sel.sum()), chance=Chance[(mode, dom)],
                         full=Pu[(mode, "full")][sel].mean(),
                         mid=Pu[(mode, "mid")][sel].mean(),
                         red=Pu[(mode, "reduced")][sel].mean()))
R = pd.DataFrame(Rows)
### the two percentage changes the panel can carry: the whole step, and each half of it
R["rel"] = 100 * (R["red"] - R["full"]) / R["full"]
R["rel_full_mid"] = 100 * (R["mid"] - R["full"]) / R["full"]
R["rel_mid_red"] = 100 * (R["red"] - R["mid"]) / R["mid"]
R.to_csv(out("domain_coherence_three_sets.csv"), index=False)

### the shared columns are those of the two-set table or the measurement has drifted
O = pd.read_csv(result("domain_coherence_by_domain.csv")).set_index(["mode", "domain"])
N = R.set_index(["mode", "domain"])
for c in ["n", "chance", "full", "red", "rel"]:
    d = float(np.abs(N[c] - O.loc[N.index, c]).max())
    assert d < 1e-9, (c, d)
    print(f"matches published CSV: {c}  max abs diff {d:.2e}")

S = R[R["mode"] == "stratified"]
print(S[["domain", "n", "full", "mid", "red", "rel_full_mid", "rel_mid_red", "rel"]]
      .round(3).to_string(index=False))

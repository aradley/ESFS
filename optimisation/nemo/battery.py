"""Synthetic classification battery -- one slice per Slurm array task.

Self-contained: the only ESFS dependency is the installed package. The percentile
scaling is inlined from diag/stepwise_canonical_v2.py so the whole diag import chain
(compute_all_metrics, epre_mirror, ...) is not needed on the cluster.

    python battery.py <task_index> <n_tasks> <out_dir>
"""
import os, sys, contextlib, io, warnings, time
import numpy as np, scipy.sparse as sp, anndata as ad
from scipy.stats import norm
warnings.filterwarnings("ignore")

TASK, NTASK, OUTDIR = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
os.environ.setdefault("NUMBA_CACHE_DIR", os.path.join(OUTDIR, f".nb{TASK}"))
os.makedirs(os.environ["NUMBA_CACHE_DIR"], exist_ok=True)
import esfs
from esfs import backend; backend.configure(gpu=False, upcast=True, verbose=False)

N, REPS = 2604, 15
RHOS  = [-0.95, -0.75, -0.50, -0.25, 0.0, 0.25, 0.50, 0.75, 0.95]
P_ON  = [0.08, 0.20, 0.40]
RATIO = [1.0, 0.5, 0.25]
LAM   = [0.0, 0.25, 0.50, 0.75, 1.0]
NOISE = [("none", 0.0), ("dropout", 0.25), ("additive", 0.20)]
CLS   = ["co_avoidant", "co_dependent", "co_expr_pos", "co_expr_anti"]

def scale_feature(x, pct=97.5):
    x = np.asarray(x, float)
    if x.size == 0: return x
    p = float(np.percentile(x, pct))
    if p <= 0: p = float(x.max()) if x.max() > 0 else 1.0
    clipped = np.minimum(x, p); m = float(clipped.max())
    return np.zeros_like(x) if m <= 0 else clipped / m

def make_pair(rng, p_on, ratio, lam, rho, noise, lvl):
    na = int(N*p_on); nb = int(N*p_on*ratio); n_sh = int(min(na, nb)*lam)
    perm = rng.permutation(N); A = perm[:na]; shared = A[:n_sh]; rest = perm[na:]
    need = nb - n_sh
    if need > len(rest): return None
    B = np.concatenate([shared, rest[:need]])
    z = rng.normal(size=N); w = rho*z + np.sqrt(max(1-rho**2, 0.0))*rng.normal(size=N)
    va, vb = norm.cdf(z)*0.9+0.1, norm.cdf(w)*0.9+0.1
    a = np.zeros(N); b = np.zeros(N); a[A] = va[A]; b[B] = vb[B]
    if noise == "dropout" and lvl > 0:
        a[rng.random(N) < lvl] = 0.0; b[rng.random(N) < lvl] = 0.0
    elif noise == "additive" and lvl > 0:
        ma, mb = a > 0, b > 0
        a[ma] = np.clip(a[ma] + rng.normal(0, lvl, ma.sum()), 0.01, 1.0)
        b[mb] = np.clip(b[mb] + rng.normal(0, lvl, mb.sum()), 0.01, 1.0)
    return a, b

def metrics(av, bv):
    X = sp.csr_matrix(np.column_stack([av, bv]).astype(np.float32))
    A = ad.AnnData(X=X); A.layers["Scaled_Counts"] = sp.csc_matrix(X)
    with contextlib.redirect_stdout(io.StringIO()):
        esfs.parallel_calc_es_matrices(A, secondary_features_label="Self",
            save_matrices=["ESSs","EPs","SWs","SGs"], use_cores=1)
    g = lambda k: float(np.asarray(A.varm["Self_"+k])[0, 1])
    return g("ESSs"), g("EPs"), g("SWs"), g("SGs")

cells = [(p, r, l, rh, nk, nl) for p in P_ON for r in RATIO for l in LAM
         for rh in RHOS for (nk, nl) in NOISE]
mine = cells[TASK::NTASK]
rng = np.random.default_rng(2026 + TASK * 7919)
rows = []; t0 = time.time()
for (p_on, ratio, lam, rho, nk, nl) in mine:
    cls = ("co_avoidant" if lam < 0.05 else
           "co_dependent" if abs(rho) <= 0.12 else
           ("co_expr_pos" if rho > 0 else "co_expr_anti"))
    for _ in range(REPS):
        out = make_pair(rng, p_on, ratio, lam, rho, nk, nl)
        if out is None: continue
        a, b = out
        if (a > 0).sum() < 60 or (b > 0).sum() < 60: continue
        a1, b1 = scale_feature(a), scale_feature(b)
        m = (a1 > 0) | (b1 > 0); both = (a1 > 0) & (b1 > 0)
        if m.sum() < 60: continue
        e1, q1, w1, s1 = metrics(a1, b1)
        e2, q2, w2, s2 = metrics(a1[m], b1[m])
        rows.append((p_on, ratio, lam, rho, {"none":0,"dropout":1,"additive":2}[nk], nl,
                     CLS.index(cls), e1, q1, w1, s1, e2, q2, w2, s2,
                     1-m.mean(), (m & ~both).sum()/m.sum(), both.mean(), N/m.sum(),
                     (a1 > 0).mean(), (b1 > 0).mean()))
np.save(os.path.join(OUTDIR, f"part_{TASK:03d}.npy"), np.array(rows, dtype=np.float64))
print(f"task {TASK}: {len(mine)} cells, {len(rows)} rows, {time.time()-t0:.0f}s", flush=True)

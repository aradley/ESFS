"""Exact-identity gate for the independence point (`es_null.null_mean_stack`).

    python gate_null_mean.py <out.npz> [--colon]

Computes the `(2, n_ff, n_gs)` independence-point stack over a fixed battery of
feature matrices and writes every value to `out.npz`. Run it BEFORE and AFTER a
change to `es_null`, then compare with `compare.py`; every array must differ by
exactly `0.000e+00`.

This is the gate for `_row_T1` / `_exact_block_mean` specifically. It is far
faster than `gate_colon.py` (seconds, not ~10 min per side) because it skips the
metric half entirely, so it is the one to run constantly while iterating. It does
NOT replace `gate_colon.py` -- only that one exercises the full pipeline over all
91,307,341 real pairs.

The battery deliberately covers the cases where a search-order change could
plausibly diverge:

  binary                 the v2-equivalence case (x_ind == apex_x exactly)
  binary mixed density   marginals spanning 0.02 -- 0.95
  continuous beta        the v3 case that motivated the module
  continuous heavy ties  2-dp rounding, so `<=` vs `<` boundary handling bites
  skewed nnz             columns of 3, 5, n-1 and n non-zeros in one matrix,
                         i.e. pairs where m_u << m_v and m_u >> m_v
  edge                   empty column, all-ones column, single non-zero,
                         1e-12 values, constant column
  colon slice (--colon)  real data, the only one with a realistic value
                         multiset and tie structure

Run from the directory containing ESFS_v3/ (as with the other gates).
"""
from __future__ import annotations

import os
import sys

import numpy as np
import scipy.sparse as sp

sys.path.insert(0, os.path.abspath("ESFS_v3/src"))
os.environ.setdefault("NUMBA_CACHE_DIR", os.path.abspath(".numba_v3"))

from esfs import es_null  # noqa: E402

COLON = ("/Users/radleya/The Francis Crick Dropbox/BriscoeJ/Radleya/ESFS_Paper/"
         "Paper_Submission/Data/Paragi2022_Mouse_Colon_Example/ES_adata.h5ad")


def _battery(n=300, g=40, seed=7):
    """(name, csc_matrix) pairs. Fixed seed, so both sides see identical input."""
    rng = np.random.default_rng(seed)
    out = []

    out.append(("binary",
                (rng.random((n, g)) < 0.3).astype(float)))
    out.append(("binary_mixed_density",
                (rng.random((n, g)) < rng.uniform(0.02, 0.95, g)).astype(float)))
    out.append(("continuous_beta",
                np.where(rng.random((n, g)) < 0.4, rng.beta(2, 3, (n, g)), 0.0)))
    out.append(("continuous_heavy_ties",
                np.where(rng.random((n, g)) < 0.4,
                         np.round(rng.beta(2, 3, (n, g)), 2), 0.0)))

    skew = np.zeros((n, 30))
    for j in range(30):
        k = (3, 5, n - 1, n)[j % 4]
        skew[rng.choice(n, k, replace=False), j] = rng.random(k)
    out.append(("skewed_nnz", skew))

    edge = np.zeros((n, 6))
    edge[:, 1] = 1.0           # all ones
    edge[0, 2] = 1.0           # single non-zero
    edge[:, 3] = rng.random(n)  # fully dense
    edge[:5, 4] = 1e-12        # tiny values
    edge[:, 5] = 0.5           # constant
    out.append(("edge", edge))  # column 0 stays empty

    return [(nm, sp.csc_matrix(M)) for nm, M in out]


def _colon_slice(n_genes=800):
    import h5py
    with h5py.File(COLON, "r") as f:
        g = f["X"]
        X = sp.csr_matrix(
            (np.asarray(g["data"]), np.asarray(g["indices"]),
             np.asarray(g["indptr"])),
            shape=tuple(dict(g.attrs)["shape"]))
    X = X[:, :n_genes].tocsc()
    # per-gene scale into [0, 1]; prepare_exact_stats requires that range
    mx = np.maximum(np.asarray(X.max(axis=0).todense()).ravel(), 1.0)
    X.data = (X.data / np.repeat(mx, np.diff(X.indptr))).astype(np.float64)
    return X


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    out = sys.argv[1]
    cases = _battery()
    if "--colon" in sys.argv:
        cases.append(("colon_slice", _colon_slice()))

    res = {"module": np.array(es_null.__file__)}
    for name, M in cases:
        stack = es_null.null_mean_stack(M)
        res[name] = stack
        print(f"  {name:24s} shape={stack.shape} "
              f"sum={stack.sum():.17g}")
    np.savez(out, **res)
    print(f"wrote {out} ({len(cases)} cases)")


if __name__ == "__main__":
    main()

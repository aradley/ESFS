"""Where does the MLX/Metal path diverge from the CPU path?

    python diag_mlx_divergence.py [N_GENES]

Context. `v3_verification.json` records the array path agreeing with the numba
path to 8.16e-07 -- but that was measured on CPU through a numpy alias module,
i.e. with float64 arrays and no device involved. The first real execution of the
MLX path (this session) showed max|ESS_mlx - ESS_cpu| = 2.089e-03, three orders
of magnitude larger, and the two backends disagreeing on the NaN pattern of EPs.

This bisects the difference into its two candidate sources:

  (a) THE OVERLAPS. `backend_mlx.overlaps_and_inverse_mlx` accumulates
      `sum_i min(u_i, v_i)` in float32 inside the Metal kernel, over as many
      terms as there are samples (2604 for the colon data). The CPU kernel
      accumulates the same sum in float64. If this is the source, the error is
      present in `x` BEFORE any entropy arithmetic runs.

  (b) THE METRIC ARITHMETIC. `backend.dtype` is float32 by default, so the
      array path's intermediates are float32 even on CPU, whereas the numba
      path computes in float64 scalars throughout.

Separating them matters because they have different fixes and different
severities: (a) would be a real precision loss in a quantity the whole
calculation is anchored on, while (b) is the known, documented two-path
property.

Diagnosis only -- this script changes nothing and recommends nothing.
"""
import os
import sys

import numpy as np
import scipy.sparse as sp

sys.path.insert(0, os.path.abspath("ESFS_v3/src"))
os.environ.setdefault("NUMBA_CACHE_DIR", os.path.abspath(".numba_v3"))

import esfs                                    # noqa: E402
from esfs import backend                       # noqa: E402
import esfs.ESFS as K                          # noqa: E402

COLON = ("/Users/radleya/The Francis Crick Dropbox/BriscoeJ/Radleya/ESFS_Paper/"
         "Paper_Submission/Data/Paragi2022_Mouse_Colon_Example/ES_adata.h5ad")


def load(n_genes):
    import h5py
    with h5py.File(COLON, "r") as f:
        g = f["X"]
        X = sp.csr_matrix(
            (np.asarray(g["data"]), np.asarray(g["indices"]),
             np.asarray(g["indptr"])),
            shape=tuple(dict(g.attrs)["shape"]))
    import anndata as ad
    A = ad.AnnData(X=sp.csr_matrix(X[:, :n_genes]))
    esfs.create_scaled_matrix(A)
    return A


def report(name, a, b):
    na, nb = np.isnan(a), np.isnan(b)
    both = ~na & ~nb
    d = np.abs(a[both].astype(np.float64) - b[both].astype(np.float64))
    rel = d / np.maximum(np.abs(a[both].astype(np.float64)), 1e-30)
    print(f"  {name:34s} max|d|={d.max() if d.size else 0:.6e}  "
          f"max_rel={rel.max() if rel.size else 0:.3e}  "
          f"nan_mismatch={int((na != nb).sum())}")


def main():
    n_genes = int(sys.argv[1]) if len(sys.argv) > 1 else 1200
    A = load(n_genes)
    M = A.layers["Scaled_Counts"]
    print(f"genes={n_genes}\n")

    # ---- (a) the overlaps, float32 Metal kernel vs float64 CPU ------------
    print("(a) OVERLAPS -- Metal float32 kernel vs CPU float64")
    gs = sp.csc_matrix(M) if M is not None else None
    if gs is not None:
        from esfs.backend_mlx import overlaps_and_inverse_mlx
        ov_gpu, inv_gpu = overlaps_and_inverse_mlx(gs, gs, use_float64=False)
        dense = np.asarray(gs.todense(), dtype=np.float64)
        ov_cpu = np.minimum(dense.T[:, None, :], dense.T[None, :, :]).sum(-1)
        inv_cpu = np.minimum(1.0 - dense.T[:, None, :],
                             dense.T[None, :, :]).sum(-1)
        report("overlaps", ov_cpu, ov_gpu.astype(np.float64))
        report("inverse_overlaps", inv_cpu, inv_gpu.astype(np.float64))
    print()

    # ---- (b) end-to-end, three configurations ----------------------------
    print("(b) END-TO-END ESSs / EPs")
    outs = {}
    for label, setup in (
        ("cpu_f32", lambda: (esfs.use_cpu(), backend.configure(gpu=False, upcast=False, verbose=False))),
        ("cpu_f64", lambda: (esfs.use_cpu(), backend.configure(gpu=False, upcast=True, verbose=False))),
        ("mlx_f32", lambda: (esfs.use_mlx(), backend.configure(gpu=True, upcast=False, verbose=False))),
    ):
        B = load(n_genes)
        setup()
        esfs.parallel_calc_es_matrices(
            B, secondary_features_label="Self",
            save_matrices=["ESSs", "EPs"], use_cores=-1)
        outs[label] = (np.asarray(B.varm["Self_ESSs"]),
                       np.asarray(B.varm["Self_EPs"]))
        print(f"  ran {label}")

    print()
    for a, b in (("cpu_f32", "cpu_f64"), ("cpu_f32", "mlx_f32"),
                 ("cpu_f64", "mlx_f32")):
        print(f"  --- {a} vs {b} ---")
        report("ESSs", outs[a][0], outs[b][0])
        report("EPs", outs[a][1], outs[b][1])


if __name__ == "__main__":
    main()

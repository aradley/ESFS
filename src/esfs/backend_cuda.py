"""CUDA float64 implementation of the independence-point block.

This is the device twin of `es_null._exact_block_mean`. It exists because that
kernel is the single largest cost in a v3 run and is CPU-only, so on any
accelerated backend its share of runtime is *larger* than on CPU, not smaller.

WHY CUDA AND NOT METAL. The result must be bit-identical to the CPU float64
sum -- see the optimisation brief, section 0. Metal has no float64 at all
(`backend_mlx.py` raises rather than downcasting), so a Metal port could only
ever produce a float32 approximation and would fail that gate by construction.
CUDA has real IEEE-754 float64, so an exact port is possible -- but only if two
things are true, and both are easy to get wrong:

  1. SUMMATION ORDER IS PRESERVED. One thread owns one (fixed feature, gene)
     pair and accumulates that pair's `T1` sequentially, in the same order as
     the CPU loop. There is no cross-thread reduction, no warp shuffle and no
     atomics -- those would reassociate the sum and change the last bits.

  2. NO FMA CONTRACTION, as insurance. `T1 += w * (P[k] + t * (m_v - k))` is a
     multiply followed by an add, and nvcc is permitted to contract that into
     an FMA, which keeps the intermediate product at full width instead of
     rounding it -- a *more* accurate answer that would nevertheless be a
     DIFFERENT answer from the CPU's. The kernel is compiled `-fmad=false` to
     forbid it.

     Measured caveat, so nobody repeats the work: on an A100 over a 4000-gene
     colon slice (16M pairs) the FUSED build also came out bit-identical to the
     CPU -- so on this expression nvcc evidently did not contract, and the flag
     was not in fact load-bearing *there*. It is kept anyway because it is free:
     the same benchmark put the cost at -0.2%, i.e. inside noise
     (optimisation/nemo/bench_fmad.py). Relying on nvcc's choice not to contract
     would be relying on an optimiser decision that no contract guarantees
     across compiler versions, architectures or surrounding code.

The search strategy mirrors `es_null._row_T1` exactly, galloping included --
see that docstring for why `k` is monotone and why finding it differently
cannot move a value.
"""
from __future__ import annotations

from typing import Optional

import numpy as np

_cuda_available: Optional[bool] = None
_null_mean_kernels: dict = {}


def is_cuda_available() -> bool:
    """True only if CuPy imports AND a device actually answers."""
    global _cuda_available
    if _cuda_available is None:
        try:
            import cupy as cp
            cp.cuda.runtime.getDeviceCount()
            _cuda_available = True
        except Exception:
            _cuda_available = False
    return _cuda_available


# ---------------------------------------------------------------------------
# kernel source
# ---------------------------------------------------------------------------
# `long long` throughout for the ragged offsets: the CPU side builds them as
# int64 (`es_null.prepare_exact_stats`), and a 2604 x 13514 matrix already has
# ~11.4M non-zeros, so int32 offsets would be a ceiling waiting to be hit.

_SOURCE = r'''
extern "C" {

__device__ double _row_T1(
    const double* uvals, const double* uw,
    long long u_lo, long long u_hi, int weighted,
    const double* vvals, long long v_lo, long long v_hi,
    const double* P, long long p_lo)
{
    long long m_v = v_hi - v_lo;
    double T1 = 0.0;
    long long k = 0;

    for (long long l = u_lo; l < u_hi; ++l) {
        double t = uvals[l];
        if (t <= 0.0) continue;
        double w = weighted ? uw[l] : 1.0;
        if (w == 0.0) continue;

        /* k is the previous answer and can only grow, because uvals is sorted
           ascending. If v[k] > t then k is already correct: no search at all. */
        if (k < m_v && vvals[v_lo + k] <= t) {
            /* gallop: double the stride until we overshoot, keeping k at the
               last index known to satisfy v[k] <= t */
            long long step = 1;
            long long hi = k + 1;
            while (hi < m_v && vvals[v_lo + hi] <= t) {
                k = hi;
                step <<= 1;
                hi = k + step;
            }
            if (hi > m_v) hi = m_v;
            /* answer lies in (k, hi]; binary search the bracket */
            long long a = k + 1;
            long long b = hi;
            while (a < b) {
                long long mid = (a + b) >> 1;
                if (vvals[v_lo + mid] <= t) a = mid + 1; else b = mid;
            }
            k = a;
        }
        /* multiply-then-add, NOT fused -- see the module docstring */
        T1 += w * (P[p_lo + k] + t * (double)(m_v - k));
    }
    return T1;
}

__global__ void null_mean_block(
    const long long* ff_idx, const long long* gs_idx,
    const double* vals,  const long long* vptr,
    const double* P,     const long long* pptr,
    const double* ivals, const double* iw, const long long* iptr,
    long long n_ff, long long n_gs, double nf,
    double* mean_p, double* mean_i)
{
    long long j = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long i = (long long)blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= n_ff || j >= n_gs) return;

    long long gu = ff_idx[i];
    long long u_lo = vptr[gu],  u_hi = vptr[gu + 1];
    long long iu_lo = iptr[gu], iu_hi = iptr[gu + 1];

    long long gv = gs_idx[j];
    long long v_lo = vptr[gv], v_hi = vptr[gv + 1];
    long long p_lo = pptr[gv];

    long long o = i * n_gs + j;
    mean_p[o] = _row_T1(vals,  vals, u_lo,  u_hi,  0,
                        vals, v_lo, v_hi, P, p_lo) / nf;
    mean_i[o] = _row_T1(ivals, iw,   iu_lo, iu_hi, 1,
                        vals, v_lo, v_hi, P, p_lo) / nf;
}

/* ---------------------------------------------------------------------
   LEVEL (run-length) twin of the above.

   Same arithmetic, same order, same non-fused multiply-add -- the only
   change is that `k` is found by galloping over DISTINCT LEVELS and read
   out of `C`, instead of being galloped over every stored value. The
   retained `for (c) T1 += X` keeps the reference's exact addition
   sequence, so this is bit-identical to null_mean_block, not merely close.

   Why it matters here more than on the CPU: the per-value kernel has each
   thread stream ~842 elements of `vals` and do ~842 scattered loads into a
   `P` that is 91 MB at 13514 genes. Nothing caches. The whole level table
   is ~2.4 MB and sits in the A100's 40 MB L2. This removes the memory
   traffic, not the arithmetic -- and the stage was memory-bound.
   --------------------------------------------------------------------- */

__device__ long long _advance_level(
    const double* vlv, long long v0, long long L_v, long long b, double t)
{
    if (b < L_v && vlv[v0 + b] <= t) {
        long long step = 1;
        long long hi = b + 1;
        while (hi < L_v && vlv[v0 + hi] <= t) {
            b = hi;
            step <<= 1;
            hi = b + step;
        }
        if (hi > L_v) hi = L_v;
        long long a = b + 1;
        long long e = hi;
        while (a < e) {
            long long mid = (a + e) >> 1;
            if (vlv[v0 + mid] <= t) a = mid + 1; else e = mid;
        }
        b = a;
    }
    return b;
}

__device__ double _T1_plain_lv(
    const double* ulv, const long long* ucnt, long long u0, long long u1,
    const double* vlv, long long v0, long long L_v,
    const long long* C, const double* S, long long c0, long long m_v,
    int exact)
{
    double T1 = 0.0;
    long long b = 0;
    for (long long a = u0; a < u1; ++a) {
        double t = ulv[a];
        if (t <= 0.0) continue;
        b = _advance_level(vlv, v0, L_v, b, t);
        long long k = C[c0 + b];
        /* multiply-then-add, NOT fused -- see the module docstring */
        double X = S[c0 + b] + t * (double)(m_v - k);
        long long c = ucnt[a];
        if (exact) { for (long long q = 0; q < c; ++q) T1 += X; }
        else       { T1 += (double)c * X; }
    }
    return T1;
}

__device__ double _T1_inv_lv(
    const double* ulv, const long long* ucnt, long long u0, long long u1,
    long long m_u,
    const double* vlv, long long v0, long long L_v,
    const long long* C, const double* S, long long c0, long long m_v,
    double nn, int exact)
{
    double T1 = 0.0;
    long long b = 0;
    for (long long idx = 0; idx < (u1 - u0); ++idx) {
        long long a = u1 - 1 - idx;
        double t = 1.0 - ulv[a];
        if (t <= 0.0) continue;
        b = _advance_level(vlv, v0, L_v, b, t);
        long long k = C[c0 + b];
        double X = S[c0 + b] + t * (double)(m_v - k);
        long long c = ucnt[a];
        if (exact) { for (long long q = 0; q < c; ++q) T1 += X; }
        else       { T1 += (double)c * X; }
    }
    double w = nn - (double)m_u;
    if (w != 0.0) {
        double t = 1.0;
        b = _advance_level(vlv, v0, L_v, b, t);
        long long k = C[c0 + b];
        T1 += w * (S[c0 + b] + t * (double)(m_v - k));
    }
    return T1;
}

__global__ void null_mean_block_levels(
    const long long* ff_idx, const long long* gs_idx,
    const double* lv, const long long* cnt, const long long* lvptr,
    const long long* C, const double* S, const long long* cptr,
    const long long* nnz,
    long long n_ff, long long n_gs, double nf, int exact,
    double* mean_p, double* mean_i)
{
    long long j = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long i = (long long)blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= n_ff || j >= n_gs) return;

    long long gu = ff_idx[i];
    long long u0 = lvptr[gu], u1 = lvptr[gu + 1];
    long long m_u = nnz[gu];

    long long gv = gs_idx[j];
    long long v0 = lvptr[gv];
    long long L_v = lvptr[gv + 1] - v0;
    long long c0 = cptr[gv];
    long long m_v = nnz[gv];

    long long o = i * n_gs + j;
    mean_p[o] = _T1_plain_lv(lv, cnt, u0, u1, lv, v0, L_v,
                             C, S, c0, m_v, exact) / nf;
    mean_i[o] = _T1_inv_lv(lv, cnt, u0, u1, m_u, lv, v0, L_v,
                           C, S, c0, m_v, nf, exact) / nf;
}

}
'''


def _kernel(fmad: bool = False):
    """Compile (once per variant) and return the kernel.

    `fmad=False` is the shipping configuration. `fmad=True` exists ONLY so the
    cost of forbidding fusion can be measured (optimisation/nemo/bench_fmad.py),
    and must never be the default -- see the module docstring for why it is kept
    even though the fused build happened to agree on the data measured so far.
    """
    return _kernel_named("null_mean_block", fmad)


def _kernel_named(name: str, fmad: bool = False):
    """Compile (once per name x fmad) and return the named kernel."""
    key = (name, bool(fmad))
    if key not in _null_mean_kernels:
        import cupy as cp
        _null_mean_kernels[key] = cp.RawKernel(
            _SOURCE, name,
            options=() if key[1] else ("-fmad=false",),
        )
    return _null_mean_kernels[key]


def null_mean_stack_cuda(stats, ff_idx, gs_idx, *, block=(16, 16), fmad=False):
    """`(2, n_ff, n_gs)` float64 independence-point stack, computed on device.

    `stats` is an `es_null.ExactStats`. Returns a host numpy array in the same
    layout as `es_null.null_mean_stack`: index 0 the direct leg `min(u, v)`,
    index 1 the inverse leg `min(1 - u, v)`.

    Raises rather than falling back to CPU if no device is usable -- the brief
    forbids silent fallbacks, because a quiet drop to CPU reports a timing that
    means something other than what it claims.
    """
    if not is_cuda_available():
        raise RuntimeError(
            "no CUDA device available; refusing to fall back to CPU silently. "
            "Use es_null.null_mean_stack for the CPU path explicitly.")
    import cupy as cp

    ff_idx = np.ascontiguousarray(ff_idx, dtype=np.int64)
    gs_idx = np.ascontiguousarray(gs_idx, dtype=np.int64)
    n_ff, n_gs = ff_idx.size, gs_idx.size

    d = {name: cp.asarray(getattr(stats, name))
         for name in ("vals", "vptr", "P", "pptr", "ivals", "iw", "iptr")}
    d_ff, d_gs = cp.asarray(ff_idx), cp.asarray(gs_idx)
    mean_p = cp.empty((n_ff, n_gs), dtype=cp.float64)
    mean_i = cp.empty((n_ff, n_gs), dtype=cp.float64)

    grid = ((n_gs + block[0] - 1) // block[0],
            (n_ff + block[1] - 1) // block[1])
    _kernel(fmad)(grid, block, (
        d_ff, d_gs,
        d["vals"], d["vptr"], d["P"], d["pptr"],
        d["ivals"], d["iw"], d["iptr"],
        np.int64(n_ff), np.int64(n_gs), np.float64(stats.n),
        mean_p, mean_i))
    cp.cuda.Stream.null.synchronize()

    return np.stack([cp.asnumpy(mean_p), cp.asnumpy(mean_i)])


def null_mean_stack_levels_cuda(stats, ff_idx, gs_idx, *, block=(32, 8),
                                fmad=False, exact=True):
    """`(2, n_ff, n_gs)` float64 independence-point stack from LevelStats.

    Device twin of `es_null.null_mean_stack_levels`, and with `exact=True`
    bit-identical to `null_mean_stack_cuda` as well -- it changes how `k` is
    found, not what is accumulated.

    `block=(32, 8)` rather than (16, 16) so a warp spans one u-role gene:
    the retained `for (c) T1 += X` count loop is then uniform across the warp
    in its u-level structure and does not diverge on `cnt`. Scheduling only;
    it cannot move a bit.
    """
    if not is_cuda_available():
        raise RuntimeError(
            "no CUDA device available; refusing to fall back to CPU silently. "
            "Use es_null.null_mean_stack_levels for the CPU path explicitly.")
    import cupy as cp

    ff_idx = np.ascontiguousarray(ff_idx, dtype=np.int64)
    gs_idx = np.ascontiguousarray(gs_idx, dtype=np.int64)
    n_ff, n_gs = ff_idx.size, gs_idx.size

    d = {name: cp.asarray(getattr(stats, name))
         for name in ("lv", "cnt", "lvptr", "C", "S", "cptr", "nnz")}
    d_ff, d_gs = cp.asarray(ff_idx), cp.asarray(gs_idx)
    mean_p = cp.empty((n_ff, n_gs), dtype=cp.float64)
    mean_i = cp.empty((n_ff, n_gs), dtype=cp.float64)

    grid = ((n_gs + block[0] - 1) // block[0],
            (n_ff + block[1] - 1) // block[1])
    _kernel_named("null_mean_block_levels", fmad)(grid, block, (
        d_ff, d_gs,
        d["lv"], d["cnt"], d["lvptr"],
        d["C"], d["S"], d["cptr"], d["nnz"],
        np.int64(n_ff), np.int64(n_gs), np.float64(stats.n),
        np.int32(1 if exact else 0),
        mean_p, mean_i))
    cp.cuda.Stream.null.synchronize()
    return np.stack([cp.asnumpy(mean_p), cp.asnumpy(mean_i)])

"""Independence point of the ESFS overlap statistic, per feature pair.

x_ind = Ts * integral S_A(t) S_B(t) dt is the exact FIRST MOMENT of the
permutation distribution of sum_i min(u_i, v_pi(i)): the overlap an
INDEPENDENT pair of features gives on average. On BINARY features it
reduces to rfm * qfm / Ts, which is why ESFS v2 -- built for binary-style
marginals -- could use the curve APEX in its place. On continuous features
the apex and the independence point are DIFFERENT points on the same curve,
and this module supplies the latter.

Mean only. The permutation VARIANCE is not an ES quantity -- it exists to
standardise the overlap into a z-statistic, which is a classical test.
Ported from the ESFS2 development build.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np

try:  # numba is a hard dependency of the CPU backend, but keep the import soft
    from numba import njit, prange
    _HAVE_NUMBA = True
except Exception:  # pragma: no cover
    _HAVE_NUMBA = False

    def njit(*a, **k):  # type: ignore
        def deco(f):
            return f
        return (deco if not a or not callable(a[0]) else a[0])

    prange = range  # type: ignore


# Only names this module actually defines. The previous list carried five
# that do not exist here (null_moments, NullMoments, prepare_grid_stats,
# GridStats, pair_moments_exact), which made `from esfs.es_null import *`
# raise AttributeError.
__all__ = [
    "prepare_exact_stats", "ExactStats", "null_mean_stack",
    "prepare_level_stats", "LevelStats", "null_mean_stack_levels",
    "estimate_level_ratio",
    "VARIANTS",
]

VARIANTS = ("plain", "inverse")

# Degeneracy tolerance, matching closed_forms.moments_ind.
_DEGEN_RTOL = 1e-11


# ===========================================================================
# per-gene precompute -- exact mode
# ===========================================================================

@njit(cache=True, inline="always")
def _ss_right(arr, lo, hi, t):
    """#{arr[lo:hi] <= t} for an ascending slice, by binary search."""
    a = lo
    b = hi
    while a < b:
        mid = (a + b) >> 1
        if arr[mid] <= t:
            a = mid + 1
        else:
            b = mid
    return a - lo


def _prefix_M2(sv: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Cancellation-free prefix sums-of-squared-deviations of a sorted vector.

    M2[k] = sum_{j<k} (sv_j - mean(sv_0..k-1))^2 for k = 0..len(sv), via the
    Welford increment in closed vectorised form,

        M2[k] - M2[k-1] = ((k-1)/k) (sv_{k-1} - mean(sv_0..k-2))^2 >= 0,

    so M2 is a cumulative sum of NON-NEGATIVE terms each taken at data scale.
    The textbook ``sum(x^2) - k mean^2`` form loses all precision when a
    prefix is nearly constant, which is the normal case for sparse features.
    Returns (M2, P) with P the ordinary prefix sums. O(n).
    """
    sv = np.ascontiguousarray(sv, dtype=np.float64)
    n = sv.size
    P = np.concatenate(([0.0], np.cumsum(sv)))
    if n == 0:
        return np.zeros(1), P
    k = np.arange(1, n + 1, dtype=np.float64)
    prev_mean = np.zeros(n, dtype=np.float64)
    prev_mean[1:] = P[1:n] / k[:-1]
    inc = ((k - 1.0) / k) * (sv - prev_mean) ** 2
    return np.concatenate(([0.0], np.cumsum(inc))), P


def _csc_columns(X, n_samples: Optional[int] = None):
    """Yield (indptr, data) of a CSC matrix as float64, validating range."""
    import scipy.sparse as sp
    if not sp.issparse(X):
        X = sp.csc_matrix(np.asarray(X))
    X = X.tocsc()
    n = X.shape[0] if n_samples is None else int(n_samples)
    data = np.asarray(X.data, dtype=np.float64)
    if data.size and (data.min() < -1e-12 or data.max() > 1.0 + 1e-9):
        raise ValueError(
            "scaled values must lie in [0, 1]; got "
            f"[{data.min():.6g}, {data.max():.6g}]. create_scaled_matrix "
            "clips to the per-gene percentile, so values outside [0,1] mean "
            "the matrix was not produced by it."
        )
    return X, np.clip(data, 0.0, 1.0), n


@dataclass
class ExactStats:
    """Ragged per-gene sorted-value summaries for the exact backend.

    All ragged arrays are stored flat with ``indptr`` offsets so the numba
    kernels can index them without object arrays.

    v-role (gene appears as ``v``, never inverted), per gene g, over the
    NON-ZERO values only, sorted ascending:
        vals[vptr[g]:vptr[g+1]]   sorted non-zero values
        P   [pptr[g]:pptr[g+1]]   prefix sums          (length m_g + 1)
        P2  [pptr[g]:pptr[g+1]]   prefix sums of squares
        M2  [pptr[g]:pptr[g+1]]   prefix sums-of-squared-deviations
        nnz [g]                   m_g

    u-role, two variants. ``plain`` reuses ``vals``/``P`` directly with unit
    weights (the n - m_g zeros are dropped: they contribute nothing to rows
    and nothing to the column-side sum, and the count of u > t needed there is
    m_g - k either way). ``inverse`` stores the reflected weighted list of
    length m_g + 1 described in section 4 of the module docstring:
        ivals[iptr[g]:iptr[g+1]]  ascending values of 1 - x, with the value
                                  1.0 last carrying weight n - m_g
        iw   [iptr[g]:iptr[g+1]]  weights
        iW   [jptr[g]:jptr[g+1]]  prefix weights        (length m_g + 2)
        iU   [jptr[g]:jptr[g+1]]  prefix weighted sums
    """
    n: int
    n_genes: int
    vals: np.ndarray
    vptr: np.ndarray
    P: np.ndarray
    P2: np.ndarray
    M2: np.ndarray
    pptr: np.ndarray
    nnz: np.ndarray
    ivals: np.ndarray
    iw: np.ndarray
    iptr: np.ndarray
    iW: np.ndarray
    iU: np.ndarray
    jptr: np.ndarray


def prepare_exact_stats(X, n_samples: Optional[int] = None) -> ExactStats:
    """Per-gene sorted-value summaries for the exact backend. O(nnz log nnz)."""
    X, data, n = _csc_columns(X, n_samples)
    G = X.shape[1]
    indptr = np.asarray(X.indptr, dtype=np.int64)

    vals_l, P_l, P2_l, M2_l = [], [], [], []
    iv_l, iw_l, iW_l, iU_l = [], [], [], []
    nnz = np.zeros(G, dtype=np.int64)
    for g in range(G):
        col = np.sort(data[indptr[g]:indptr[g + 1]])
        m = col.size
        nnz[g] = m
        M2, P = _prefix_M2(col)
        P2 = np.concatenate(([0.0], np.cumsum(col * col)))
        vals_l.append(col); P_l.append(P); P2_l.append(P2); M2_l.append(M2)
        # reflected weighted u-role list for the inverse variant
        iv = np.concatenate((1.0 - col[::-1], [1.0]))
        iw = np.concatenate((np.ones(m), [float(n - m)]))
        iv_l.append(iv); iw_l.append(iw)
        iW_l.append(np.concatenate(([0.0], np.cumsum(iw))))
        iU_l.append(np.concatenate(([0.0], np.cumsum(iv * iw))))

    def _flat(lst):
        if not lst:
            return np.zeros(0), np.zeros(1, dtype=np.int64)
        ptr = np.concatenate(([0], np.cumsum([a.size for a in lst]))).astype(np.int64)
        return np.concatenate(lst) if lst else np.zeros(0), ptr

    vals, vptr = _flat(vals_l)
    P, pptr = _flat(P_l)
    P2, _ = _flat(P2_l)
    M2, _ = _flat(M2_l)
    ivals, iptr = _flat(iv_l)
    iw, _ = _flat(iw_l)
    iW, jptr = _flat(iW_l)
    iU, _ = _flat(iU_l)
    return ExactStats(
        n=n, n_genes=G,
        vals=np.ascontiguousarray(vals), vptr=vptr,
        P=np.ascontiguousarray(P), P2=np.ascontiguousarray(P2),
        M2=np.ascontiguousarray(M2), pptr=pptr, nnz=nnz,
        ivals=np.ascontiguousarray(ivals), iw=np.ascontiguousarray(iw),
        iptr=iptr, iW=np.ascontiguousarray(iW), iU=np.ascontiguousarray(iU),
        jptr=jptr,
    )


@njit(cache=True)
def _row_T1(uvals, uw, u_lo, u_hi, weighted,
            vvals, v_lo, v_hi, P, p_lo, n):
    """T1 ONLY -- the row-sum total, which is all the MEAN needs.

    `mean = T1 / n`. These are the T1 lines of `_row_terms` and nothing more:
    one rank lookup per distinct u-role value plus one prefix-sum lookup.
    Dropped relative to `_row_terms`: `sum_rowsq`, `T2` (with its `P2`
    lookup) and `within_row` (with its `M2` lookup and the three-group pooled
    SS arithmetic) -- every one of which exists solely to build the VARIANCE.

    SEARCH STRATEGY -- galloping, not a fresh binary search per value.

    `k` is `#{v <= t}`. Both operand lists are sorted ASCENDING (see the
    PRECONDITION below), so as `l` advances and `t` is non-decreasing, `k` is
    non-decreasing too: the answer can never lie to the LEFT of the previous
    one. A fresh `_ss_right` over the whole of `v` re-derives that each time at
    `O(log m_v)` random-access probes. Instead, gallop from the previous `k` --
    probe `k+1, k+2, k+4, k+8, ...` until it overshoots, then `_ss_right` the
    bracket -- which costs `O(log gap)`. That degrades to a sequential merge
    when the two features have similar density (tiny gaps) and to a handful of
    jumps when `m_u << m_v`, so it is never worse than either extreme.

    Measured on the 2604 x 13514 mouse colon matrix: 9.9x on this kernel, 8.0x
    on the `_null_block` it dominates, and 64.7 s -> 37.7 s end-to-end on CPU
    over 4000 genes (41.9 s -> 13.3 s under MLX).

    BIT-IDENTITY. `k` is an integer index, so any correct search returns the
    SAME integer; the loop then visits the same `u` values in the same order and
    accumulates the same float64 terms in the same order. No floating-point
    operation is added, removed, reassociated or reordered -- this is a change
    to how one index is FOUND, not to any arithmetic. Gated by
    `optimisation/gate_null_mean.py` at exactly 0.000e+00.

    PRECONDITION -- `uvals[u_lo:u_hi]` MUST be sorted ascending, or `k` will be
    wrong. Both callers in `_exact_block_mean` satisfy this by construction:
    the `plain` variant passes `vals`, sorted in `prepare_exact_stats`; the
    `inverse` variant passes `ivals = [1 - col[::-1], 1.0]`, ascending because
    reversing a descending complement restores order and the appended 1.0 is
    >= every `1 - col[i]` (all `col[i] > 0`). Any new caller must preserve it.
    """
    m_v = v_hi - v_lo
    T1 = 0.0
    k = 0
    for l in range(u_lo, u_hi):
        t = uvals[l]
        if t <= 0.0:
            continue
        w = uw[l] if weighted else 1.0
        if w == 0.0:
            continue
        # k is the previous answer and can only grow. If v[k] > t it is already
        # correct and no search is needed at all.
        if k < m_v and vvals[v_lo + k] <= t:
            # gallop: double the stride until v[hi] > t, keeping k at the last
            # index known to satisfy v[k] <= t
            step = 1
            hi = k + 1
            while hi < m_v and vvals[v_lo + hi] <= t:
                k = hi
                step <<= 1
                hi = k + step
            if hi > m_v:
                hi = m_v
            # answer lies in (k, hi]; binary search the bracket
            k = (k + 1) + _ss_right(vvals, v_lo + k + 1, v_lo + hi, t)
        T1 += w * (P[p_lo + k] + t * float(m_v - k))
    return T1


@njit(parallel=True, cache=True)
def _exact_block_mean(ff_idx, gs_idx, vals, vptr, P, pptr,
                      ivals, iw, iptr, jptr, n):
    """Per-pair MEAN for both operand variants, with no variance at all.

    WHY THIS EXISTS. `x_ind` -- the independence point that both `ESS_re` and
    `EP_re` are anchored on -- IS this mean: the exact first moment of the
    permutation distribution of `sum_i min(u_i, v_pi(i))`. The VARIANCE was
    only ever consumed by `D_ind` and the threshold flag bits, none of which
    is an ES quantity and none of which the package computes any more.

    Skipped per pair: the row-side `T2` / `sum_rowsq` / `within_row`
    accumulation, AND the entire COLUMN pass -- a second loop over every
    v-value with its own binary search, which built `sum_colsq` and
    `between_col`. Measured saving: `diag/null_variance_removal.json`.
    """
    n_ff = ff_idx.shape[0]
    n_gs = gs_idx.shape[0]
    mean_p = np.zeros((n_ff, n_gs), dtype=np.float64)
    mean_i = np.zeros((n_ff, n_gs), dtype=np.float64)
    nf = float(n)
    for i in prange(n_ff):
        gu = ff_idx[i]
        u_lo = vptr[gu]
        u_hi = vptr[gu + 1]
        iu_lo = iptr[gu]
        iu_hi = iptr[gu + 1]
        for j in range(n_gs):
            gv = gs_idx[j]
            v_lo = vptr[gv]
            v_hi = vptr[gv + 1]
            p_lo = pptr[gv]
            mean_p[i, j] = _row_T1(vals, vals, u_lo, u_hi, False,
                                   vals, v_lo, v_hi, P, p_lo, n) / nf
            mean_i[i, j] = _row_T1(ivals, iw, iu_lo, iu_hi, True,
                                   vals, v_lo, v_hi, P, p_lo, n) / nf
    return mean_p, mean_i



def null_mean_stack(scaled_matrix, fixed_feature_inds=None,
                    feature_inds=None, *, n_samples=None, stats=None,
                    dtype=np.float64):
    """The (2, n_ff, n_gs) independence-point stack, indexed by overlap_lookup.

    Index 0 is the direct statistic min(u, v), index 1 the inverse
    min(1 - u, v) -- the same order overlap_lookup uses to pick between
    overlaps and inverse_overlaps.
    """
    Mc = scaled_matrix.tocsc() if hasattr(scaled_matrix, "tocsc") else scaled_matrix
    G = Mc.shape[1]
    gs_idx = (np.arange(G) if feature_inds is None
              else np.asarray(feature_inds, dtype=np.int64))
    ff_idx = (np.arange(G) if fixed_feature_inds is None
              else np.asarray(fixed_feature_inds, dtype=np.int64))
    gs_idx = np.ascontiguousarray(gs_idx, dtype=np.int64)
    ff_idx = np.ascontiguousarray(ff_idx, dtype=np.int64)
    st = stats if isinstance(stats, ExactStats) else prepare_exact_stats(
        Mc, n_samples=n_samples)
    mp, mi = _exact_block_mean(ff_idx, gs_idx, st.vals, st.vptr, st.P, st.pptr,
                               st.ivals, st.iw, st.iptr, st.jptr, st.n)
    return np.stack([mp.astype(dtype), mi.astype(dtype)])


# ===========================================================================
# per-gene precompute -- LEVEL (run-length) mode
# ===========================================================================
# WHY THIS EXISTS. `_row_T1` walks every one of the ~m_u stored values of the
# u-role gene (median m_u ~ 843 on the 2604 x 13514 mouse colon matrix) and
# gallops into v for each one. But a gene there has a MEDIAN OF 2 DISTINCT
# non-zero values (mean 4.12, p90 7; 34.5% have exactly one), because
# `create_scaled_matrix` clips to a per-gene percentile and most genes are
# near-binary. So those ~843 iterations visit only ~4 distinct `t`, hence only
# ~4 distinct `k`, hence only ~4 distinct summands. The reference recomputes
# the same summand hundreds of times, and each recomputation costs a random
# load into a `P` array that is 91 MB at 13514 genes -- which is why this
# stage measures 57% of the A100 runtime: it is memory-bound on a table that
# does not cache. The level table is ~2.4 MB and does.
#
# EXACTNESS. Inside one u-level the reference adds the SAME float64 `X` to the
# accumulator `cnt` times in sequence. `exact=True` keeps precisely that
# addition sequence -- it changes only how `X` is FOUND, not what is added or
# in what order -- so it is bit-identical to `_row_T1` by construction. The
# `exact=False` variant collapses it to `cnt * X`, which is NOT float-equal
# (addition is not associative); it is in fact the more accurate of the two
# (~4 roundings instead of ~843), but "more accurate" is still "different",
# so it is opt-in and must clear a numeric gate rather than the 0.000e+00 one.


@dataclass
class LevelStats:
    """Run-length per-gene summary. Replaces ExactStats for the MEAN.

    Per gene g, over the stored values sorted ascending and run-length encoded
    into L_g distinct levels:

        lv [lvptr[g]:lvptr[g+1]]   L_g distinct values, ASCENDING
        cnt[lvptr[g]:lvptr[g+1]]   their integer multiplicities
        C  [cptr[g]:cptr[g+1]]     L_g+1 cumulative counts, C[0]=0, C[L]=m_g
        S  [cptr[g]:cptr[g+1]]     L_g+1 prefix sums, S[b] == P_g[C[b]]
        nnz[g]                     m_g

    `C[b]` is the reference's `k` for any `t` in level `b`: levels 0..b-1 are
    all <= t and level b is not, so `C[b] = #{v <= t}` exactly. `S` is a
    SUBSAMPLE of the reference's own `P`, not a recomputation, so every v-side
    float the kernel reads carries the bits `_row_T1` would have handed it.

    The u-role INVERSE operand list (`ivals = [1 - col[::-1], 1.0]` with
    `iw = [1...1, n - m]`) is NOT stored. It is regenerated by walking `lv`
    backwards -- `1.0 - lv[a]` is one correctly-rounded op, bit-identical to
    the numpy expression -- with the trailing `1.0 / (n - m)` entry emitted
    separately, in that order. That drops two O(nnz) arrays outright.
    """
    n: int
    n_genes: int
    lv: np.ndarray
    cnt: np.ndarray
    lvptr: np.ndarray
    C: np.ndarray
    S: np.ndarray
    cptr: np.ndarray
    nnz: np.ndarray

    @property
    def nbytes(self) -> int:
        return int(sum(a.nbytes for a in
                       (self.lv, self.cnt, self.lvptr,
                        self.C, self.S, self.cptr, self.nnz)))

    @property
    def level_ratio(self) -> float:
        """Stored levels per stored value. ~0.005 on real scaled data."""
        tot = int(self.nnz.sum())
        return float(self.lv.size) / tot if tot else 0.0


def prepare_level_stats(X, n_samples: Optional[int] = None,
                        warn_ratio: float = 0.25) -> LevelStats:
    """Run-length per-gene precompute. O(nnz log nnz), as the reference.

    `warn_ratio` guards the degenerate case: on a matrix with continuous
    values every entry is its own level, the representation costs the same
    memory AND the same inner-loop length as `prepare_exact_stats`, and the
    only symptom would otherwise be a disappointing timing.
    """
    X, data, n = _csc_columns(X, n_samples)
    G = X.shape[1]
    indptr = np.asarray(X.indptr, dtype=np.int64)

    lv_l, cnt_l, C_l, S_l = [], [], [], []
    nnz = np.zeros(G, dtype=np.int64)
    for g in range(G):
        col = np.sort(data[indptr[g]:indptr[g + 1]])
        m = col.size
        nnz[g] = m
        if m == 0:
            lv_l.append(np.zeros(0, dtype=np.float64))
            cnt_l.append(np.zeros(0, dtype=np.int64))
            C_l.append(np.zeros(1, dtype=np.int64))
            S_l.append(np.zeros(1, dtype=np.float64))
            continue
        chg = np.flatnonzero(col[1:] != col[:-1]) + 1
        starts = np.concatenate((np.zeros(1, dtype=np.int64),
                                 chg.astype(np.int64)))
        C = np.concatenate((starts, np.array([m], dtype=np.int64)))
        # the reference's own P, verbatim (see _prefix_M2)
        P = np.concatenate(([0.0], np.cumsum(col)))
        lv_l.append(np.ascontiguousarray(col[starts]))
        cnt_l.append(np.diff(C))
        C_l.append(C)
        S_l.append(np.ascontiguousarray(P[C]))

    def _flat(lst, dt):
        if not lst:
            return np.zeros(0, dtype=dt), np.zeros(1, dtype=np.int64)
        ptr = np.concatenate(([0], np.cumsum([a.size for a in lst]))).astype(np.int64)
        return np.ascontiguousarray(np.concatenate(lst), dtype=dt), ptr

    lv, lvptr = _flat(lv_l, np.float64)
    cnt, _ = _flat(cnt_l, np.int64)
    C, cptr = _flat(C_l, np.int64)
    S, _ = _flat(S_l, np.float64)
    st = LevelStats(n=n, n_genes=G, lv=lv, cnt=cnt, lvptr=lvptr,
                    C=C, S=S, cptr=cptr, nnz=nnz)
    if warn_ratio and st.level_ratio > warn_ratio:
        warnings.warn(
            f"level representation is degenerate: {st.level_ratio:.3f} levels "
            f"per stored value (> {warn_ratio}). The run-length null kernel "
            "will be no faster than the per-value one, and uses comparable "
            "memory. This is expected on continuous (non-percentile-clipped) "
            "input; create_scaled_matrix output should be ~0.005.",
            RuntimeWarning, stacklevel=2)
    return st


def estimate_level_ratio(X, n_sample: int = 256, seed: int = 0) -> float:
    """Cheap estimate of levels-per-stored-value, from a sample of genes.

    Decides whether the run-length representation is worth building at all,
    WITHOUT building it. Exact for <= n_sample genes; otherwise a uniform
    sample, which is ample because the quantity is a ratio and its spread
    across genes is small compared with the gap between the regimes it
    separates (~0.004 for percentile-clipped counts, ~0.95 for continuous).

    Deliberately does NOT go through `_csc_columns`: that clips the whole data
    array, which on a 55M-non-zero matrix is a ~444 MB temporary allocated to
    look at a few hundred columns. Only the sampled columns are read. Clipping
    is skipped too -- it can only MERGE values, so it would bias the ratio
    down, and `create_scaled_matrix` has already clipped into [0, 1] anyway.
    """
    Xc = X.tocsc() if hasattr(X, "tocsc") else X
    indptr = np.asarray(Xc.indptr, dtype=np.int64)
    data = Xc.data
    G = indptr.size - 1
    if G == 0:
        return 0.0
    cols = (np.arange(G) if G <= n_sample
            else np.random.default_rng(seed).choice(G, n_sample, replace=False))
    lev = tot = 0
    for g in cols:
        c = data[indptr[g]:indptr[g + 1]]
        if c.size:
            lev += np.unique(c).size
            tot += c.size
    return float(lev) / float(tot) if tot else 0.0


@njit(cache=True, inline="always")
def _advance_level(vlv, v0, L_v, b, t):
    """b -> #{v-levels <= t}, galloping from the previous answer.

    Same shape as the gallop in `_row_T1`, but over LEVELS. `b` is an integer
    index, so this returns what any correct search returns; `C[b]` then
    reproduces the reference's `k` exactly. Galloping rather than a plain
    two-pointer keeps the worst case at O(log gap) for the rare genes with
    hundreds of levels.
    """
    if b < L_v and vlv[v0 + b] <= t:
        step = 1
        hi = b + 1
        while hi < L_v and vlv[v0 + hi] <= t:
            b = hi
            step <<= 1
            hi = b + step
        if hi > L_v:
            hi = L_v
        b = (b + 1) + _ss_right(vlv, v0 + b + 1, v0 + hi, t)
    return b


@njit(cache=True)
def _T1_plain_lv(ulv, ucnt, u0, u1, vlv, v0, L_v, C, S, c0, m_v, exact):
    """T1 = sum_{i,j} min(u_i, v_j), u-role plain (unit weights, zeros skipped)."""
    T1 = 0.0
    b = 0
    for a in range(u0, u1):
        t = ulv[a]
        if t <= 0.0:
            continue
        b = _advance_level(vlv, v0, L_v, b, t)
        k = C[c0 + b]
        X = S[c0 + b] + t * float(m_v - k)
        c = ucnt[a]
        if exact:
            # the reference's own addition sequence, term for term. `_row_T1`
            # adds `1.0 * X`, and multiplication by 1.0 is exact, so `X` here
            # is the identical float64.
            for _ in range(c):
                T1 += X
        else:
            T1 += float(c) * X
    return T1


@njit(cache=True)
def _T1_inv_lv(ulv, ucnt, u0, u1, m_u, vlv, v0, L_v, C, S, c0, m_v, n, exact):
    """T1 = sum_{i,j} min(1 - u_i, v_j), over ALL n samples of u.

    Mirrors the reference's reflected weighted list `ivals`/`iw`:
      * walking `lv` backwards yields `1 - col` in ASCENDING order,
      * the trailing `1.0` with weight `n - m_u` is emitted separately and
        last, exactly as the reference stores it. It is deliberately NOT
        merged with the `1 - 0.0 == 1.0` level that explicit stored zeros
        would create, because the reference adds those two as separate terms
        -- and in that same order, the stored-zero level being the last of the
        reflected run.
    """
    T1 = 0.0
    b = 0
    for idx in range(u1 - u0):
        a = u1 - 1 - idx
        t = 1.0 - ulv[a]
        if t <= 0.0:                      # only when the value is exactly 1.0
            continue
        b = _advance_level(vlv, v0, L_v, b, t)
        k = C[c0 + b]
        X = S[c0 + b] + t * float(m_v - k)
        c = ucnt[a]
        if exact:
            for _ in range(c):
                T1 += X
        else:
            T1 += float(c) * X
    w = float(n - m_u)                    # the n - m_u structural zeros of u
    if w != 0.0:
        t = 1.0
        b = _advance_level(vlv, v0, L_v, b, t)
        k = C[c0 + b]
        T1 += w * (S[c0 + b] + t * float(m_v - k))
    return T1


@njit(parallel=True, cache=True)
def _level_block_mean(ff_idx, gs_idx, lv, cnt, lvptr, C, S, cptr, nnz, n, exact):
    """One (fixed feature, gene) pair per worker. Shape-matched to the device twin."""
    n_ff = ff_idx.shape[0]
    n_gs = gs_idx.shape[0]
    mean_p = np.zeros((n_ff, n_gs), dtype=np.float64)
    mean_i = np.zeros((n_ff, n_gs), dtype=np.float64)
    nf = float(n)
    for i in prange(n_ff):
        gu = ff_idx[i]
        u0 = lvptr[gu]
        u1 = lvptr[gu + 1]
        m_u = nnz[gu]
        for j in range(n_gs):
            gv = gs_idx[j]
            v0 = lvptr[gv]
            L_v = lvptr[gv + 1] - v0
            c0 = cptr[gv]
            m_v = nnz[gv]
            mean_p[i, j] = _T1_plain_lv(lv, cnt, u0, u1,
                                        lv, v0, L_v, C, S, c0, m_v,
                                        exact) / nf
            mean_i[i, j] = _T1_inv_lv(lv, cnt, u0, u1, m_u,
                                      lv, v0, L_v, C, S, c0, m_v, n,
                                      exact) / nf
    return mean_p, mean_i


def null_mean_stack_levels(scaled_matrix, fixed_feature_inds=None,
                           feature_inds=None, *, n_samples=None, stats=None,
                           dtype=np.float64, exact=True):
    """Drop-in replacement for `null_mean_stack`, run-length backed.

    `exact=True` (the default, and what the pipeline ships) is bit-identical
    to `null_mean_stack`. `exact=False` differs at ~1e-15 relative and must
    not be enabled without clearing a numeric gate.
    """
    Mc = scaled_matrix.tocsc() if hasattr(scaled_matrix, "tocsc") else scaled_matrix
    G = Mc.shape[1]
    gs_idx = (np.arange(G) if feature_inds is None
              else np.asarray(feature_inds, dtype=np.int64))
    ff_idx = (np.arange(G) if fixed_feature_inds is None
              else np.asarray(fixed_feature_inds, dtype=np.int64))
    gs_idx = np.ascontiguousarray(gs_idx, dtype=np.int64)
    ff_idx = np.ascontiguousarray(ff_idx, dtype=np.int64)
    st = stats if isinstance(stats, LevelStats) else prepare_level_stats(
        Mc, n_samples=n_samples)
    mp, mi = _level_block_mean(ff_idx, gs_idx, st.lv, st.cnt, st.lvptr,
                               st.C, st.S, st.cptr, st.nnz, st.n, bool(exact))
    return np.stack([mp.astype(dtype), mi.astype(dtype)])

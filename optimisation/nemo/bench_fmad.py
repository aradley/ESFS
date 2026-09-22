"""Stage A1: what does forbidding FMA contraction actually cost?

    python bench_fmad.py [N_GENES]

`-fmad=false` is not a tuning choice, it is the price of bit-identity: nvcc
otherwise fuses `T1 += w * (P[k] + t*(m_v-k))` into two FMAs, keeping the
intermediate product at full width. That is *more* accurate and therefore a
DIFFERENT answer from the CPU's rounded one.

This measures the price and confirms it is a real price -- i.e. that the fused
build genuinely diverges. A fused build that matched exactly would mean the flag
was doing nothing and our bit-identity claim rested on luck.
"""
import os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "src"))
sys.path.insert(0, os.path.join(HERE, ".."))

from esfs import es_null, backend_cuda      # noqa: E402
import gate_null_mean as G                  # noqa: E402


def timeit(fn, n=5):
    fn()                                     # warm / compile
    ts = []
    for _ in range(n):
        t0 = time.perf_counter(); fn(); ts.append(time.perf_counter() - t0)
    return min(ts), float(np.median(ts))


def main():
    n_genes = int(sys.argv[1]) if len(sys.argv) > 1 else 4000
    G.COLON = os.environ.get("COLON_H5AD", G.COLON)
    M = G._colon_slice(n_genes)
    st = es_null.prepare_exact_stats(M)
    idx = np.arange(st.n_genes, dtype=np.int64)

    print(f"colon slice: {n_genes} genes, {st.n} samples, "
          f"{int(st.nnz.sum()):,} non-zeros\n")

    out = {}
    for fmad in (False, True):
        best, med = timeit(lambda: backend_cuda.null_mean_stack_cuda(
            st, idx, idx, fmad=fmad))
        out[fmad] = (backend_cuda.null_mean_stack_cuda(st, idx, idx, fmad=fmad),
                     best, med)
        print(f"  -fmad={'true (fused, DEFAULT nvcc)' if fmad else 'false (shipping)':<32s} "
              f"best {best:7.4f}s  median {med:7.4f}s")

    cpu = es_null.null_mean_stack(M, stats=st)
    a, b = out[False][0], out[True][0]
    print()
    print(f"  unfused vs CPU : max|d| = {np.abs(a - cpu).max():.3e}  "
          f"{'EXACT' if np.array_equal(a, cpu) else 'MISMATCH'}")
    print(f"  fused   vs CPU : max|d| = {np.abs(b - cpu).max():.3e}  "
          f"{'EXACT' if np.array_equal(b, cpu) else 'differs (expected)'}")
    cost = (out[False][1] / out[True][1] - 1.0) * 100.0
    print(f"\n  cost of -fmad=false: {cost:+.1f}%  "
          f"({out[False][1]:.4f}s vs {out[True][1]:.4f}s, best-of-5)")


if __name__ == "__main__":
    main()

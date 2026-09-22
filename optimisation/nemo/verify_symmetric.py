"""Stage A3: does nanmaximum behave correctly under CuPy?

`ensure_symmetric` now calls `nanmaximum(arr, arr.T)` on every backend. Two
things need checking on a real device rather than assumed from NumPy:

  1. `nanmaximum` MUTATES both arguments in place, and `arr.T` is a VIEW of
     `arr` -- so both writes land in the same buffer. On NumPy the result is
     still correct (the operations are idempotent on the aliased positions),
     but CuPy's masked assignment to a transposed view is a different code path.
  2. The NaN semantics must match: a one-sided NaN is HEALED, and NaN survives
     only where both [i,j] and [j,i] are NaN.
"""
import os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "src"))

import esfs                                   # noqa: E402
from esfs import backend                      # noqa: E402
import esfs.ESFS as K                         # noqa: E402


def make(n=200, seed=3):
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(n, n))
    a = (a + a.T) / 2                         # symmetric base
    a[rng.random((n, n)) < 0.01] = np.nan     # one-sided NaNs
    a[rng.random((n, n)) < 0.005] = np.inf
    i = rng.integers(0, n, 40); j = rng.integers(0, n, 40)
    a[i, j] = np.nan; a[j, i] = np.nan        # some genuinely two-sided
    return a


def main():
    base = make()

    esfs.use_cpu(); backend.configure(gpu=False, upcast=True, verbose=False)
    cpu = K.ensure_symmetric(base.copy())
    print(f"  CPU : finite={np.isfinite(cpu).sum():6d}  nan={np.isnan(cpu).sum():5d}  "
          f"symmetric={np.array_equal(cpu, cpu.T, equal_nan=True)}")

    esfs.use_gpu(); backend.configure(gpu=True, upcast=True, verbose=False)
    if not K.USING_GPU:
        sys.exit("use_gpu() did not select CUDA -- aborting rather than "
                 "reporting a CPU result as a GPU one")
    import cupy as cp
    gpu = K.ensure_symmetric(cp.asarray(base.copy()))
    gpu = cp.asnumpy(gpu)
    print(f"  CUDA: finite={np.isfinite(gpu).sum():6d}  nan={np.isnan(gpu).sum():5d}  "
          f"symmetric={np.array_equal(gpu, gpu.T, equal_nan=True)}")

    ok = np.array_equal(cpu, gpu, equal_nan=True)
    print(f"\n  CPU vs CUDA identical: {ok}")
    if not ok:
        d = np.abs(np.nan_to_num(cpu) - np.nan_to_num(gpu))
        print(f"  max|d|={d.max():.3e}  nan_mismatch="
              f"{int((np.isnan(cpu) != np.isnan(gpu)).sum())}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()

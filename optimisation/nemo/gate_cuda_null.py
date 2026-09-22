"""Exact-agreement gate: CUDA `_exact_block_mean` vs the numba one.

    python gate_cuda_null.py [--colon N_GENES]

Requires 0.000e+00 on BOTH legs. Per the brief, a non-zero result here is a
blocker, not a tolerance to widen -- so this exits non-zero on any difference.

It reuses `gate_null_mean._battery()` so the CPU and GPU paths are judged on
exactly the same matrices as the CPU-side gate, including the edge cases.
"""
import os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "src"))
sys.path.insert(0, os.path.join(HERE, ".."))

from esfs import es_null                      # noqa: E402
from esfs import backend_cuda                 # noqa: E402
import gate_null_mean as G                    # noqa: E402


def run(name, M):
    st = es_null.prepare_exact_stats(M)
    idx = np.arange(st.n_genes, dtype=np.int64)

    t0 = time.perf_counter()
    cpu = es_null.null_mean_stack(M, stats=st)
    t_cpu = time.perf_counter() - t0

    backend_cuda.null_mean_stack_cuda(st, idx[:2], idx[:2])   # warm/compile
    t0 = time.perf_counter()
    gpu = backend_cuda.null_mean_stack_cuda(st, idx, idx)
    t_gpu = time.perf_counter() - t0

    exact = np.array_equal(cpu, gpu)
    delta = float(np.abs(cpu - gpu).max()) if cpu.size else 0.0
    print(f"  {name:22s} shape={str(cpu.shape):18s} max|cpu-gpu|={delta:.3e} "
          f"{'EXACT' if exact else 'MISMATCH'}   cpu {t_cpu:7.3f}s  gpu {t_gpu:7.3f}s"
          + (f"  ({t_cpu/t_gpu:5.1f}x)" if t_gpu > 0 and t_cpu > 0.05 else ""))
    return exact


def main():
    cases = G._battery()
    if "--colon" in sys.argv:
        n = int(sys.argv[sys.argv.index("--colon") + 1])
        G.COLON = os.environ.get("COLON_H5AD", G.COLON)
        cases.append((f"colon_{n}", G._colon_slice(n)))

    ok = all([run(nm, M) for nm, M in cases])
    print("\n" + ("PASS: CUDA is bit-identical to the numba kernel"
                  if ok else "FAIL: CUDA diverges -- BLOCKER, do not ship"))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()

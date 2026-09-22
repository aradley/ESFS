#!/bin/bash
#SBATCH --job-name=esfs_smoke
#SBATCH --partition=ga100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:15:00
#SBATCH --output=/flask/scratch/briscoej/radleya/esfs_v3/logs/smoke_%j.out
#SBATCH --error=/flask/scratch/briscoej/radleya/esfs_v3/logs/smoke_%j.err
#
# Does the GPU stack actually work, and is float64 real on this device?
#
# The brief's rule is loud failure: "mx.metal.is_available() is optimistic ...
# Selection succeeding is not evidence the device works -- run something."
# Same applies here, so this runs real float64 arithmetic and checks the answer
# rather than trusting that `import cupy` succeeded.

set -euo pipefail
ENVP=/nemo/lab/briscoej/home/users/radleya/.conda/envs/esfs_v3_cuda/bin/python

echo "=== node ==="; hostname; nvidia-smi --query-gpu=name,memory.total,compute_cap,driver_version --format=csv

$ENVP - <<'PY'
import cupy as cp, numpy as np

d = cp.cuda.Device()
props = cp.cuda.runtime.getDeviceProperties(d.id)
print("device      :", props["name"].decode())
print("capability  :", f"{props['major']}.{props['minor']}")
print("total mem   :", f"{props['totalGlobalMem']/2**30:.1f} GiB")
print("CUDA runtime:", cp.cuda.runtime.runtimeGetVersion())

# float64 must be real, not emulated/downcast: build a sum that is only
# correct in double precision (1 + 2^-40 is indistinguishable in float32).
eps = np.float64(2.0)**-40
x = cp.full(1 << 20, 1.0, dtype=cp.float64) + cp.float64(eps)
got = float(cp.sum(x - 1.0))
want = float((1 << 20) * eps)
print(f"float64 test: got {got:.17g} want {want:.17g} "
      f"-> {'REAL float64' if abs(got-want) < 1e-12*want else 'NOT float64'}")

# raw kernel path -- this is what the _exact_block_mean port will use
k = cp.RawKernel(r'''
extern "C" __global__ void dsum(const double* a, double* o, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) { double s = 0.0; for (int j = 0; j <= i % 17; ++j) s += a[i] / (j + 1.0); o[i] = s; }
}''', 'dsum')
a = cp.arange(1024, dtype=cp.float64)
o = cp.zeros(1024, dtype=cp.float64)
k((4,), (256,), (a, o, np.int32(1024)))
cp.cuda.Stream.null.synchronize()
print("RawKernel float64: OK, checksum =", f"{float(o.sum()):.17g}")
PY

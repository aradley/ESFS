"""Compare two gate artefacts and require exact agreement.

    python compare.py <a.json|a.npz> <b.json|b.npz> [--allow-same-module]

Exit status is 0 only if every shared array matches at exactly `0.000e+00` with
identical NaN patterns. Anything else is a failure -- per the optimisation brief,
"within tolerance" is not the bar, and a change that cannot hold zero stops being
an optimisation and becomes a decision for Arthur.

THE MODULE ASSERTION. Both artefacts record the `__file__` of the package that
produced them, and this script refuses to compare two artefacts from the SAME
module. `ESFS2/` ships an `esfs` alias package that rebinds `sys.modules`, so
with both trees on `sys.path` an `import esfs` can silently resolve to ESFS2 and
a build gets compared with itself -- which has already produced one meaningless
`0.000e+00` in this project's history. A self-comparison always passes, so
without this check a green run proves nothing.

Pass `--allow-same-module` for the legitimate same-build case: before/after
snapshots of one package across an edit (`gate_array_path.py`,
`gate_null_mean.py`). Never pass it for a ref-vs-new comparison.
"""
from __future__ import annotations

import json
import sys

import numpy as np


def _load(path):
    """-> (dict of name -> ndarray, module string or None)."""
    if path.endswith(".npz"):
        z = np.load(path, allow_pickle=True)
        d = {k: z[k] for k in z.files}
        mod = str(d.pop("module")) if "module" in d else None
        return {k: np.asarray(v, dtype=np.float64) for k, v in d.items()}, mod
    with open(path) as fh:
        raw = json.load(fh)
    mod = raw.get("module")
    out = {}
    for k, v in raw.items():
        if k == "module" or v is None:
            continue
        arr = np.asarray(v, dtype=np.float64)
        if arr.ndim:                      # skip scalars (timings, counts)
            out[k] = arr
    return out, mod


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    pa, pb = sys.argv[1], sys.argv[2]
    allow_same = "--allow-same-module" in sys.argv

    a, mod_a = _load(pa)
    b, mod_b = _load(pb)

    print(f"A {pa}\n  module: {mod_a}")
    print(f"B {pb}\n  module: {mod_b}")

    if not allow_same:
        if mod_a is None or mod_b is None:
            sys.exit("FAIL: artefact is missing its 'module' provenance stamp; "
                     "cannot prove these came from different builds.")
        if mod_a == mod_b:
            sys.exit(f"FAIL: both artefacts came from the SAME module\n"
                     f"  {mod_a}\n"
                     "This is the esfs/esfs2 alias collision -- the comparison "
                     "would be a build against itself and would pass "
                     "meaninglessly. Run each side in its own process with only "
                     "one tree on sys.path. (Use --allow-same-module only for a "
                     "deliberate before/after snapshot of one build.)")

    shared = sorted(set(a) & set(b))
    only_a, only_b = sorted(set(a) - set(b)), sorted(set(b) - set(a))
    if only_a or only_b:
        print(f"  note: only in A: {only_a}   only in B: {only_b}")
    if not shared:
        sys.exit("FAIL: no shared arrays to compare.")

    bad = 0
    for k in shared:
        x, y = a[k], b[k]
        if x.shape != y.shape:
            print(f"  {k:26s} FAIL shape {x.shape} vs {y.shape}")
            bad += 1
            continue
        # NaN and +/-Inf are both PATTERNS to be matched, not magnitudes to be
        # subtracted. EP legitimately carries +Inf now (a perfect sort), and
        # `Inf - Inf` is NaN, which would otherwise show up as a spurious failure.
        nx, ny = np.isnan(x), np.isnan(y)
        ix, iy = np.isinf(x), np.isinf(y)
        nan_mismatch = int((nx != ny).sum())
        # sign matters: +Inf and -Inf are different answers
        inf_mismatch = int((ix != iy).sum()
                           + ((ix & iy) & (np.sign(x) != np.sign(y))).sum())
        both = ~nx & ~ny & ~ix & ~iy
        delta = np.abs(x[both] - y[both])
        mx = float(delta.max()) if delta.size else 0.0
        ok = (mx == 0.0) and nan_mismatch == 0 and inf_mismatch == 0
        bad += (not ok)
        print(f"  {k:26s} max|a-b|={mx:.3e}  nan_mismatch={nan_mismatch}  "
              f"inf_mismatch={inf_mismatch}  {'ok' if ok else 'FAIL'}")

    print(f"\n{'PASS' if not bad else 'FAIL'}: "
          f"{len(shared) - bad}/{len(shared)} arrays exactly identical")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()

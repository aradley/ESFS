# Brief: optimising ESFS v3

You are picking up a package that is **numerically finished and too slow**. The
theory is settled, the outputs are validated against a reference build to the
last bit, and your job is to make it faster **without changing a single output
value**. Read the hard constraint before anything else.

---

## 0. The hard constraint

**Every output must stay bit-identical.** Not "within tolerance" — identical.

The reason is not fussiness. v3 changes what ESS and EP *mean* on continuous
data (see §2), and the only evidence that it changes them *correctly* is a set
of exact comparisons against a reference build. A reordered sum that shifts a
value by 1e-16 destroys that evidence and there is no cheap way to rebuild it.

Two gates decide this, both in `optimisation/` (§6):

| gate | requirement |
|---|---|
| `gate_synthetic.py` | `0.000e+00` on `ESSs`, `EPs`, `SWs`, `SGs`, binary **and** continuous |
| `gate_colon.py` | `0.000e+00` on `ESSs` and `EPs` over **91,307,341** real gene pairs, 0 NaN-pattern mismatches |

Run both before and after every change. A change that cannot keep them at zero
is not automatically forbidden — but it stops being an optimisation and becomes
a decision for the maintainer, so surface it rather than taking it.

Corollary: **do not reorder floating-point accumulation.** Hoisting a repeated
computation is safe (same inputs, same function, same order). Summing the same
terms in a different order is not.

---

## 1. Where everything is

| what | where |
|---|---|
| the package | `ES_Theory_2026/ESFS_v3/` — installable, `import esfs`, version `3.0.0` |
| the two files that differ from v2 | `src/esfs/ESFS.py` (modified), `src/esfs/es_null.py` (new) |
| untouched from v2 | `backend.py`, `backend_mlx.py`, `plotting.py`, `__init__.py` |
| the reference build | `ES_Theory_2026/ESFS2/` — importable as `esfs2`, what the gates compare against |
| published v2, for baselines | `github.com/aradley/ESFS` branch `memory_optimised`, commit `8f405bf` |
| test data | `ESFS_Paper/Paper_Submission/Data/Paragi2022_Mouse_Colon_Example/ES_adata.h5ad` (2604 cells x 13514 genes) |
| gates and benchmarks | `ESFS_v3/optimisation/` |
| the provenance record | `ESFS_v3/v3_verification.json` — every gate and measurement behind the claims here |

**Import-name hazard.** `ESFS2/` ships an `esfs` alias module. If both are on
`sys.path`, `import esfs` may resolve to the wrong one and a comparison will
silently compare a package with itself. This has already produced one
meaningless "0.000e+00" in this project's history. **Run the two builds in
separate processes** — that is why the gate scripts are separate invocations
rather than one script.

---

## 2. What the package computes, in one page

For a pair of features `u`, `v` over `n` samples, ES works on the **overlap**
`x = Σᵢ min(uᵢ, vᵢ)` and the conditional entropy `CE(x)` along one of four
curves. Three landmarks on that curve matter:

- **`min_overlap` / `max_overlap`** — the ends, set by the marginals
- **`apex_x`** — where `CE` is maximal, with height `ind_E = CE(apex_x)`
- **`x_ind`** — the **independence point**: the overlap you expect if `u` and
  `v` are independent

On **binary** features `x_ind == apex_x` exactly. On **continuous** features
they are different points, and v2 wrongly used the apex for both jobs. v3's
entire change is to anchor on `x_ind` instead. Everything downstream —
`SD` (sort direction), `SW`, `SG`, `EP` — is measured from `x_ind`, while the
apex survives as a **landmark the traversal path routes over** (`_tv_path`).

This is why the binary case is a regression test for free: v3 must reproduce v2
exactly on binary data, and does.

### `x_ind` is the expensive new quantity

`x_ind` is the exact first moment of the permutation distribution of the
overlap:

```
x_ind = E_π[ Σᵢ min(uᵢ, v_π(i)) ] = (1/n) Σᵢ Σⱼ min(uᵢ, vⱼ)
```

i.e. **the mean of all pairwise minima between two value multisets**. A second
"inverse" leg uses `min(1 − uᵢ, vⱼ)`.

The naive form is O(n²) per pair; `es_null.py` computes it in O(nnz · log n)
per pair with sorted values, prefix sums and binary search (`_ss_right`,
`_prefix_M2`, `_row_T1`, `_exact_block_mean`). v2 computes **nothing** of this
— it is genuinely new work, and it is now the bottleneck.

Note the asymmetry, measured: the **direct** leg is symmetric in the pair
(`x_ind(A,B) == x_ind(B,A)`), the **inverse** leg is not. See §5.

---

## 3. Where the time goes — measured, not guessed

Mouse colon, 2604 x 13514, 91.3 M pairs, 16 CPU cores, no GPU:

| | seconds |
|---|---|
| published v2 (no independence point at all) | **74.9** |
| v3 as delivered | **424.9** |
| — of which the independence point | **263.4 (62%)** |
| — of which the metric loop | **161.5 (38%)** |

Subset benchmarks (`bench_subset.py`, 4000 genes, 16 cores): v2 14.5 s, v3
70.4 s.

**The independence point is CPU-only.** It is numba, and there is no GPU
implementation. So on any accelerated backend its share is *larger* than 62%,
because the metric half accelerates and it does not. On an Apple-silicon Mac with MLX active the full
colon run sits around 11 minutes against v2's 2:15.

This is the single most important fact in this brief: **the headline target is
`es_null._exact_block_mean`, not the metric kernels.**

---

## 4. Architecture: which code runs on which backend

`backend.py` exposes `use_cpu()`, `use_mlx()`, `use_gpu()` and sets three
globals read throughout `ESFS.py`: `USING_GPU`, `USING_MLX`, `xp`.

**The trap:** `use_mlx()` sets `xp = numpy` and `USING_GPU = False`. MLX is used
for exactly one thing — the custom Metal overlaps kernel
`backend_mlx.overlaps_and_inverse_mlx`. Everything else under MLX is NumPy.

`ESFS.py` implements the metric arithmetic **three times**:

| # | function | reached when |
|---|---|---|
| 1 | `_fused_overlap_ess_numba` (l.1735) | `not USING_GPU and not USING_MLX` — plain CPU |
| 2 | `common_ES_metrics_batched` (l.2121) via `calc_ESSs_vec` | **MLX and CUDA both take this** |
| 3 | `_calc_ess_numba` (l.1607) | `ES_CCF` only |

Copies 1 and 3 call `_curve_metrics` (l.1385); copy 2 calls
`_curve_metrics_vec` (l.1532). These two must agree elementwise — they are
checked against each other at ~8e-07 (float32 array arithmetic vs float64
scalar), which is a pre-existing property of the two-path design, not drift.

So: **MLX and CUDA share the array path for metrics, and both fall back to
numba-on-CPU for the independence point.** One GPU implementation of the null
mean per backend would help both.

### Backend constraints

- **Metal cannot do float64.** `backend_mlx.py` raises
  `"float64 is not supported on Metal GPUs (Apple Silicon)"` rather than
  downcasting, and the Metal kernel is compiled `float` vs `double` on that
  flag. `backend.configure(upcast=True)` means float64 and is CPU-only.
- **`mx.metal.is_available()` is optimistic.** In a sandbox with no Metal device
  it returned `True` while every operation then raised
  `No Metal device available`. Selection succeeding is not evidence the device
  works — run something.
- **CUDA path:** `USING_GPU = True` makes `xp` CuPy and `arr_mod = xp`, so the
  array path runs on device. There is a live subtlety here: results computed on
  the host must be moved back with `xp.asarray(...)` before entering device
  arithmetic. One such cast was accidentally dropped during the v3 port and
  restored — `_exact_column_sums` in `calc_es_metrics_vec`. **Preserve those
  casts.** Neither GPU path has ever been executed: no Metal and no NVIDIA
  device was available where v3 was built. You will be the first to run either.

### Nemo (the institute HPC)

Nothing is known about it here — do not assume. Discover, then record what you
find: scheduler and partitions, CUDA toolkit version, whether CuPy is
installable or must come from a module, GPU model and memory, and whether the
colon `.h5ad` can be staged there. A 2.92 GB `(2, 13514, 13514)` float64 stack
is the full-scale intermediate, so check device memory before assuming the
whole matrix fits.

---

## 5. Already done, and already refuted — do not redo these

**Done (both bit-identical, both gated):**

1. **Scalar fusion.** `_reanchored_sorting` + `_epre` merged into
   `_curve_metrics`, which also absorbed the kernel's `CE` NaN guard. The
   anchor geometry (`x_ref`, `SD`, endpoint, `min_E`, `ref_E`, `ce_end`) was
   being derived three times; now once. 5 `_ce_at` + 2 `_min_e_at` per
   pair-curve down to 3 + 1. Full colon 516.9 s → 424.9 s; 4000-gene subset
   168.7 s → 70.4 s; `ES_CCF` 111.1 s → 28.4 s.
2. **Array fusion.** `_reanchored_sorting_vec` + `_epre_vec` merged into
   `_curve_metrics_vec`. On that path each duplicate is a full array pass
   through `_wbe_vec`: 12 weighted-entropy passes per curve down to 6.
   400x400 array call 0.15 s → 0.10 s.

**Refuted, with the measurement that killed each:**

1. **Reuse `min_E` for `ce_end`** to drop a third `_ce_at`. Over 200,000 random
   configurations `max |CE(endpoint) − min_E| = 2.772e-01`. Different
   quantities.
2. **Exploit `x_ind` symmetry** to halve the `Self` case. The direct leg is
   bit-symmetric on continuous and binary data (`0.000e+00`) but only
   `5.68e-14` on sparse data; the **inverse leg is not symmetric at all**
   (max deviation 33.4 / 52.0 / 465.0 across three families) because it
   complements one operand only. Best case a quarter of the cost, and not
   bit-identically.
3. **Blaming MLX or the branch for the slowdown.** Measured on CPU with no GPU
   anywhere: v2 14.5 s, v3 168.7 s on the same 4000 genes. It was never a
   backend issue.

---

## 6. The gates, and how to run them

From the directory containing both `ESFS_v3/` and `ESFS2/`:

```bash
# 1. synthetic, both feature types -- fast, run constantly
python gate_synthetic.py ref binary     _g_ref_binary.json
python gate_synthetic.py new binary     _g_new_binary.json
python gate_synthetic.py ref continuous _g_ref_continuous.json
python gate_synthetic.py new continuous _g_new_continuous.json
# then compare: every max|ref-new| must be 0.000e+00

# 2. the decisive one -- 91.3 M real pairs, ~10 min per side
python gate_colon.py ref _colon_ref.json
python gate_colon.py new _colon_new.json

# 3. the array/GPU path, on CPU, via a numpy alias module so the
#    `xp_mod is not np` branch is taken and is testable without a device
python gate_array_path.py _arr_before.npz     # BEFORE your change
python gate_array_path.py _arr_after.npz      # AFTER
# require 0.000e+00 on ESS, D, O, SW, SG

# 4. timings
python bench_subset.py v2 ; python bench_subset.py v3
python bench_v2_full.py
```

Every script asserts `a["module"] != b["module"]` before comparing — keep that.
It is what catches the alias collision described in §1.

**numba cache:** set `NUMBA_CACHE_DIR` to a directory **of its own for each
build**. Sharing one between v2, ESFS2 and v3 has produced
`cannot cache function ... no locator available` failures. The cache is keyed on
source, so any edit triggers a recompile — expect ~1 minute of silence on the
first run after a change, and do not mistake it for a hang.

---

## 7. Suggested order of attack

1. **`_exact_block_mean` on GPU** — 62% of runtime, nothing else comes close.
   It is `@njit(parallel=True)` over fixed features; each pair is an
   independent O(nnz · log n) reduction, which maps onto one thread per
   (fixed feature, gene) pair. `backend_mlx.overlaps_and_inverse_mlx` is the
   model to copy: same inputs (two CSC matrices), same shape of output, a
   kernel that already exists and works. Write the Metal version first (it is
   the backend in day-to-day use), then CUDA for Nemo.
   **Ship it with an exact-agreement test against the numba version** —
   `null_mean_stack` on the same matrices, requiring `0.000e+00` — and treat a
   non-zero result as a blocker, not a tolerance to widen. Float32 on device
   will *not* reproduce a float64 CPU sum; plan for float64 on CUDA, and on
   Metal expect to have to argue the case rather than assume it.
2. **Algorithmic improvement to the same quantity.** Before writing GPU code,
   consider whether O(nnz · log n) per pair is really the floor. The double sum
   `Σᵢⱼ min(uᵢ, vⱼ)` over two sorted multisets is a well-studied shape and the
   current implementation was written for correctness, not speed. A better
   algorithm would beat a GPU port of a mediocre one, and would help CPU users
   too. Any change here must keep summation order — or come with a fresh
   bit-identity argument.
3. **The metric loop (161.5 s)** is now the smaller half. v3 does 3 `_ce_at` +
   1 `_min_e_at` per pair-curve against v2's 1 + 1; the remaining duplication
   is between the kernel and `_curve_metrics`, and it is thin. Low ceiling.
4. **`ES_CCF`** already dropped 111.1 s → 28.4 s and uses a closed-form
   independence point (`identify_max_ESSs_vec`) rather than the general
   machinery. Probably done.

---

## 8. What must not change

- **The theory.** Curve definitions, `min_E`/`D`/`O`, overlap bounds, case
  tables, `_safe_wbe`, `_safe_plogp`, the selection rule, and the anchoring on
  `x_ind`. If an optimisation appears to require changing a formula, it is a
  question for the maintainer, not a refactor.
- **The public API.** 28 public functions, same names as v2.
  `save_matrices=("ESSs","EPs")` keeps its meaning; `varm` keys keep theirs. A
  v2 notebook must run unchanged and simply get v3's numbers.
- **The apex.** It is no longer the reference point but it is still a landmark:
  `_tv_path` tests whether `apex_x` lies between two overlaps, and the `SW`
  denominator uses `2·ind_E − ref_E` on that branch. `max_ent_options` stays.
- **Loud failure.** No silent fallbacks. If a device is unavailable or a kernel
  cannot compile, raise — do not quietly drop to CPU and report a timing that
  means something else. This package has a history of exactly that class of
  mistake and each instance cost real time.

---

## 9. Open items inherited from the v3 build

- Neither GPU path has been executed. Both are verified by reading the backend
  wiring only.
- `ES_CCF`'s *output* has never been compared against ESFS2's on the same data
  — only its closed-form independence point (to 1.74e-15) and the fact that it
  completes. Worth closing while you are in there.
- The array path has never been compared directly against ESFS2's array path;
  that function returns a differently ordered tuple and the mapping was not
  established. The array path *is* checked against v3's own numba path (~8e-07)
  and, since the array fusion, against a pre-fusion snapshot of itself (exact).

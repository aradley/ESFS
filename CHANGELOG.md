# Changelog

All notable changes to ESFS will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [3.0.2] - 2026-11-30

### Added
- `SeuratESFS/`: an R package that runs the ESFS workflow on Seurat objects. It depends on three CRAN
  packages (`reticulate`, `Matrix`, `SeuratObject`) and provisions Python and `esfs` itself.
- Each folder of `Example_Workflows/` holds the workflow as an R Markdown notebook beside the Python notebook.
- `Example_Workflows/Environments/`: the package versions of the environments the workflows were run in.
- `LICENSE`: both packages are released under the MIT licence.

### Fixed
- `scikit-misc` is now a dependency. Scanpy's `seurat_v3` highly variable gene ranking, used by the
  example workflows, needs it.
- `write_h5ad()` could still fail on pandas 3 when a text column of `obs` or `var`
  held labels that sort past "9", such as Leiden cluster labels. anndata converts
  text columns to categoricals as it writes, which brought the nullable `str` dtype
  back after it had been sanitised. Text columns are now converted to categoricals
  first and sanitised afterwards.
- `ES_FMG()`: after a reheat the working set could hold the same cluster more than
  once. Repeated entries are now replaced with clusters not yet in the set, so the
  set always holds N distinct clusters.

### Changed
- `Example_Workflows/` now holds one folder for each of the four datasets of the manuscript
  (human embryo, mouse colon, mouse neural tube, human glioblastoma). Each folder has the
  ESFS workflow notebook, the code that draws the figure panels, the comparison analyses,
  and the saved outputs behind the published figures in `Paper_Outputs/`. Code writes only
  to `Outputs/`.
- The README and documentation describe ESFS as two parts: cell neighbourhoods in gene
  expression space, and unsupervised marker gene identification.
- The installation instructions install from the `main` branch.

## [3.0.1] - 2026-11-02

### Added
- `write_h5ad()` and `sanitise_string_dtypes()`. pandas 3 stores text in a nullable
  `str` dtype that anndata refuses to write, so saving an AnnData object fails with
  `allow_write_nullable_strings is False`. The dtype is not introduced by anything
  the user does: pandas re-infers it when an existing `.h5ad` is read back in, so a
  workflow that loads one and saves it again hits this. Both helpers coerce the
  dtype back to object, which — unlike toggling the anndata setting — keeps the
  written file readable by older anndata.
- `random_state` and `max_swaps` arguments to `ES_FMG()`. The search starts from a
  random set of N clusters and re-randomises a quarter of them at each reheat, so
  runs were not reproducible; `random_state` fixes both. `max_swaps` caps the swaps
  per reheat and defaults to `50 * N`.

### Fixed
- `ES_FMG()` could alternate between two states indefinitely. The predicted gain is
  computed from the float32 ESS matrix while the score is recomputed in full, so at
  the level of floating point noise each state can look like an improvement on the
  other and the `> 0` test never stops the loop. A score that does not actually
  increase is now treated as convergence.
- `ES_FMG()` raised `NameError` instead of returning when the search converged
  before making a single swap.
- `ES_CCF()` built its max combinatorial ESS frame with a `var_names` index, which
  carries the pandas 3 string dtype independently of `obs` and `var`. The `.h5ad`
  write then failed inside `varm` after `X`, `obs` and `var` had already been
  written, leaving a partial file that opens but holds no layers. The frame is now
  built with an object index.
- `mx.metal.clear_cache()` is deprecated in current MLX and printed a warning on
  every chunk. `mx.clear_cache()` is used where available, with the old spelling
  kept as a fallback for the declared MLX floor.

### Changed
- `plot_gene_cluster_cell_UMAPs()` takes `legend_marker_scale="auto"` by default
  instead of `1.0`, sizing legend swatches to a fixed legible area rather than
  inheriting `marker_size`, which on a dense UMAP is too small to see. Pass a number
  to get the old behaviour. `plot_top_ranked_genes_UMAP()` now lays its legend out
  below the panel in as many columns as fit, rather than floating it over the data.
- `pandas` dependency widened from `<3.0` to `<4.0`.
- `Example_Workflows/` now ships the peri-implantation human embryo and Delile 2019
  mouse neural tube notebooks only; the mouse colon and human glioblastoma examples
  have been removed. Both remaining notebooks take their data path from a single
  `path = "./"` cell instead of a hard-coded absolute path, and no longer import
  `matplotlib.cm.get_cmap`, which matplotlib removed in 3.9 — that import alone
  stopped both notebooks on any current matplotlib.
- README version badge corrected from 2.0.0 to 3.0.0.

## [3.0.0] - 2026-09-14

### Changed
- **ESS and EP are now anchored on the independence point, not the curve
  apex.** On continuous features the two are different points on the same
  curve, and the apex is not where the features are independent. `SW` and `SG`
  are now traversal distances measured from that point, and `EP` is referenced
  to it. On **binary** features the independence point coincides with the apex
  and every formula reduces to the v2 expression, so v2 results on binary data
  are reproduced exactly.
- All three implementations of the metric arithmetic are re-anchored: the
  fused CPU/numba kernel, the array-module path used by the CuPy and MLX
  backends, and the kernel used by `ES_CCF`.
- Column sums are now accumulated in float64 (`_exact_column_sums`)
  irrespective of the stored layer dtype. A float32 accumulation over many
  samples loses ~1e-6 relative, which propagated through `RFm`/`QFm` into
  `SW`. This is a precision fix and is independent of the re-anchoring.

### Added
- `es_null.py`: the independence point `x_ind`, the exact first moment of the
  permutation distribution of `sum_i min(u_i, v_pi(i))`.

### Removed
- The `ESS == 1 -> EP = 0` override. `EP` is referenced to the independence
  point and its value at a perfect sort is whatever that reference gives.

### Unchanged
- The public API: same 28 functions, same names, same `save_matrices`
  options and default. Curve definitions, overlap bounds, case tables,
  the entropy helpers and the curve-selection rule are untouched.

## [2.0.0] - Unreleased

### Added
- Apple Silicon GPU support via MLX/Metal backend
- `use_mlx()` function for explicit MLX backend selection
- `get_backend_info()` function to query current backend status
- Flexible dependency version ranges for better compatibility
- Support for Python 3.11, 3.12, and 3.13
- Development dependencies (pytest, ruff)
- Numba integration for optimized CPU operations

### Changed
- Improved memory efficiency in correlation calculations
- Enhanced backend auto-detection logic
- Cleaner public API with explicit `__all__` exports
- Updated documentation for multi-backend support
- Relaxed dependency pinning for broader compatibility

### Fixed
- Handle all-NaN slices in nanargmax operations
- Various bug fixes in CUDA backend

## [1.0.0] - 2026-02-02

Initial paper release. See [v1.0.0 tag](https://github.com/aradley/ESFS/releases/tag/v1.0.0).

### Features
- ES-GSS (Entropy Sorting Gene Set Scoring)
- ES-CCF (Entropy Sorting Cluster Characterising Features)
- ES-FMG (Entropy Sorting Feature Marker Genes)
- GPU acceleration via CuPy/CUDA
- Integration with scanpy/anndata workflows

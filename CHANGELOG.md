# Changelog

All notable changes to ESFS will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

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

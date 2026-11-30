###### ESFS ######

### Dependencies ###
import gc
import os
from types import ModuleType
from typing import Optional
import warnings

import anndata as ad
import multiprocess
# Ensure Numba's thread pool matches the machine's actual core count.
# This must be set before Numba is first imported; once the pool is created it cannot grow.
import sys
import multiprocessing as _mp
if 'numba' not in sys.modules:
    # Numba not yet imported — safe to set the env var
    if "NUMBA_NUM_THREADS" not in os.environ:
        os.environ["NUMBA_NUM_THREADS"] = str(_mp.cpu_count())
else:
    # Numba already imported (e.g., by scanpy or another library in this session).
    # Cannot modify NUMBA_NUM_THREADS — the thread pool is fixed.
    from numba import config as _numba_config
    warnings.warn(
        f"Numba was already imported before ESFS. "
        f"Thread pool is fixed at {_numba_config.NUMBA_NUM_THREADS} threads. "
        f"To use all available CPU threads, import esfs before other Numba-dependent libraries, or, set NUMBA_NUM_THREADS in your environment before importing any Numba-dependent libraries."
    )
import math
from numba import njit, prange, set_num_threads, get_num_threads
import numpy as np
from numpy.typing import ArrayLike
import pandas as pd
from p_tqdm import p_map
import scipy.sparse as spsparse
from tqdm.auto import tqdm

from .backend import backend
from . import es_null

# Module-level shortcuts, set at import time
xp = backend.xp
xpsparse = backend.xpsparse
USING_GPU = backend.using_gpu
USING_MLX = backend.using_mlx
# Whenever configure() is run, this updates the references
def _update_module_backend():
    """Update module-level backend references. Called after configure()."""
    global xp, xpsparse, USING_GPU, USING_MLX
    xp = backend.xp
    xpsparse = backend.xpsparse
    USING_GPU = backend.using_gpu
    USING_MLX = backend.using_mlx

###### Entropy Sorting (ES) metric calculations ######

def _ensure_numpy(arr):
    """Convert CuPy arrays to NumPy when on CPU backend. Handles both dense and sparse arrays."""
    if arr is None:
        return arr
    # Check for CuPy dense array
    try:
        import cupy
        if isinstance(arr, cupy.ndarray):
            return arr.get()
    except ImportError:
        pass
    # Check for CuPy sparse array
    try:
        import cupyx.scipy.sparse as cupy_sparse
        if isinstance(arr, (cupy_sparse.csr_matrix, cupy_sparse.csc_matrix,
                            cupy_sparse.coo_matrix, cupy_sparse.dia_matrix)):
            return arr.get()
    except ImportError:
        pass
    return arr

# Using the Entropy Sorting (ES) mathematical framework, we may caclulate the ESS, EP, SW and SG correlation metrics
# outlined in Radley et al. 2023 for any pair of features. The below code takes an anndata object as an input, calculates the
# requested ES metrics against each variable/feature in the adata object, and adds them as an attribute to the object for later use.


def create_scaled_matrix(adata, clip_percentile=97.5, log_scale=False, Min_Total_Expression = 50):
    """
    Prior to calculates ES metrics, the data will be scaled to have values
    between 0 and 1.
    """
    # Convert to scipy CSC for getnnz (local variable to avoid mutating adata.X on views)
    X_scipy = _convert_sparse_array(adata.X, to_scipy=True)
    # Filter genes with low expression
    gene_nnz = X_scipy.getnnz(axis=0)
    keep_idx = np.nonzero(gene_nnz > Min_Total_Expression)[0]
    if len(keep_idx) < adata.shape[1]:
        print(
            str(adata.shape[1] - len(keep_idx))
            + " genes show no expression. Removing them from adata object"
        )
        # Bypass anndata view/copy — fails when _adata_ref.X is CuPy sparse.
        # Subset the scipy matrix directly and build a standalone AnnData.
        adata = ad.AnnData(
            X=X_scipy[:, keep_idx],
            obs=adata.obs.copy(),
            var=adata.var.iloc[keep_idx].copy(),
            obsm=dict(adata.obsm) if len(adata.obsm) > 0 else None,
            uns=dict(adata.uns) if len(adata.uns) > 0 else None,
            obsp=dict(adata.obsp) if len(adata.obsp) > 0 else None,
        )
    # Work on CPU (scipy CSC) for percentile computation -- GPU kernel launch
    # overhead makes GPU counterproductive for this one-time preprocessing step
    scaled_expressions = _convert_sparse_array(adata.X.copy(), to_scipy=True)
    if log_scale:
        scaled_expressions.data = np.log2(scaled_expressions.data + 1)
    # Compute per-gene clipping thresholds
    n_rows, n_cols = scaled_expressions.shape
    upper = np.zeros(n_cols, dtype=np.float64)
    for col_idx in range(n_cols):
        start_idx = scaled_expressions.indptr[col_idx]
        end_idx = scaled_expressions.indptr[col_idx + 1]
        col_data = scaled_expressions.data[start_idx:end_idx]
        # Ensure 0s included in percentile calculation
        n_nonzero = len(col_data)
        n_zeros = n_rows - n_nonzero
        if n_nonzero > 0:
            # Quick check if percentile would be zero
            target_rank = (clip_percentile / 100) * n_rows
            if target_rank <= n_zeros:
                # It would be 0, so we take the max and continue
                upper[col_idx] = np.max(col_data)
                continue
            # Lazily pad with zeros to replicate full column
            col_data = np.concatenate((np.zeros(n_zeros, dtype=col_data.dtype), col_data))
            upper[col_idx] = np.percentile(col_data, clip_percentile)
            if upper[col_idx] == 0:
                upper[col_idx] = np.max(col_data)
        # Fallback to avoid division by zero
        else:
            upper[col_idx] = 1.0
    # Map each nonzero entry to its column index (vectorized)
    col_indices = np.repeat(np.arange(n_cols, dtype=np.int32), np.diff(scaled_expressions.indptr))
    upper_broadcast = upper[col_indices]
    # Clip and scale
    scaled_expressions.data = np.minimum(scaled_expressions.data, upper_broadcast)
    scaled_expressions.data = scaled_expressions.data / upper_broadcast
    # Store as float32 to save memory (values are 0-1, so float32 precision is sufficient)
    adata.layers["Scaled_Counts"] = scaled_expressions.astype(np.float32)
    return adata

def _is_nullable_string(dtype) -> bool:
    """True for the nullable string dtype pandas >= 3 gives to any column of text."""
    return isinstance(dtype, pd.StringDtype)


def _sanitise_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Put every nullable string in one DataFrame back to plain object dtype, in place."""
    ### An index needs dtype=object stated explicitly. Without it pandas re-infers the
    # nullable dtype from the object array it was just handed, and the write then fails
    # on `_index` rather than on the column that was fixed.
    if _is_nullable_string(frame.index.dtype):
        frame.index = pd.Index(
            np.asarray(frame.index, dtype=object), dtype=object, name=frame.index.name
        )
    if _is_nullable_string(frame.columns.dtype):
        frame.columns = pd.Index(
            np.asarray(frame.columns, dtype=object), dtype=object, name=frame.columns.name
        )
    for column in frame.columns:
        dtype = frame[column].dtype
        if _is_nullable_string(dtype):
            frame[column] = frame[column].astype(object)
        ### A categorical column is not itself a string array, but its categories are.
        elif isinstance(dtype, pd.CategoricalDtype) and _is_nullable_string(dtype.categories.dtype):
            frame[column] = pd.Categorical(
                frame[column].astype(object),
                categories=pd.Index(
                    np.asarray(dtype.categories, dtype=object), dtype=object
                ),
                ordered=dtype.ordered,
            )
    return frame


def sanitise_string_dtypes(adata):
    """
    Convert every nullable pandas string dtype in adata back to plain object dtype.

    pandas >= 3 stores text in a nullable `str` dtype (`pd.arrays.StringArray`). anndata
    refuses to write those arrays unless `anndata.settings.allow_write_nullable_strings`
    is set, so on pandas 3 a perfectly ordinary AnnData can fail to save with:

        RuntimeError: `anndata.settings.allow_write_nullable_strings` is False

    The dtype does not have to come from anything the user did: pandas re-infers it when
    an existing .h5ad is read back in, so a workflow that loads one and saves it again
    will hit this. Coercing to object keeps the written file readable by older anndata,
    which toggling the setting would not.

    Every frame attached to adata is covered, not only obs and var: obsm and varm hold
    DataFrames too, and ES_CCF stores its max combinatorial ESSs as one.

    Parameters:
        adata: AnnData object, modified in place.

    Returns:
        The same adata, so the call can be chained.
    """
    _sanitise_frame(adata.obs)
    _sanitise_frame(adata.var)
    for mapping in (adata.obsm, adata.varm, adata.obsp, adata.varp):
        for key, value in list(mapping.items()):
            if isinstance(value, pd.DataFrame):
                mapping[key] = _sanitise_frame(value)
    for key, value in list(adata.uns.items()):
        if isinstance(value, pd.DataFrame):
            adata.uns[key] = _sanitise_frame(value)
        elif isinstance(value, (pd.Series, pd.Index)) and _is_nullable_string(value.dtype):
            adata.uns[key] = np.asarray(value, dtype=str)
    if adata.raw is not None:
        _sanitise_frame(adata.raw.var)
    return adata


def write_h5ad(adata, filename, compression="gzip", **kwargs):
    """
    Save adata to .h5ad, coercing nullable string dtypes first.

    A drop-in replacement for `adata.write_h5ad(filename)` that applies
    `sanitise_string_dtypes` beforehand, so the save does not fail on pandas >= 3.
    `compression` defaults to "gzip" rather than to None; any other keyword argument is
    passed straight through to `anndata.AnnData.write_h5ad`.

    Parameters:
        adata: AnnData object. Its string dtypes are coerced in place.
        filename: Path to write to.
        compression: Passed to anndata, "gzip" by default.

    Returns:
        None.
    """
    ### anndata's write_h5ad turns text columns of obs and var into categoricals before
    # writing, and on pandas >= 3 that brings the nullable dtype back: it natsorts the
    # categories into a plain list, which pandas re-infers as str. Any label set that
    # runs past "9", such as Leiden clusters, triggers it. Converting here first, then
    # sanitising, leaves anndata nothing to convert.
    if kwargs.get("convert_strings_to_categoricals", True):
        adata.strings_to_categoricals()
        if adata.raw is not None:
            adata.strings_to_categoricals(adata.raw.var)
    sanitise_string_dtypes(adata)
    adata.write_h5ad(filename, compression=compression, **kwargs)



def _convert_sparse_array(arr, to_scipy: bool = False):
    # Check if this is a CuPy sparse matrix (needs special handling when on CPU)
    is_cupy_sparse = False
    try:
        import cupyx.scipy.sparse as cupy_sparse
        is_cupy_sparse = isinstance(arr, (cupy_sparse.csr_matrix, cupy_sparse.csc_matrix,
                                          cupy_sparse.coo_matrix, cupy_sparse.dia_matrix))
    except ImportError:
        pass

    # If caller wants scipy output, short-circuit: never convert to CuPy
    if to_scipy:
        if is_cupy_sparse:
            arr = arr.get()  # CuPy sparse → scipy sparse
        if not spsparse.issparse(arr):
            arr = spsparse.csc_matrix(arr)
        arr = arr.tocsc()
        if arr.dtype == bool:
            arr = arr.astype(np.float32)
        return arr

    # If CuPy sparse and we're on CPU, convert to scipy sparse first
    if is_cupy_sparse and not USING_GPU:
        arr = arr.get()  # Convert CuPy sparse to scipy sparse

    # If scipy sparse (specifically)
    if spsparse.issparse(arr):
        # If cupy used, appropriately convert from scipy
        if USING_GPU:
            if spsparse.isspmatrix_csr(arr):
                arr = xpsparse.csr_matrix(arr)
            elif spsparse.isspmatrix_csc(arr):
                arr = xpsparse.csc_matrix(arr)
            elif spsparse.isspmatrix_coo(arr):
                arr = xpsparse.coo_matrix(arr)
            elif spsparse.isspmatrix_dia(arr):
                arr = xpsparse.dia_matrix(arr)
        # No matter what, convert to CSC for processing
        arr = arr.tocsc()
    # If CuPy sparse and we're on GPU, just convert to CSC
    elif is_cupy_sparse and USING_GPU:
        arr = arr.tocsc()
    # If not sparse, convert to sparse with whatever backend is being used
    else:
        # Ensure underlying array is on correct device/backend before sparsifying
        arr = xp.asarray(arr)
        arr = xpsparse.csc_matrix(arr)
    if arr.dtype == bool:
        arr = arr.astype(backend.dtype)
    return arr

def parallel_calc_es_matrices(
    adata,
    secondary_features_label="Self",
    save_matrices: tuple = ("ESSs", "EPs"),
    use_cores=-1,
    chunksize: Optional[int] = None,
):
    """
    Using the Entropy Sorting (ES) mathematical framework, we may caclulate the ESS, EP, SW and SG correlation metrics
    outlined in Radley et al. 2023.

    This function assumes that the user aims has a set of input features (secondary_features_label) that will be used to pairwise calculate ES metrics
    against each variable (column) of the provided anndata object. When secondary_features_label is left blank, it defaults
    to "Self" meaning ES metrics will be calcualted pairwise between all of the variables in adata. If secondary_features_label
    is not "Self", the user must point the algorithm to an attribute of adata that contains an array with the same number of samples
    as adata and a set of secondary features (columns).

    `save_matrices` disctates which ES metrics will be written to the outputted adata object. The options are "ESSs", "EPs", "SGs", "SWs".

    `use_cores` defines how many CPU cores/threads to use. If use_cores = -1, the software will use N-1 cores available on the machine.

    `chunksize` controls the chunk size for progress bar updates (default: 5% of total features).
    """
    ## Establish which secondary_features will be compared against each of the features in adata
    global secondary_features
    if secondary_features_label == "Self":
        secondary_features = adata.layers["Scaled_Counts"]
    else:
        print(
            "You have provided a 'secondary_features_label', implying that in the anndata object there is a corresponding csc_sparse martix object with rows as samples and columns as features. Each feature will be used to calculate ES scores for each of the variables of the adata object"
        )
        secondary_features = adata.obsm[secondary_features_label]
    # Always keep secondary_features on CPU as scipy CSC. For the GPU path, per-chunk slices
    # are transferred to GPU inside calc_es_metrics_vec, keeping peak GPU memory at ~5% of
    # the full matrix rather than requiring the entire matrix on the GPU simultaneously.
    secondary_features = _convert_sparse_array(secondary_features, to_scipy=True)
    if not spsparse.issparse(secondary_features):
        secondary_features = spsparse.csc_matrix(secondary_features)
    # Ensure indices are sorted (required for two-pointer merge algorithm in Numba and CUDA)
    secondary_features.sort_indices()
    #
    ## Create the global global_scaled_matrix array for faster parallel computing calculations
    global global_scaled_matrix
    _sc = adata.layers["Scaled_Counts"]
    _nnz = _sc.nnz if hasattr(_sc, "nnz") else _sc.data.shape[0]
    _INT32_MAX = int(np.iinfo(np.int32).max)
    # CuPy sparse matrices force-cast indptr to int32, so nnz > INT32_MAX corrupts the CSC
    # structure and causes cudaErrorIllegalAddress in the CUDA kernel. In that case we keep
    # global_scaled_matrix on CPU and transfer int32-safe sub-chunks in get_overlap_info_vec.
    _gs_large = USING_GPU and (_nnz > _INT32_MAX)
    if USING_GPU and not _gs_large:
        # Normal GPU path: nnz fits in int32 — convert to CuPy once and reuse across chunks
        global_scaled_matrix = _convert_sparse_array(_sc)
    else:
        # CPU path OR large-dataset GPU path: keep on CPU as scipy CSC
        global_scaled_matrix = _convert_sparse_array(_sc, to_scipy=True)
        if not spsparse.issparse(global_scaled_matrix):
            global_scaled_matrix = spsparse.csc_matrix(global_scaled_matrix)
        global_scaled_matrix.sort_indices()
    if _gs_large:
        # Compute how many sub-chunks will be needed (informational print only)
        _SAFE = int(_INT32_MAX * 0.95)
        _iptr = np.asarray(_sc.indptr, dtype=np.int64)
        _n_gs = _sc.shape[1]
        _count = 0
        _j0 = 0
        while _j0 < _n_gs:
            _cumnnz = _iptr[_j0 + 1:] - _iptr[_j0]
            _safe = int(np.searchsorted(_cumnnz, _SAFE, side="left"))
            _j0 = min(_j0 + max(1, _safe), _n_gs)
            _count += 1
        print(
            f"Note: {_nnz:,} non-zeros exceed the int32 GPU limit ({_INT32_MAX:,}). "
            f"global_scaled_matrix will be split into {_count} sub-chunk(s) per overlap computation."
        )
    ## Extract sample and feature cardinality
    sample_cardinality = global_scaled_matrix.shape[0]
    ## Calculate feature sums and minority states — always compute on CPU side first,
    ## then move the small result arrays (n_genes elements) to GPU if needed.
    global feature_sums
    global minority_states
    ## `_exact_column_sums` handles scipy-sparse, dense and the CuPy paths
    ## itself, so the branch the CuPy `.get()` used to need is gone.
    feature_sums_np = _exact_column_sums(global_scaled_matrix)
    minority_states_np = feature_sums_np.copy()
    idxs = np.where(minority_states_np >= (sample_cardinality / 2))[0]
    minority_states_np[idxs] = sample_cardinality - minority_states_np[idxs]
    if USING_GPU:
        feature_sums = xp.asarray(feature_sums_np)       # tiny (n_genes elements)
        minority_states = xp.asarray(minority_states_np)
    else:
        feature_sums = feature_sums_np
        minority_states = minority_states_np
    ####
    ## Provide indices for parallel computing — always numpy since secondary_features is scipy
    feature_inds = np.arange(secondary_features.shape[1])
    # Get number of cores to use
    use_cores = get_num_cores(use_cores)
    ## Perform calculations
    print("Calculating ESS and EP matricies.")
    ## Parallel compute
    with np.errstate(divide="ignore", invalid="ignore"):
        # Set number of threads for Numba parallel execution (CPU only)
        original_num_threads = get_num_threads()
        if not USING_GPU and use_cores > 0:
            set_num_threads(min(use_cores, original_num_threads))

        # Determine chunk size for progress bar (default: 5% of total features)
        n_features_total = len(feature_inds)
        progress_chunksize = chunksize if chunksize is not None else max(1, n_features_total // 20)

        # Pre-allocate output arrays to avoid memory accumulation
        # (writing directly instead of appending to list and concatenating)
        n_secondary = secondary_features.shape[1]
        n_features = global_scaled_matrix.shape[1]

        ## TIER 4 GATE. The upper-triangle path is taken only when every one of
        ## these holds:
        ##   * Self mode with a square, identically-ordered gene set, so that
        ##     row k and column k are the same gene and mirroring is meaningful;
        ##   * `feature_inds` is the identity, so chunk_start/chunk_end index
        ##     rows and columns alike;
        ##   * CPU. Not CUDA -- the triangle is a CPU kernel and the GPU gets
        ##     nothing. Not MLX either, and that exclusion is load-bearing:
        ##     under MLX the two halves of a pair disagree by 3.3e-3 (sparse)
        ##     to 1.3e-2 (dense) and 2,291 pairs per 719,400 have EP NaN on one
        ##     side only, because the Metal overlap kernel accumulates in
        ##     float32 while the CPU kernel accumulates in float64. Mirroring
        ##     would then keep an arbitrary one of two materially different
        ##     answers. On CPU the same measurement gives 3.4e-13 with zero
        ##     one-sided NaN, which is why it is safe there and only there.
        ## Enabled on EVERY backend now. It was CPU-only while the GPU overlap
        ## kernels accumulated in float32: the two orientations of a pair then
        ## disagreed by 2.97e-03 (CUDA) and 3.27e-03 (MLX) in ESS, so mirroring
        ## would have kept an arbitrary one of two materially different
        ## answers. Both kernels now accumulate at float64 grade -- CUDA in
        ## `double`, Metal by carrying a Neumaier compensation term and
        ## recombining on the host -- and the halves agree to 0.000e+00, which
        ## is what makes the mirror legitimate rather than merely cheaper.
        _use_triangle = (
            secondary_features_label == "Self"
            and n_secondary == n_features
            and len(feature_inds) == n_features
            and int(feature_inds[0]) == 0
            and int(feature_inds[-1]) == n_features - 1
            and bool(np.all(np.diff(np.asarray(feature_inds)) == 1))
        )
        if _use_triangle:
            print(f"  upper-triangle Self kernel: "
                  f"{n_features * (n_features - 1) // 2 + n_features:,} pairs "
                  f"instead of {n_features * n_features:,}.")
        ## TIER 1: one contiguous (4, n_secondary, n_features) buffer, written in
        ## place, instead of four separate arrays that xp.stack then COPIES into a
        ## fifth block of the same total size. Measured on a Nemo node at 13,514
        ## genes: the stack cost 0.38s / +2.11 GB at float32 and 0.76s / +4.84 GB
        ## at float64, for a copy whose result is identical to its inputs.
        ##
        ## results[k] is a contiguous n x n plane and results[k][a:b] a contiguous
        ## row block, so each chunk write below is the same single memcpy it was
        ## before, just at a fixed k*n^2*itemsize offset. Bit-identical.
        ##
        ## TIER 3: allocate only the planes `save_matrices` actually asks for.
        ## The default is ("ESSs", "EPs"), so two of these four planes were
        ## being filled every chunk and then discarded at the save block. A
        ## plane is n_secondary x n_features; at 13,514 genes and float32 that
        ## is 730 MB each, so the default case carried 1.46 GB of residency and
        ## the matching write traffic for nothing.
        ##
        ## The kernel still COMPUTES all four -- ESS is SW * SG * SD * cp, so SW
        ## and SG are not optional work -- this drops only the store. An
        ## unrequested plane is `None` and its chunk write is skipped, so no
        ## stand-in buffer is allocated either.
        _PLANES = ("ESSs", "EPs", "SWs", "SGs")
        _wanted = [m for m in _PLANES if m in save_matrices]
        ## Coherent symmetrisation picks the orientation from |ESS|, so in Self
        ## mode the ESS plane must exist even when the caller did not ask for
        ## it. One extra plane; it is dropped again before saving.
        _ess_only_for_symm = (secondary_features_label == "Self"
                              and "ESSs" not in _wanted)
        if _ess_only_for_symm:
            _wanted = ["ESSs"] + _wanted
        _plane_ix = {m: i for i, m in enumerate(_wanted)}
        results = xp.zeros((max(len(_wanted), 1), n_secondary, n_features),
                           dtype=backend.dtype)
        results_ESSs = results[_plane_ix["ESSs"]] if "ESSs" in _plane_ix else None
        results_EPs = results[_plane_ix["EPs"]] if "EPs" in _plane_ix else None
        results_SWs = results[_plane_ix["SWs"]] if "SWs" in _plane_ix else None
        results_SGs = results[_plane_ix["SGs"]] if "SGs" in _plane_ix else None

        # Process in chunks with progress bar showing genes processed
        try:
            ## CHUNK SPANS. The rectangular path keeps uniform gene chunks -- its
            ## work per chunk is already constant. The triangle's is not, so it
            ## gets equal-AREA spans: every chunk then takes the same wall time
            ## and the peak block allocation halves. The bar stays in GENES;
            ## see `_triangle_chunk_bounds` for why no chunking can make a
            ## gene-denominated bar advance linearly.
            if _use_triangle:
                _edges = _triangle_chunk_bounds(
                    n_features_total,
                    max(1, -(-n_features_total // progress_chunksize)))
                _spans = list(zip(_edges[:-1], _edges[1:]))
            else:
                _spans = [(t, min(t + progress_chunksize, n_features_total))
                          for t in range(0, n_features_total, progress_chunksize)]

            with tqdm(total=n_features_total, desc="Processing features", unit="genes") as pbar:
                for chunk_start, chunk_end in _spans:
                    chunk_inds = feature_inds[chunk_start:chunk_end]

                    if _use_triangle:
                        ## TIER 4: compute only columns >= chunk_start and
                        ## mirror. The block is (m, n - chunk_start), so this
                        ## chunk also writes mirrored cells into LATER rows --
                        ## which is why `assemble_chunk` scatters rather than
                        ## using the row-slice assignment the rectangular path
                        ## uses.
                        ##
                        ## CPU has a dedicated kernel that additionally skips
                        ## the sub-diagonal cells WITHIN the chunk. The GPU and
                        ## MLX paths compute the full trapezoid and let
                        ## `assemble_chunk` overwrite that corner with the
                        ## mirror: the wasted work is one triangle per chunk,
                        ## which is chunk_size/n of the total and negligible at
                        ## the 5% default, and it avoids a second device kernel.
                        if not USING_GPU and not USING_MLX:
                            blk = calc_es_metrics_triangle(
                                chunk_start, chunk_end,
                                sample_cardinality=sample_cardinality,
                                feature_sums=feature_sums,
                                minority_states=minority_states)
                        else:
                            blk = calc_es_metrics_vec(
                                chunk_inds,
                                sample_cardinality=sample_cardinality,
                                feature_sums=feature_sums,
                                minority_states=minority_states,
                                chunksize=None,
                                col_start=chunk_start)
                            ## deliberately NOT _ensure_numpy: on CUDA the
                            ## results planes are CuPy, and assembling a host
                            ## array into a device slice raises. assemble_chunk
                            ## is written to work in either array module.
                        for plane, src in zip(
                                (results_ESSs, results_EPs, results_SWs, results_SGs),
                                blk):
                            if plane is not None:
                                assemble_chunk(plane, src, chunk_start,
                                               chunk_end, n_features)
                        del blk
                    else:
                        chunk_ESSs, chunk_EPs, chunk_SWs, chunk_SGs = calc_es_metrics_vec(
                            chunk_inds,
                            sample_cardinality=sample_cardinality,
                            feature_sums=feature_sums,
                            minority_states=minority_states,
                            chunksize=None,
                        )

                        # Write directly to pre-allocated arrays. A plane that
                        # `save_matrices` did not ask for is None and is not stored.
                        if results_ESSs is not None:
                            results_ESSs[chunk_start:chunk_end] = chunk_ESSs
                        if results_EPs is not None:
                            results_EPs[chunk_start:chunk_end] = chunk_EPs
                        if results_SWs is not None:
                            results_SWs[chunk_start:chunk_end] = chunk_SWs
                        if results_SGs is not None:
                            results_SGs[chunk_start:chunk_end] = chunk_SGs

                        # Clean up chunk results to free memory
                        del chunk_ESSs, chunk_EPs, chunk_SWs, chunk_SGs
                    if USING_MLX:
                        import mlx.core as mx
                        ### mx.metal.clear_cache is deprecated in favour of mx.clear_cache
                        # and prints a warning on every chunk. The old spelling is kept as
                        # a fallback because the declared mlx floor predates the move.
                        _clear_cache = getattr(mx, "clear_cache", None)
                        if _clear_cache is None:
                            _clear_cache = mx.metal.clear_cache
                        _clear_cache()
                    ## TIER 1: the per-chunk gc.collect() is gone. The chunk arrays
                    ## above are released by `del` via refcount; NumPy arrays form no
                    ## reference cycles, so the cyclic collector has nothing to
                    ## reclaim. Measured: peak RSS is identical to the byte with and
                    ## without it (6.20 GB at 8,000 genes), while the ~21 calls cost
                    ## 0.7s-3.4s per run -- up to 11.2x on a 500-gene run. It cannot
                    ## alter a floating-point value, so this is bit-identical.

                    pbar.update(chunk_end - chunk_start)
        finally:
            # Restore original number of threads
            if not USING_GPU:
                set_num_threads(original_num_threads)

        ## TIER 1: the stack is gone -- `results` was written in place above. The
        ## four names are views into it, so dropping them frees nothing and costs
        ## nothing. The former `xp.moveaxis(results, 0, 1)` turned (4,S,F) into
        ## (S,4,F) purely so the save block could index `results[:, k, :]`; with the
        ## buffer in its natural layout that plane is simply `results[k]`, and the
        ## save block below is updated to match. moveaxis returned a VIEW, so no
        ## copy is removed there -- only the stack's was real.
        del results_ESSs, results_EPs, results_SWs, results_SGs

    ## Unpack results
    results = xp.asarray(results)
    ## COHERENT SYMMETRISATION. One orientation per pair, chosen by |ESS| and
    ## applied to every plane, replacing four independent `nanmaximum` passes
    ## that could disagree with each other. See `symmetrise_by_ess`.
    if secondary_features_label == "Self":
        _ess_plane = results[_plane_ix["ESSs"]]
        symmetrise_by_ess([results[_plane_ix[m]] for m in _PLANES
                           if m in _plane_ix], _ess_plane)
    ## Save outputs requested by the save_matrices paramater
    ## the ESS plane was added only to drive the orientation choice; the
    ## `in save_matrices` tests below already stop it being written out.
    if "ESSs" in save_matrices:
        ESSs = results[_plane_ix["ESSs"]]   # TIER 3: packed index, not fixed plane
        ## already symmetrised coherently above, with the orientation
        ## chosen once from |ESS| rather than per matrix
        #
        adata.varm[secondary_features_label + "_ESSs"] = convert_to_numpy(ESSs.T)
        print(
            "ESSs for "
            + secondary_features_label
            + " label have been saved to "
            + "'adata.varm['"
            + secondary_features_label
            + "_ESSs']'"
        )
        #
    if "EPs" in save_matrices:
        EPs = results[_plane_ix["EPs"]]   # TIER 3: packed index, not fixed plane
        ## already symmetrised coherently above, with the orientation
        ## chosen once from |ESS| rather than per matrix
        #
        adata.varm[secondary_features_label + "_EPs"] = convert_to_numpy(EPs.T)
        print(
            "EPs for "
            + secondary_features_label
            + " label have been saved to "
            + "'adata.varm['"
            + secondary_features_label
            + "_EPs']'"
        )
        #
    if "SWs" in save_matrices:
        SWs = results[_plane_ix["SWs"]]   # TIER 3: packed index, not fixed plane
        ## already symmetrised coherently above, with the orientation
        ## chosen once from |ESS| rather than per matrix
        #
        adata.varm[secondary_features_label + "_SWs"] = convert_to_numpy(SWs.T)
        print(
            "SWs for "
            + secondary_features_label
            + " label have been saved to "
            + "'adata.varm['"
            + secondary_features_label
            + "_SWs']'"
        )
        #
    if "SGs" in save_matrices:
        SGs = results[_plane_ix["SGs"]]   # TIER 3: packed index, not fixed plane
        ## already symmetrised coherently above, with the orientation
        ## chosen once from |ESS| rather than per matrix
        #
        adata.varm[secondary_features_label + "_SGs"] = convert_to_numpy(SGs.T)
        print(
            "SGs for "
            + secondary_features_label
            + " label have been saved to "
            + "'adata.varm['"
            + secondary_features_label
            + "_SGs']'"
        )
    # Quick attempt to clean up GPU memory
    if USING_GPU:
        results = None
        xp.get_default_memory_pool().free_all_blocks()
    return adata

def get_num_cores(use_cores: int, silent: bool = False, force_cpu_message: bool = False):
    # Get available cores (needed for all backends in case of CPU fallback functions)
    cores_avail = multiprocess.cpu_count()
    # Special check if we're running in a SLURM environment
    if "SLURM_CPUS_ON_NODE" in os.environ:
        cores_avail = min(cores_avail, int(os.environ["SLURM_CPUS_ON_NODE"]))
    # If user sets -1, use all avail but one core (arbitrary buffer)
    if use_cores == -1:
        use_cores = max(cores_avail - 1, 1)

    # Print backend info (unless silent)
    if not silent:
        if force_cpu_message:
            # ES_CCF always uses CPU regardless of backend setting
            print("Compute: CPU (NumPy/Numba)")
            print("  Cores Available: " + str(cores_avail))
            print("  Cores Used: " + str(use_cores))
        elif backend.using_mlx:
            print("Compute: MLX/Metal (Apple Silicon GPU)")
        elif backend.using_gpu:
            print("Compute: CUDA/CuPy (NVIDIA GPU)")
        else:
            print("Compute: CPU (NumPy/Numba)")
            print("  Cores Available: " + str(cores_avail))
            print("  Cores Used: " + str(use_cores))

    return use_cores

def nanmaximum(arr1, arr2):
    """
    Element-wise maximum of two arrays, ignoring NaN values and converting inf to -inf.

    Parameters:
        arr1 (ndarray): First input array.
        arr2 (ndarray): Second input array.

    Returns:
        ndarray: Element-wise maximum of arr1 and arr2, ignoring NaN values.
    """
    # NOTE: this used to fold *all* infinities to -inf, which does not distinguish
    # sign. A perfect sort now reports EP = +Inf (the true limit), and folding it
    # would have silently turned maximal significance into maximal insignificance.
    # -inf needs no folding -- it is already the identity for `maximum` -- so the
    # only thing to neutralise is NaN.
    # Replace NaN values with -infinity for comparison
    arr1_nan = xp.isnan(arr1)
    arr2_nan = xp.isnan(arr2)
    arr1[arr1_nan] = -xp.inf
    arr2[arr2_nan] = -xp.inf
    # Compute the element-wise maximum
    result = xp.maximum(arr1, arr2)
    # Where both values are NaN, the result should be NaN
    nan_mask = arr1_nan & arr2_nan
    result[nan_mask] = xp.nan
    return result

def ensure_symmetric(arr):
    """Symmetrise a Self-comparison matrix, identically on every backend.

    This used to branch on the backend -- `(arr + arr.T) / 2` under CUDA and
    `nanmaximum(arr, arr.T)` everywhere else -- which is not two spellings of
    one operation. They disagree on NaN: `nanmaximum` HEALS a one-sided NaN
    (the finite side wins, and NaN survives only where both `[i,j]` and `[j,i]`
    are NaN), while the mean PROPAGATES it (NaN from either side poisons the
    pair). So the CUDA backend could not reproduce the CPU NaN pattern even at
    identical precision -- a difference in code, not in rounding.

    Since EP carries its significance decision in whether it is NaN, that made
    the backend choice change a scientific result rather than just its last
    bits. CPU is the reference, so every backend now takes the `nanmaximum`
    path. CPU and MLX already did (`use_mlx()` leaves `using_gpu = False`), so
    their outputs are unchanged -- the bit-identity gates staying at 0.000e+00
    is the regression test for that half. Only CUDA moves, and it moves toward
    CPU.

    MEASURED AND REJECTED: a tiled, in-place rewrite of this function. It does
    cut peak memory -- `nanmaximum(arr, arr.T)` materialises four full n x n
    temporaries (~1.3 GB per call at 13514 genes, four calls) and tiling caps
    them at tile^2. But it was 0.85x at 2000 genes and 0.76x at 4000 on CPU,
    i.e. a regression that WORSENS with size, so it is not here.

    The reason is that tiling lowers peak memory by RAISING total traffic: each
    block pair needs two tile gathers (`arr[j0:j1, i0:i1]` is strided in a
    C-contiguous array) plus a transposed write back, against one pass here.
    This stage is bandwidth-bound, so that trade runs the wrong way. Speed is
    the priority, so the allocation stays.
    """
    return nanmaximum(arr, arr.T)

def symmetrise_by_ess(planes, ess):
    """Symmetrise a set of Self matrices COHERENTLY, choosing one orientation.

    The shipped behaviour (inherited unchanged from v2) symmetrises each matrix
    independently with `nanmaximum`, so for a pair (i, j) the stored ESS can
    come from orientation (i, j) while the stored EP comes from (j, i).
    Measured on 719,400 real pairs: the four matrices disagree about which
    orientation to keep on 9.4% of them, so that fraction of stored quadruples
    describes no single computation.

    It also contradicts the rule used one level down. Curve selection inside
    the kernel is `nanargmax(absolute(all_ESSs))` -- maximum ABSOLUTE ESS,
    justified as "the orientation ... least likely to have occurred by chance".
    `nanmaximum` takes the SIGNED max, so for an anti-correlated pair, where
    both halves are negative, it keeps the one CLOSER TO ZERO: the weaker
    evidence. 20.1% of real pairs are anti-correlated and 2.66% have the two
    rules disagreeing about which half to keep.

    This picks the orientation ONCE, by |ESS|, and applies that same choice to
    every plane -- so ESS, EP, SW and SG always describe the same comparison.
    NaN is handled as `nanmaximum` handled it: a one-sided NaN is healed by
    taking the finite orientation, and only a pair that is NaN both ways stays
    NaN.

    `planes` is a sequence of (n, n) arrays mutated in place; `ess` is the ESS
    plane driving the choice and may be one of them.
    """
    ## Runs on whatever module the planes belong to: CuPy under CUDA, NumPy
    ## otherwise. `np.greater.outer` in particular has no CuPy equivalent, so
    ## the tie mask below is built by broadcasting instead.
    xpm = _array_module(ess)
    a = xpm.abs(ess)
    aT = xpm.abs(ess.T)
    na, naT = xpm.isnan(a), xpm.isnan(aT)
    ## Take the transpose where it carries the stronger evidence, or where this
    ## side is NaN and the other is not.
    take_T = xpm.where(na, ~naT, xpm.where(naT, False, aT > a))
    ## TIES AND BOTH-NaN NEED A CANONICAL WINNER, or the result is not
    ## symmetric: "keep this side" evaluates to False on BOTH (i, j) and
    ## (j, i), so each keeps its own value and the planes diverge wherever the
    ## two halves differ. ESS itself still looks symmetric there (NaN equals
    ## NaN), which is exactly how this hides. Resolve towards the upper
    ## triangle: the lower cell takes its transpose, so both cells end up
    ## holding the (i < j) value.
    tie = (na & naT) | (~na & ~naT & (aT == a))
    if bool(tie.any()):
        n = ess.shape[0]
        idx = xpm.arange(n)
        lower = idx.reshape(n, 1) > idx.reshape(1, n)
        take_T = xpm.where(tie, lower, take_T)
    for plane in planes:
        if plane is None:
            continue
        plane[...] = xpm.where(take_T, plane.T, plane)
    return planes


def convert_to_numpy(
    arrs: list[ArrayLike] | tuple[ArrayLike] | ArrayLike
) -> list[ArrayLike] | tuple[ArrayLike] | ArrayLike:
    """
    Helper function that converts output array/arrays to numpy if using GPU backend (otherwise no change).
    """
    if USING_GPU:
        if isinstance(arrs, (list, tuple)):
            return type(arrs)([xp.asnumpy(arr) for arr in arrs])
        else:
            return arrs.get()
    else:
        return arrs

def move_to_gpu(
    arrs: list[ArrayLike] | tuple[ArrayLike] | ArrayLike
) -> list[ArrayLike] | tuple[ArrayLike] | ArrayLike:
    """
    Helper function that moves input array/arrays to GPU if using GPU backend (otherwise no change).
    """
    if USING_GPU:
        if isinstance(arrs, (list, tuple)):
            output = []
            for arr in arrs:
                # If not an array, then sparse matrix
                if not isinstance(arr, np.ndarray):
                    output.append(_convert_sparse_array(arr))
                else:
                    output.append(xp.asarray(arr))
            return type(arrs)(output)
        else:
            # If not an array, then sparse matrix
            if not isinstance(arrs, np.ndarray):
                return _convert_sparse_array(arrs)
            else:
                return xp.asarray(arrs)
    else:
        return arrs

def _exact_column_sums(M, chunk_nnz=1 << 22):
    """Column sums of `M` accumulated in float64 regardless of `M.dtype`.

    Correct for scipy sparse (CSC/CSR/any), dense ndarray, and the CuPy sparse
    and CuPy dense paths. Returns a float64 NumPy array of length
    ``M.shape[1]`` in every case -- callers that need `backend.dtype` cast at
    the point of use, which is where the memory actually matters.

    The sparse route sums each column's `data` slice in float64 via
    `np.add.reduceat`, in blocks of at most `chunk_nnz` non-zeros, so the
    transient float64 copy is bounded (33.6 MB at the default) rather than
    doubling the whole 72.6M-non-zero layer to 581 MB.
    """
    M = _ensure_numpy(M)
    ## CuPy dense/sparse that `_ensure_numpy` could not pull back (no CuPy
    ## installed to type-check against, or an exotic container): fall back to
    ## the object's own `.get()`.
    if not spsparse.issparse(M) and not isinstance(M, np.ndarray):
        getter = getattr(M, "get", None)
        if getter is not None:
            M = getter()
    if spsparse.issparse(M):
        M = M.tocsc()
        n = M.shape[1]
        indptr = np.asarray(M.indptr, dtype=np.int64)
        data = M.data
        out = np.zeros(n, dtype=np.float64)
        j0 = 0
        while j0 < n:
            ## Grow the block until it would exceed `chunk_nnz` non-zeros, but
            ## always take at least one column so a single column wider than
            ## the cap still makes progress.
            j1 = j0 + 1
            base = indptr[j0]
            while j1 < n and (indptr[j1 + 1] - base) < chunk_nnz:
                j1 += 1
            lo, hi = int(indptr[j0]), int(indptr[j1])
            if hi > lo:
                blk = np.asarray(data[lo:hi], dtype=np.float64)
                starts = indptr[j0:j1] - lo
                ends = indptr[j0 + 1:j1 + 1] - lo
                nz = ends > starts
                if nz.any():
                    out[j0:j1][nz] = np.add.reduceat(blk, starts[nz])
            j0 = j1
        return out
    ## Dense: numpy's pairwise summation in float64 via the `dtype` kwarg, no
    ## materialised float64 copy of the array.
    return np.asarray(np.asarray(M).sum(axis=0, dtype=np.float64)).ravel()


def _same_sparse(A, B):
    """Whether two scipy CSC matrices hold identical contents.

    Detects the ``secondary_features_label="Self"`` case, where the
    fixed-feature matrix and the global matrix are separately converted copies
    of the same layer. Recognising it halves the per-gene precompute and avoids
    concatenating the matrix to itself.
    """
    if A is B:
        return True
    if A.shape != B.shape or A.nnz != B.nnz:
        return False
    return (np.array_equal(A.indptr, B.indptr)
            and np.array_equal(A.indices, B.indices)
            and np.array_equal(A.data, B.data))


_NULL_CACHE = {"key": None, "matrix": None, "stats": None, "n_off": 0}


# Above this many levels per stored value the run-length null representation
# stops paying: the level walk is as long as the per-value walk and adds an
# indirection. Measured 3.67x FASTER at 0.0043 and 0.74x SLOWER at 0.947; this
# threshold is deliberately conservative, sitting where the level walk is still
# 4x shorter. Both representations give bit-identical results either way.
_LEVEL_RATIO_MAX = 0.25


def _null_stats(gs_matrix, ff_matrix):
    """Build (or reuse) the per-gene independence-point precompute for a run.

    Returns ``(matrix, stats, n_off)``: the column-wise concatenation
    ``[global | fixed]`` -- or just ``global`` when the two hold the same
    contents -- and the offset such that fixed-feature index ``c`` addresses
    column ``n_off + c``.
    """
    gs = spsparse.csc_matrix(_ensure_numpy(gs_matrix))
    ff = spsparse.csc_matrix(_ensure_numpy(ff_matrix))
    self_mode = _same_sparse(gs, ff)
    key = (gs.shape, gs.nnz, ff.shape, ff.nnz, self_mode,
           float(gs.data.sum()) if gs.nnz else 0.0,
           float(ff.data.sum()) if ff.nnz else 0.0)
    if _NULL_CACHE["key"] == key:
        return (_NULL_CACHE["matrix"], _NULL_CACHE["stats"],
                _NULL_CACHE["n_off"])
    M = gs if self_mode else spsparse.hstack([gs, ff], format="csc")
    print("Preparing independence-point statistics (per-gene precompute).")
    ## The run-length representation is a WIN OR A LOSS DEPENDING ON THE DATA,
    ## so the representation is chosen from the data rather than assumed.
    ##
    ## It collapses the per-pair walk from every stored value to every DISTINCT
    ## value. On percentile-clipped counts a gene has a median of 2 distinct
    ## non-zero values (mouse colon 0.0043 levels per stored value, mouse
    ## neural tube 0.00069) and the null stage runs 3.67x faster. But on dense,
    ## continuous data there are no runs to encode: the peri-implantation human
    ## embryo matrix is 43% dense with a median of 2695 distinct values per
    ## gene (0.947 levels per stored value), where the level walk is the same
    ## length as the per-value walk plus an extra indirection through C and S
    ## -- measured at 0.74x, a 26% REGRESSION.
    ##
    ## `estimate_level_ratio` samples genes, so this costs a few milliseconds
    ## and never builds a table it will not use. Both paths are bit-identical
    ## to each other, so the choice changes speed and nothing else.
    ratio = es_null.estimate_level_ratio(M)
    if ratio <= _LEVEL_RATIO_MAX:
        stats = es_null.prepare_level_stats(M, warn_ratio=0.0)
        print(f"  run-length independence-point statistics "
              f"({ratio:.4f} levels per stored value).")
    else:
        stats = es_null.prepare_exact_stats(M)
        print(f"  per-value independence-point statistics ({ratio:.3f} levels "
              f"per stored value: too few repeats for the run-length form).")
    n_off = 0 if self_mode else gs.shape[1]
    _NULL_CACHE.update(key=key, matrix=M, stats=stats, n_off=n_off)
    return M, stats, n_off


def _null_block(gs_matrix, ff_matrix, chunk_inds, xp_mod=None, col_start=0):
    """The ``(2, n_chunk, n_features)`` independence-point stack for a chunk.

    Axis 0 is indexed by ``overlap_lookup``: 0 = ``overlaps``, operands
    ``(a, b)``; 1 = ``inverse_overlaps``, operands ``(1 - a, b)``. That is
    exactly how the numba kernels and the array path index it, so the same
    lookup that picked the observed overlap picks its independence point.

    Two variants suffice rather than four, because ``overlap_lookup`` only ever
    takes the values {0, 1, -1}: ``1 - b`` never occurs in the kernels.
    """
    M, stats, n_off = _null_stats(gs_matrix, ff_matrix)
    n_gs = gs_matrix.shape[1]
    ff_idx = n_off + np.asarray(_ensure_numpy(chunk_inds), dtype=np.int64)
    ## TIER 4: the triangle path needs only columns [col_start, n), which is
    ## where half of this stage's saving comes from -- the independence point
    ## is as expensive per pair as the overlap.
    gs_idx = np.arange(col_start, n_gs, dtype=np.int64)

    if USING_GPU:
        # CUDA float64 device kernel. It is bit-identical to the numba path --
        # the same galloping search (over LEVELS since Tier 2, which returns
        # the same integer k), the same per-pair sequential accumulation, no
        # cross-thread reduction, and compiled with -fmad=false so the
        # multiply-add is not contracted (see backend_cuda). Gated at
        # 0.000e+00 by optimisation/nemo/gate_levels_nemo.py, which checks the
        # level kernel against the per-value one on BOTH backends and
        # cross-checks CUDA-levels against the CPU reference directly.
        # optimisation/nemo/gate_cuda_null.py still gates the per-value pair.
        #
        # No try/except around this: if the device is unavailable the brief
        # requires a loud failure, because silently finishing on CPU would
        # report a GPU timing that means something else entirely.
        from . import backend_cuda
        stack = (backend_cuda.null_mean_stack_levels_cuda(stats, ff_idx, gs_idx)
                 if isinstance(stats, es_null.LevelStats)
                 else backend_cuda.null_mean_stack_cuda(stats, ff_idx, gs_idx))
    elif isinstance(stats, es_null.LevelStats):
        stack = es_null.null_mean_stack_levels(
            M, fixed_feature_inds=ff_idx,
            feature_inds=gs_idx, stats=stats)
    else:
        stack = es_null.null_mean_stack(
            M, fixed_feature_inds=ff_idx,
            feature_inds=gs_idx, stats=stats)

    if xp_mod is not None and xp_mod is not np:
        stack = xp_mod.asarray(stack)
    return stack


def calc_es_metrics_vec(
    feature_inds, sample_cardinality, feature_sums, minority_states, num_cores=-1,
    chunksize: Optional[int] = None, col_start: int = 0
):
    """
    This function calcualtes the ES metrics for one of the features in the secondary_features object against
    every variable/feature in the adata object.

    `feature_ind` - Indicates the column of secondary_features being used.
    `sample_cardinality` - Inherited scalar of the number of samples in adata.
    `feature_sums` - Inherited vector of the columns sums of adata.
    `minority_states` - Inherited vector of the minority state sums of each column of adata.
    """
    # When on CPU, ensure all input arrays are NumPy (handles GPU->CPU switching)
    if not USING_GPU:
        feature_inds = np.asarray(_ensure_numpy(feature_inds))
        feature_sums = np.asarray(_ensure_numpy(feature_sums))
        minority_states = np.asarray(_ensure_numpy(minority_states))

    ## TIER 4, ALL BACKENDS. `col_start` drops the columns an earlier chunk
    ## already produced as its mirror, so each chunk spans n - col_start
    ## columns instead of n. Every per-pair input is an elementwise function of
    ## the two genes, so narrowing the column set is exactly slicing the
    ## full-width result: no value a surviving pair receives depends on which
    ## other columns were present. The CUDA and Metal kernels need no change --
    ## they are simply handed a narrower matrix.
    _gs = global_scaled_matrix if not col_start else global_scaled_matrix[:, col_start:]
    if col_start:
        ## Slice in place, in whatever array module these already are. Forcing
        ## them to NumPy here would be wrong on CUDA: the block above has
        ## already normalised them for the CPU path, and on the GPU path they
        ## are CuPy, so a host copy would then be compared against a device
        ## array and raise.
        feature_sums = feature_sums[col_start:]
        minority_states = minority_states[col_start:]

    ## Extract the Fixed Feature (FF)
    # secondary_features is always scipy CSC (kept on CPU for all backends).
    fixed_features = secondary_features[:, feature_inds]
    # Convert to the correct backend format.
    if USING_GPU:
        # GPU path: convert this scipy chunk to CuPy sparse for the CUDA kernel.
        # Chunk nnz ≈ 5% of total (controlled by the outer loop) so always within int32.
        fixed_features = fixed_features.tocsc()
        fixed_features.sort_indices()
        fixed_features = xpsparse.csc_matrix(fixed_features)
    else:
        # CPU or MLX path: ensure scipy CSC with sorted indices
        fixed_features = _ensure_numpy(fixed_features)
        if not spsparse.issparse(fixed_features):
            fixed_features = spsparse.csc_matrix(fixed_features)
        else:
            fixed_features = fixed_features.tocsc()
        # Ensure indices are sorted (required for two-pointer merge algorithm in Numba)
        fixed_features.sort_indices()

    ## float64 accumulation regardless of the layer's dtype: a float32 column
    ## sum over many samples loses ~1e-6 relative, which propagates through
    ## RFm/QFm into SW and SG. The ACCUMULATION happens in float64 on the host;
    ## the result is then moved back to the device, which is a transfer of
    ## n_chunk elements. Cast at the point of use -- never degrade the
    ## accumulation to suit a consumer.
    ##
    ## Under MLX/Metal this stays NumPy and that is correct: `use_mlx()` sets
    ## `backend.xp = np` and `using_gpu = False`, because MLX is used only for
    ## the custom overlaps kernel in `backend_mlx`, which takes the two scipy
    ## CSC matrices and casts their `.data` to float32 itself. Metal does not
    ## support float64 (`overlaps_and_inverse_mlx` raises on `use_float64`),
    ## and it never sees this vector.
    fixed_features_cardinality = _exact_column_sums(fixed_features)
    if USING_GPU:
        fixed_features_cardinality = xp.asarray(fixed_features_cardinality)
    fixed_feature_minority_states = fixed_features_cardinality.copy()
    idxs = fixed_feature_minority_states >= (sample_cardinality / 2)
    if idxs.any():
        fixed_feature_minority_states[idxs] = (
            sample_cardinality - fixed_feature_minority_states[idxs]
        )
    ## Identify where FF is the QF or RF
    FF_QF_vs_RF = fixed_feature_minority_states[:, None] > minority_states[None, :]
    ## Calculate the QFms, RFms, RFMs and QFMs for each FF and secondary feature pair
    # Use numpy explicitly when on CPU
    arr_mod = np if not USING_GPU else xp
    RFms = arr_mod.where(~FF_QF_vs_RF, fixed_feature_minority_states[:, None], minority_states[None, :])
    QFms = arr_mod.where(FF_QF_vs_RF, fixed_feature_minority_states[:, None], minority_states[None, :])
    RFMs = sample_cardinality - RFms
    QFMs = sample_cardinality - QFms

    ## Calculate the values of (x) that correspond to the maximum for each overlap scenario (mm, Mm, mM and MM) (m = minority, M = majority)
    max_ent_x_mm = (RFms * QFms) / (RFms + RFMs)
    max_ent_x_Mm = (QFMs * RFms) / (RFms + RFMs)
    max_ent_x_mM = (RFMs * QFms) / (RFms + RFMs)
    max_ent_x_MM = (RFMs * QFMs) / (RFms + RFMs)
    max_ent_options = arr_mod.array([max_ent_x_mm, max_ent_x_Mm, max_ent_x_mM, max_ent_x_MM])
    ## v3: THE INDEPENDENCE POINT, built alongside the apex arrays above --
    ## which stay exactly as they are, because the apex is still the landmark
    ## the traversal path routes over.
    null_mean_stack = _null_block(
        global_scaled_matrix, secondary_features, feature_inds, xp_mod=arr_mod,
        col_start=col_start)
    ######
    ## Calculate the overlap between the FF states and the secondary features
    if not USING_GPU and not USING_MLX:
        # CPU path: fused overlap + ESS kernel (single pass, no intermediate arrays)
        case_idxs, case_patterns, overlap_lookup = _build_case_tables(
            fixed_features_cardinality, sample_cardinality, feature_sums, FF_QF_vs_RF)
        use_float64 = (backend.dtype == np.float64)
        target_dtype = np.float64 if use_float64 else np.float32
        ff_csc = fixed_features  # already CSC with sorted indices
        ff_data = np.ascontiguousarray(ff_csc.data, dtype=target_dtype)
        ff_indices = np.ascontiguousarray(ff_csc.indices, dtype=np.int32)
        ff_indptr = np.ascontiguousarray(ff_csc.indptr, dtype=np.int32)
        gs_data = np.ascontiguousarray(_gs.data, dtype=target_dtype)
        gs_indices = np.ascontiguousarray(_gs.indices, dtype=np.int32)
        gs_indptr = np.ascontiguousarray(_gs.indptr, dtype=np.int64)
        all_ESSs, all_EPs, all_SWs, all_SGs = _fused_overlap_ess_numba(
            ff_data, ff_indices, ff_indptr,
            gs_data, gs_indices, gs_indptr,
            fixed_features.shape[1], _gs.shape[1],
            RFms, QFms, RFMs, QFMs, max_ent_options,
            sample_cardinality,
            case_idxs, case_patterns, overlap_lookup,
            np.ascontiguousarray(_ensure_numpy(null_mean_stack),
                                 dtype=np.float64),
            _EPS_FLOAT64,   # this kernel sums overlaps in float64 -- see _working_eps
        )
        ## TIER 1: `.astype` always copies unless copy=False, and these four are
        ## no-ops whenever the kernel's float64 output already matches backend.dtype
        ## (i.e. under upcast=True). copy=False keeps the cast where it is needed and
        ## skips the allocation where it is not. Values are unchanged either way.
        target = backend.dtype
        all_ESSs = all_ESSs.astype(target, copy=False)
        all_EPs = all_EPs.astype(target, copy=False)
        all_SWs = all_SWs.astype(target, copy=False)
        all_SGs = all_SGs.astype(target, copy=False)
    else:
        # GPU/MLX path: separate overlap computation + vectorized ESS
        overlaps, inverse_overlaps, case_idxs, case_patterns, overlap_lookup = get_overlap_info_vec(
            fixed_features, fixed_features_cardinality, sample_cardinality,
            feature_sums, FF_QF_vs_RF, gs_matrix=_gs,
        )
        # Overlaps are computed — free the GPU copy of this chunk to reclaim VRAM
        if USING_GPU:
            del fixed_features
            xp.get_default_memory_pool().free_all_blocks()
        all_ESSs, all_D_EPs, all_O_EPs, all_SWs, all_SGs = calc_ESSs_chunked(
            RFms, QFms, RFMs, QFMs, max_ent_options,
            sample_cardinality, overlaps, inverse_overlaps,
            case_idxs, case_patterns, overlap_lookup,
            null_mean_stack=null_mean_stack,
            xp_mod=arr_mod, chunksize=chunksize,
        )
        ## v2 forced both EP legs to 0 where ESS == 1. v3 does not: EP is
        ## referenced to the independence point, and its value at a perfect
        ## sort is whatever that reference gives, not a special case.
        all_EPs = nanmaximum(all_D_EPs, all_O_EPs)
    return all_ESSs, all_EPs, all_SWs, all_SGs


def get_overlap_info_vec(
    fixed_features, fixed_features_cardinality, sample_cardinality, feature_sums,
    FF_QF_vs_RF, gs_matrix=None
):
    """
    For any pair of features the ES mathematical framework has a set of logical rules regarding how the ES metrics
    should be calcualted. These logical rules dictate which of the two features is the reference feature (RF) or query feature
    (QF) and which of the 4 Entropy Sort Equations (ESE 1-4) should be used (Add reference to supplemental figure of
    new manuscript when ready).
    """
    ## `gs_matrix` is the secondary-feature matrix to compare against, which
    ## the triangle path narrows to columns [col_start, n). Defaults to the
    ## module-level full matrix so every existing caller is unaffected.
    if gs_matrix is None:
        gs_matrix = global_scaled_matrix

    ## Pairwise calculate total overlaps of FF values with the values every other a feature in adata
    # Determine precision from backend.dtype
    use_float64 = (backend.dtype == np.float64)

    if USING_GPU:
        fixed_features_csc = fixed_features.tocsc()
        n_ff = fixed_features.shape[1]
        n_gs = int(feature_sums.shape[0])  # total number of global features

        # Pre-allocate full output arrays on GPU for this secondary-feature chunk
        overlaps         = xp.zeros((n_ff, n_gs), dtype=backend.dtype)
        inverse_overlaps = xp.zeros((n_ff, n_gs), dtype=backend.dtype)

        kernel        = overlaps_and_inverse_cuda(use_float64=use_float64)
        block         = (16, 16)
        ## TIER 3: `.astype` copies unless told not to. `create_scaled_matrix`
        ## already stores at `backend.dtype`, so on the normal path these casts
        ## are no-ops that were nonetheless allocating and copying a full
        ## nnz-sized device buffer EVERY CHUNK. The kernels only read them.
        ff_data_gpu   = fixed_features_csc.data.astype(backend.dtype, copy=False)
        ff_idx_gpu    = fixed_features_csc.indices
        ff_indptr_gpu = fixed_features_csc.indptr

        if spsparse.issparse(gs_matrix):
            # Large-dataset path: gs_matrix kept on CPU (nnz > INT32_MAX).
            # Sub-chunk it so each GPU transfer stays within int32.
            # Boundary calculation uses the actual per-column nnz from indptr —
            # non-uniform sparsity (e.g. all dense genes in the first half) is handled
            # correctly because we greedily pack columns by real nnz, not by position.
            INT32_MAX    = int(np.iinfo(np.int32).max)
            SAFE_NNZ_MAX = int(INT32_MAX * 0.95)    # 5% safety margin
            gs_indptr_np = np.asarray(gs_matrix.indptr, dtype=np.int64)

            # Greedy boundary computation: pack as many columns as possible
            # into each sub-chunk while keeping cumulative nnz <= SAFE_NNZ_MAX
            js_boundaries = [0]
            while js_boundaries[-1] < n_gs:
                j0 = js_boundaries[-1]
                cumnnz = gs_indptr_np[j0 + 1:] - gs_indptr_np[j0]
                safe   = int(np.searchsorted(cumnnz, SAFE_NNZ_MAX, side="left"))
                j1     = min(j0 + max(1, safe), n_gs)
                if j1 >= n_gs:
                    break
                js_boundaries.append(j1)
            js_boundaries.append(n_gs)

            gs_data_np    = gs_matrix.data
            gs_indices_np = gs_matrix.indices

            for js, je in zip(js_boundaries[:-1], js_boundaries[1:]):
                nnz_s    = int(gs_indptr_np[js])
                nnz_e    = int(gs_indptr_np[je])
                n_gs_sub = je - js

                # Transfer raw arrays for this sub-chunk to GPU (no full CuPy sparse object)
                gs_data_gpu    = xp.asarray(gs_data_np[nnz_s:nnz_e].astype(backend.dtype, copy=False))
                gs_indices_gpu = xp.asarray(gs_indices_np[nnz_s:nnz_e].astype(np.int32))
                # Zero-based indptr for sub-chunk (values guaranteed within int32 by SAFE_NNZ_MAX)
                gs_indptr_sub = (gs_indptr_np[js:je + 1] - gs_indptr_np[js]).astype(np.int32)
                gs_indptr_gpu = xp.asarray(gs_indptr_sub)

                grid = (
                    (n_ff    + block[0] - 1) // block[0],
                    (n_gs_sub + block[1] - 1) // block[1],
                )
                kernel(
                    grid, block,
                    (
                        ff_data_gpu, ff_idx_gpu, ff_indptr_gpu,
                        gs_data_gpu, gs_indices_gpu, gs_indptr_gpu,
                        overlaps.ravel(), inverse_overlaps.ravel(),
                        n_ff, n_gs_sub,
                        n_gs, js,   # n_features_total, j_offset
                    ),
                )
                del gs_data_gpu, gs_indices_gpu, gs_indptr_gpu
                xp.get_default_memory_pool().free_all_blocks()
        else:
            # Normal path: gs_matrix is CuPy (nnz <= INT32_MAX), single kernel call.
            # Pass j_offset=0 and n_features_total=n_gs (same as before, just with new params).
            global_scaled_matrix_csc = gs_matrix.tocsc()
            grid = (
                (n_ff + block[0] - 1) // block[0],
                (n_gs  + block[1] - 1) // block[1],
            )
            kernel(
                grid, block,
                (
                    ff_data_gpu, ff_idx_gpu, ff_indptr_gpu,
                    global_scaled_matrix_csc.data.astype(backend.dtype, copy=False),
                    global_scaled_matrix_csc.indices,
                    global_scaled_matrix_csc.indptr,
                    overlaps.ravel(), inverse_overlaps.ravel(),
                    n_ff, n_gs,
                    n_gs, 0,   # n_features_total=n_gs, j_offset=0 (single chunk)
                ),
            )
    elif USING_MLX:
        from .backend_mlx import overlaps_and_inverse_mlx
        fixed_features_csc = fixed_features.tocsc()
        global_scaled_matrix_csc = gs_matrix.tocsc()
        overlaps, inverse_overlaps = overlaps_and_inverse_mlx(
            fixed_features_csc, global_scaled_matrix_csc, use_float64=use_float64
        )
    else:
        # Use sparse-sparse two-pointer merge (no densification needed)
        # Ensure all arrays are NumPy arrays with correct dtypes (handles GPU->CPU switching)
        # Numba expects specific dtypes: float32/64 for data, int32/int64 for indices
        target_dtype = np.float64 if use_float64 else np.float32
        ff_data = np.ascontiguousarray(_ensure_numpy(fixed_features.data), dtype=target_dtype)
        ff_indices = np.ascontiguousarray(_ensure_numpy(fixed_features.indices), dtype=np.int32)
        ff_indptr = np.ascontiguousarray(_ensure_numpy(fixed_features.indptr), dtype=np.int32)
        gs_data = np.ascontiguousarray(_ensure_numpy(gs_matrix.data), dtype=target_dtype)
        gs_indices = np.ascontiguousarray(_ensure_numpy(gs_matrix.indices), dtype=np.int32)
        gs_indptr = np.ascontiguousarray(_ensure_numpy(gs_matrix.indptr), dtype=np.int64)
        overlaps, inverse_overlaps = overlaps_and_inverse_sparse(
            ff_data,
            ff_indices,
            ff_indptr,
            gs_data,
            gs_indices,
            gs_indptr,
            fixed_features.shape[0],      # n_samples
            fixed_features.shape[1],      # n_fixed_features
            gs_matrix.shape[1], # n_features
            use_float64=use_float64
        )

    # Calculate our ineqs and reshape for broadcasting
    ff_is_min = (fixed_features_cardinality < (sample_cardinality / 2))[:, None]
    sf_is_min = (feature_sums < (sample_cardinality / 2))[None, :]
    # Map each case to its corresponding indices
    case_patterns = xp.array(
        [
            [0, -1, 0, 1],  # case_8: ff=0, sf=0, FF_QF_vs_RF=0
            [0, 0, -1, 1],  # case_7: ff=0, sf=0, FF_QF_vs_RF=1
            [-1, 0, 1, 0],  # case_6: ff=0, sf=1, FF_QF_vs_RF=0
            [-1, 1, 0, 0],  # case_5: ff=0, sf=1, FF_QF_vs_RF=1
            [0, 1, 0, -1],  # case_4: ff=1, sf=0, FF_QF_vs_RF=0
            [0, 0, 1, -1],  # case_3: ff=1, sf=0, FF_QF_vs_RF=1
            [1, 0, -1, 0],  # case_2: ff=1, sf=1, FF_QF_vs_RF=0
            [1, -1, 0, 0],  # case_1: ff=1, sf=1, FF_QF_vs_RF=1
        ],
        dtype=xp.int8,
    )
    # Shift to get 4/2/1 for each case, mapping to indices for the cases defined above
    # NOTE: These ints are the indices of the case_patterns array, NOT the case number, i.e. 7 = case_1
    case_idxs = (
        (ff_is_min.astype(int) << 2) + (sf_is_min.astype(int) << 1) + FF_QF_vs_RF.astype(int)
    ).astype(xp.int8)
    # Get the rows for each case where we insert the overlaps (+1) and inverse overlaps (-1)
    row_map = xp.stack(
        [xp.argmax(case_patterns, axis=1), xp.argmin(case_patterns, axis=1)],
        axis=1,
        dtype=xp.int8,
    )
    # Now define a lookup table for which overlap to use
    # 0 = overlaps, 1 = inverse_overlaps, -1 = not relevant
    overlap_lookup = xp.full((8, 4), -1, dtype=xp.int8)
    # Insert the overlaps and inverse overlaps for each case for each col (mm, Mm, mM, MM)
    # NOTE: put_along_axis is availabile in cupy v14, which is prerelease at the time of writing
    # So we just drop down to numpy and convert back to cupy until it's in stable release to avoid issues
    if USING_GPU:
        # Convert to numpy
        overlap_lookup = xp.asnumpy(overlap_lookup).astype(xp.int8)
        row_map = xp.asnumpy(row_map).astype(xp.int8)
        # Run using numpy explicitly
        np.put_along_axis(overlap_lookup, row_map, [0, 1], axis=1)
        # Convert back to cupy
        overlap_lookup = xp.asarray(overlap_lookup, dtype=xp.int8)
        row_map = xp.asarray(row_map, dtype=xp.int8)
    else:
        xp.put_along_axis(overlap_lookup, row_map, [0, 1], axis=1)
    # Now return the overlaps, and what we need to extract everything needed for ESS calcs later
    # Ensure all outputs are NumPy arrays when on CPU (handles GPU->CPU switching)
    if not USING_GPU:
        overlaps = np.asarray(_ensure_numpy(overlaps))
        inverse_overlaps = np.asarray(_ensure_numpy(inverse_overlaps))
        case_idxs = np.asarray(_ensure_numpy(case_idxs))
        case_patterns = np.asarray(_ensure_numpy(case_patterns))
        overlap_lookup = np.asarray(_ensure_numpy(overlap_lookup))
    return overlaps, inverse_overlaps, case_idxs, case_patterns, overlap_lookup


def overlaps_and_inverse_cuda(use_float64=False):
    """
    Combined CUDA kernel computing both overlaps and inverse_overlaps in one pass.
    Uses sparse CSC format and two-pointer merge algorithm.

    Parameters:
        use_float64: If True, use double precision. If False (default), use float32.

    This is more efficient than two separate kernels because:
    - Sparse matrix data is read from GPU memory only once
    - Single kernel launch instead of two
    - Single two-pointer traversal computes both outputs
    """
    # Select types based on precision
    dtype_cuda = "double" if use_float64 else "float"
    min_func = "fmin" if use_float64 else "fminf"
    suffix = "" if use_float64 else "f"

    kernel_code = f"""
    extern "C" __global__
    void compute_overlaps_and_inverse_sparse(
        const {dtype_cuda}* ff_data,
        const int* ff_indices,
        const int* ff_indptr,
        const {dtype_cuda}* gs_data,
        const int* gs_indices,
        const int* gs_indptr,
        {dtype_cuda}* overlaps,
        {dtype_cuda}* inverse_overlaps,
        int n_fixed_features,
        int n_features_subchunk,
        int n_features_total,
        int j_offset) {{

        int i = blockIdx.x * blockDim.x + threadIdx.x;  // fixed_feature index
        int j = blockIdx.y * blockDim.y + threadIdx.y;  // local feature index within subchunk

        if (i >= n_fixed_features || j >= n_features_subchunk) return;

        // Get column ranges for CSC format
        int ff_start = ff_indptr[i];
        int ff_end = ff_indptr[i + 1];
        int gs_start = gs_indptr[j];
        int gs_end = gs_indptr[j + 1];

        // Initialize accumulators
        // ACCUMULATE IN DOUBLE, ALWAYS -- storage precision is not summation
        // precision. At the default (float32) this kernel declared `float`,
        // while `_fused_overlap_ess_numba` sums into a plain Python float
        // inside njit, i.e. float64, whatever the data dtype. The backends
        // therefore disagreed, and the two orientations of a pair disagreed
        // with each other by 2.97e-03 in ESS (measured, 1500 genes,
        // upcast=False) against 9.10e-13 on CPU -- enough to flip
        // argmax|ESS| curve selection.
        //
        // CUDA has double, so unlike Metal this needs no compensated-summation
        // trick: matching the CPU accumulator is simpler and closer to the
        // reference. Operands are widened before `fmin`, as the numba kernel
        // does with `float(ff_data[ff_ptr])`.
        double overlap_sum = 0.0;
        double inverse_overlap_sum = 0.0;

        // Two-pointer merge algorithm
        int ff_ptr = ff_start;
        int gs_ptr = gs_start;

        while (ff_ptr < ff_end && gs_ptr < gs_end) {{
            int ff_row = ff_indices[ff_ptr];
            int gs_row = gs_indices[gs_ptr];

            if (ff_row == gs_row) {{
                // Case 1: Both non-zero at this row
                double ff_val = (double)ff_data[ff_ptr];
                double gs_val = (double)gs_data[gs_ptr];
                overlap_sum += fmin(ff_val, gs_val);
                inverse_overlap_sum += fmin(1.0 - ff_val, gs_val);
                ff_ptr++;
                gs_ptr++;
            }} else if (ff_row < gs_row) {{
                // Case 2: ff non-zero, gs zero - no contribution to either
                ff_ptr++;
            }} else {{
                // Case 3: ff zero, gs non-zero
                // overlap: min(0, gs_val) = 0, no contribution
                // inverse_overlap: min(1-0, gs_val) = gs_val
                inverse_overlap_sum += (double)gs_data[gs_ptr];
                gs_ptr++;
            }}
        }}

        // Handle remaining gs elements (ff exhausted, so ff=0 for these rows)
        while (gs_ptr < gs_end) {{
            inverse_overlap_sum += (double)gs_data[gs_ptr];
            gs_ptr++;
        }}

        // Store results at the correct position in the full (pre-allocated) output array.
        // j_offset shifts the local column index j to the global column index.
        int idx = i * n_features_total + (j + j_offset);
        overlaps[idx] = ({dtype_cuda})overlap_sum;
        inverse_overlaps[idx] = ({dtype_cuda})inverse_overlap_sum;
    }}
    """

    module = xp.RawModule(code=kernel_code)
    return module.get_function("compute_overlaps_and_inverse_sparse")

@njit(parallel=True, cache=True)
def _overlaps_and_inverse_sparse_f32(
    ff_data, ff_indices, ff_indptr,
    gs_data, gs_indices, gs_indptr,
    n_samples, n_fixed_features, n_features,
):
    """Float32 version of overlaps_and_inverse_sparse."""
    overlaps = np.zeros((n_fixed_features, n_features), dtype=np.float32)
    inverse_overlaps = np.zeros((n_fixed_features, n_features), dtype=np.float32)

    for i in prange(n_fixed_features):
        ff_start = ff_indptr[i]
        ff_end = ff_indptr[i + 1]
        for j in range(n_features):
            gs_start = gs_indptr[j]
            gs_end = gs_indptr[j + 1]
            overlap_sum = np.float32(0.0)
            inverse_overlap_sum = np.float32(0.0)
            ff_ptr = ff_start
            gs_ptr = gs_start
            while ff_ptr < ff_end and gs_ptr < gs_end:
                ff_row = ff_indices[ff_ptr]
                gs_row = gs_indices[gs_ptr]
                if ff_row == gs_row:
                    ff_val = ff_data[ff_ptr]
                    gs_val = gs_data[gs_ptr]
                    overlap_sum += min(ff_val, gs_val)
                    inverse_overlap_sum += min(np.float32(1.0) - ff_val, gs_val)
                    ff_ptr += 1
                    gs_ptr += 1
                elif ff_row < gs_row:
                    ff_ptr += 1
                else:
                    inverse_overlap_sum += gs_data[gs_ptr]
                    gs_ptr += 1
            while gs_ptr < gs_end:
                inverse_overlap_sum += gs_data[gs_ptr]
                gs_ptr += 1
            overlaps[i, j] = overlap_sum
            inverse_overlaps[i, j] = inverse_overlap_sum
    return overlaps, inverse_overlaps


@njit(parallel=True, cache=True)
def _overlaps_and_inverse_sparse_f64(
    ff_data, ff_indices, ff_indptr,
    gs_data, gs_indices, gs_indptr,
    n_samples, n_fixed_features, n_features,
):
    """Float64 version of overlaps_and_inverse_sparse."""
    overlaps = np.zeros((n_fixed_features, n_features), dtype=np.float64)
    inverse_overlaps = np.zeros((n_fixed_features, n_features), dtype=np.float64)

    for i in prange(n_fixed_features):
        ff_start = ff_indptr[i]
        ff_end = ff_indptr[i + 1]
        for j in range(n_features):
            gs_start = gs_indptr[j]
            gs_end = gs_indptr[j + 1]
            overlap_sum = 0.0
            inverse_overlap_sum = 0.0
            ff_ptr = ff_start
            gs_ptr = gs_start
            while ff_ptr < ff_end and gs_ptr < gs_end:
                ff_row = ff_indices[ff_ptr]
                gs_row = gs_indices[gs_ptr]
                if ff_row == gs_row:
                    ff_val = ff_data[ff_ptr]
                    gs_val = gs_data[gs_ptr]
                    overlap_sum += min(ff_val, gs_val)
                    inverse_overlap_sum += min(1.0 - ff_val, gs_val)
                    ff_ptr += 1
                    gs_ptr += 1
                elif ff_row < gs_row:
                    ff_ptr += 1
                else:
                    inverse_overlap_sum += gs_data[gs_ptr]
                    gs_ptr += 1
            while gs_ptr < gs_end:
                inverse_overlap_sum += gs_data[gs_ptr]
                gs_ptr += 1
            overlaps[i, j] = overlap_sum
            inverse_overlaps[i, j] = inverse_overlap_sum
    return overlaps, inverse_overlaps


def overlaps_and_inverse_sparse(
    ff_data, ff_indices, ff_indptr,
    gs_data, gs_indices, gs_indptr,
    n_samples, n_fixed_features, n_features,
    use_float64=False
):
    """
    Compute overlaps and inverse_overlaps using two-pointer merge on sparse matrices.

    Parameters:
        ff_data: Non-zero values from fixed_features sparse matrix
        ff_indices: Row indices for ff_data
        ff_indptr: Column pointers for fixed_features (CSC format)
        gs_data: Non-zero values from global_scaled_matrix
        gs_indices: Row indices for gs_data
        gs_indptr: Column pointers for global_scaled_matrix (CSC format)
        n_samples: Number of samples (rows)
        n_fixed_features: Number of fixed features (columns in fixed_features)
        n_features: Number of features (columns in global_scaled_matrix)
        use_float64: If True, use float64 output. If False (default), use float32.

    Returns:
        (overlaps, inverse_overlaps): Both shaped (n_fixed_features, n_features)
    """
    if use_float64:
        return _overlaps_and_inverse_sparse_f64(
            ff_data, ff_indices, ff_indptr,
            gs_data, gs_indices, gs_indptr,
            n_samples, n_fixed_features, n_features,
        )
    else:
        return _overlaps_and_inverse_sparse_f32(
            ff_data, ff_indices, ff_indptr,
            gs_data, gs_indices, gs_indptr,
            n_samples, n_fixed_features, n_features,
        )


@njit(inline='always')
def _safe_plogp(x):
    """Compute x * log(x), with convention 0*log(0) = 0."""
    if x <= 0.0:
        return 0.0
    return x * math.log(x)


@njit(inline='always')
def _safe_wbe(W, a, Ts):
    """Weighted binary entropy: -(W/Ts) * [p*log(p) + (1-p)*log(1-p)] where p = a/W."""
    if W <= 0.0 or Ts <= 0.0:
        return 0.0
    p = a / W
    q = 1.0 - p
    return -(W / Ts) * (_safe_plogp(p) + _safe_plogp(q))


## ===================================================================
## ESFS v3: THE INDEPENDENCE-ANCHORED QUANTITIES
##
## Everything below measures the observed overlap against the
## INDEPENDENCE POINT `x_ind` (es_null.null_mean_stack) rather than the
## curve APEX. On BINARY features the two coincide and every formula
## here reduces to the v2 expression it replaces; on continuous
## features they are different points on the same curve.
##
## NOTE ON THE APEX: `apex_x` and `ind_E = CE(apex)` are STILL USED --
## they are not vestigial. The traversal distance `_tv_path` routes
## OVER the peak when the peak lies between the two overlaps, and the
## SW denominator uses `2*ind_E - ref_E` on that branch. v3 removes the
## apex as an ANCHOR, not the apex as a landmark.
##
## Lifted from the ESFS2 development build, where each was validated
## against the shipped kernel.
## ===================================================================

_ESFS2_FLAG_UNDETECTABLE = 1
_ESFS2_FLAG_CLIPPED = 2
_ESFS2_FLAG_DEGENERATE = 4
_ESFS2_FLAG_ANCHOR_CLAMPED = 8
_ESFS2_FLAG_EPRE_UNDEFINED = 16
_EPRE_MIN_RUN_FRAC = 1e-12
# Precision floor for "is this length zero?".
#
# _EPRE_MIN_RUN_FRAC alone is a float64-sized tolerance: 1e-12 relative to the overlap
# range lands ~1e-9 absolute, while one float32 ULP at a typical overlap is already
# ~7.6e-6. On the float32 array path the guard therefore could not detect a degenerate
# length at all, and EP was computed from a denominator made of rounding noise.
#
# The floor has to match how the error actually arises. `x` is a SEQUENTIAL SUM over
# `Ts` samples, whose rounding error grows as ~sqrt(Ts) * eps * S with S the magnitude
# of the sum -- so the floor scales with BOTH the sample count and the overlap
# magnitude. A floor flat in S catches sparse genes and misses dense ones, which is
# exactly the partial failure that was observed while calibrating this.
#
# In float64 this term is ~1e-11 relative and the _EPRE_MIN_RUN_FRAC term still
# governs, so float64 behaviour is unchanged.
_EPRE_ULP_MULT = 8.0


def _working_eps():
    """Machine epsilon of the precision in which the OVERLAP was accumulated.

    This is deliberately not `backend.dtype`. `backend.dtype` is the STORAGE
    precision of the outputs; it is not the precision the overlap was summed in,
    and those differ by path:

      * `_fused_overlap_ess_numba` sums into a plain Python float inside `njit`,
        i.e. **float64**, even when `ff_data`/`gs_data` are stored float32. Its
        overlaps are therefore float64-accurate and `x` lands exactly on the
        domain endpoint at a perfect sort.
      * the array path takes precomputed overlaps from `get_overlap_info_vec`,
        which accumulates at `backend.dtype` -- float32 by default.

    Using `backend.dtype` for both applies a float32-sized tolerance to float64
    arithmetic on the CPU path, which widens the degeneracy test far beyond what
    that path needs and reclassifies genuinely small D/O lengths as degenerate.
    Measured cost of getting this wrong: EPs drifting from ESFS2 by up to
    7.577e-03 on the colon run, on cells that are not perfect sorts at all.

    So callers pass the epsilon that matches how THEIR overlaps were made; this
    helper serves the paths that follow `backend.dtype`.
    """
    return float(np.finfo(np.float64 if backend.dtype == np.float64
                          else np.float32).eps)


# the fused CPU kernel accumulates overlaps in float64 whatever the storage dtype
_EPS_FLOAT64 = float(np.finfo(np.float64).eps)


@njit(inline='always')
def _epre_min_run(min_overlap, max_overlap, Ts, eps_work):
    """Smallest length on the overlap axis that counts as non-zero.

    max(relative-to-range floor, precision floor). The second term is what makes the
    degeneracy detectable in float32; in float64 it is negligible and the first term
    still governs, which is why float64 results are unaffected.
    """
    rng = max_overlap - min_overlap
    if rng < 0.0:
        rng = 0.0
    a = _EPRE_MIN_RUN_FRAC * rng
    scale = max_overlap if max_overlap > 0.0 else rng
    b = _EPRE_ULP_MULT * eps_work * math.sqrt(Ts) * scale
    return a if a > b else b
_ANCHOR_IND = 1
_SW_NORM_D_SIDE = 0
_SEL_KEY_ESSRE = 0
_EPRE_REF_CE_XIND = 0


def _wbe_vec(W, a, Ts, xp_mod):
    """Elementwise weighted binary entropy -- the array-module twin of `_safe_wbe`.

    Uses the same 0*log(0) == 0 convention, implemented with `where`-guarded
    logs so no NaN is produced for out-of-domain arguments (a <= 0, a >= W),
    which is required on MLX where NaN propagation through `where` differs from
    NumPy's. Only `where`, `log`, `zeros_like` and arithmetic are used, so this
    stays inside the attribute set the vectorised kernel is proxy-asserted
    against.
    """
    W = W.astype(xp_mod.float64) if hasattr(W, "astype") else W
    ok_W = W > 0.0
    Ws = xp_mod.where(ok_W, W, 1.0)
    p = a / Ws
    q = 1.0 - p
    p_ok = p > 0.0
    q_ok = q > 0.0
    plogp = xp_mod.where(p_ok, p * xp_mod.log(xp_mod.where(p_ok, p, 1.0)), 0.0)
    qlogq = xp_mod.where(q_ok, q * xp_mod.log(xp_mod.where(q_ok, q, 1.0)), 0.0)
    return xp_mod.where(ok_W, -(Ws / Ts) * (plogp + qlogq), 0.0)


def _ce_at_vec(use_curve, x, RFms, RFMs, QFms, QFMs, Ts, xp_mod):
    """Elementwise CE of the given curve at overlap ``x`` -- twin of `_ce_at`."""
    if use_curve == 0:
        return (_wbe_vec(RFms, x, Ts, xp_mod)
                + _wbe_vec(RFMs, QFms - x, Ts, xp_mod))
    elif use_curve == 1:
        return (_wbe_vec(RFms, x, Ts, xp_mod)
                + _wbe_vec(RFMs, RFMs - QFMs + x, Ts, xp_mod))
    elif use_curve == 2:
        return (_wbe_vec(RFms, QFms - x, Ts, xp_mod)
                + _wbe_vec(RFMs, x, Ts, xp_mod))
    else:
        return (_wbe_vec(RFms, RFms - QFMs + x, Ts, xp_mod)
                + _wbe_vec(RFMs, RFMs - x, Ts, xp_mod))


def _min_e_at_vec(use_curve, SD_neg, RFms, RFMs, QFms, QFMs, Ts, xp_mod):
    """Elementwise published ``min_E`` -- twin of `_min_e_at`.

    ``SD_neg`` is the boolean mask ``SD < 0``; the branch it selects is the one
    the RE-ANCHORED SD picks, which is the point of taking it as an argument
    rather than recomputing it from the apex.
    """
    if use_curve == 0:
        neg = _wbe_vec(RFMs, QFms, Ts, xp_mod)
        pos = _wbe_vec(RFMs, QFms - RFms, Ts, xp_mod)
    elif use_curve == 1:
        neg = _wbe_vec(RFMs, RFMs - QFMs, Ts, xp_mod)
        pos = _wbe_vec(RFMs, RFMs - QFMs + RFms, Ts, xp_mod)
    elif use_curve == 2:
        neg = _wbe_vec(RFMs, RFMs - QFMs, Ts, xp_mod)
        pos = _wbe_vec(RFMs, RFMs - QFMs + RFms, Ts, xp_mod)
    else:
        neg = _wbe_vec(RFMs, RFMs - (QFMs - RFms), Ts, xp_mod)
        pos = _wbe_vec(RFMs, RFMs - xp_mod.minimum(QFMs, RFMs), Ts, xp_mod)
    return xp_mod.where(SD_neg, neg, pos)



@njit(inline='always')
def _ce_at(curve, x, rfm, rfM, qfm, qfM, Ts):
    """Conditional entropy of the given ES curve at overlap ``x``.

    Identical algebra to the CE branches inlined in both kernels. It is a
    SEPARATE function rather than a refactor of those branches on purpose: the
    default (apex) code path must stay byte-for-byte what it was, so the
    existing inline CE computation is left untouched and this helper is used
    only by the re-anchored branch, which needs CE at a SECOND point (x_ind)
    that the apex path never evaluates.
    """
    if curve == 0:
        return _safe_wbe(rfm, x, Ts) + _safe_wbe(rfM, qfm - x, Ts)
    elif curve == 1:
        return _safe_wbe(rfm, x, Ts) + _safe_wbe(rfM, rfM - qfM + x, Ts)
    elif curve == 2:
        return _safe_wbe(rfm, qfm - x, Ts) + _safe_wbe(rfM, x, Ts)
    else:
        return _safe_wbe(rfm, rfm - qfM + x, Ts) + _safe_wbe(rfM, rfM - x, Ts)


@njit(inline='always')
def _min_e_at(curve, SD, rfm, rfM, qfm, qfM, Ts):
    """Published ``min_E`` branch for the given curve and sort direction.

    Same 8 branches as the kernels, extracted so the re-anchored path can ask
    for the branch selected by the RE-ANCHORED ``SD`` (which flips at x_ind, not
    at the apex) without disturbing the apex path's own inline copy.

    This is claimed to equal ``_ce_at`` evaluated at the SD-selected domain
    endpoint -- max_overlap for SD=+1, min_overlap for SD=-1 -- on all four
    curves and both signs; the attained deviation is reported under key
    ``min_e_is_ce_at_endpoint``. That is what makes the traversal reading of SW
    legitimate if it holds: the
    "relevant minimum" is a point ON the curve, so the entropy distance to it
    is a path length in the same sense TV(x_obs) is.
    """
    if curve == 0:
        if SD < 0:
            return _safe_wbe(rfM, qfm, Ts)
        return _safe_wbe(rfM, qfm - rfm, Ts)
    elif curve == 1:
        if SD < 0:
            return _safe_wbe(rfM, rfM - qfM, Ts)
        return _safe_wbe(rfM, rfM - qfM + rfm, Ts)
    elif curve == 2:
        if SD < 0:
            return _safe_wbe(rfM, rfM - qfM, Ts)
        return _safe_wbe(rfM, rfM - qfM + rfm, Ts)
    else:
        if SD < 0:
            return _safe_wbe(rfM, rfM - (qfM - rfm), Ts)
        return _safe_wbe(rfM, rfM - min(qfM, rfM), Ts)


@njit(inline='always')
def _tv_path(x_a, x_b, apex_x, ce_a, ce_b, ind_E):
    """Total variation of CE along the curve between ``x_a`` and ``x_b``.

    CE is unimodal on each ES curve with its single interior maximum at the
    apex, where ``CE(apex) == ind_E`` analytically (the attained relative
    deviation is reported under key ``ce_at_apex_is_ind_E``). So the total
    variation is the plain difference
    when both points lie on the same flank, and the sum of the two climbs when
    the apex lies between them:

        |CE(x_a) - CE(x_b)|                            apex not between
        [ind_E - CE(x_a)] + [ind_E - CE(x_b)]          apex between

    This is the user's proposal verbatim: the entropy distance that has to be
    traversed to get from one overlap to the other, going over the peak when
    the peak is in the way.
    """
    if x_a <= x_b:
        lo = x_a
        hi = x_b
    else:
        lo = x_b
        hi = x_a
    if lo < apex_x and apex_x < hi:
        return (ind_E - ce_a) + (ind_E - ce_b)
    return abs(ce_a - ce_b)


@njit(inline='always')
def _curve_metrics(curve, x, x_ind, apex_x, ind_E,
                   rfm, rfM, qfm, qfM, Ts, min_overlap, max_overlap, eps_work):
    """`CE`, `SD`, `SW`, `SG` and `EPre` for one curve, in a single pass.

    This replaces three separate derivations of the same anchor geometry.
    `_reanchored_sorting` and `_epre` each independently computed `x_ref`,
    `ref_E`, `SD`, the endpoint, `min_E` and `ce_end`, and the calling kernel
    computed a third copy of `x_ref`/`SD`/`min_E` for its `CE` NaN guard --
    5 evaluations of `_ce_at` and 2 of `_min_e_at` per pair and curve where
    3 and 1 suffice. Those evaluations are the transcendental cost of the
    whole kernel, which is where the time was going.

    Every expression below is the one it replaces, in the same order, so the
    result is bit-identical. That is ASSERTED against the reference build,
    not assumed -- see the `performance` and `package_real_data` gates in
    `v3_verification.json`.

    Returns ``(CE, SD, SW, SG, EPre, flags)``.
    """
    flags = 0
    ## ---- the anchor geometry, derived ONCE ----------------------------
    x_ref = x_ind
    if x_ref < min_overlap:
        x_ref = min_overlap
        flags |= _ESFS2_FLAG_ANCHOR_CLAMPED
    elif x_ref > max_overlap:
        x_ref = max_overlap
        flags |= _ESFS2_FLAG_ANCHOR_CLAMPED
    if x < x_ref:
        SD = -1.0
        endpoint = min_overlap
    else:
        SD = 1.0
        endpoint = max_overlap
    min_E = _min_e_at(curve, SD, rfm, rfM, qfm, qfM, Ts)
    if math.isnan(min_E):
        min_E = 0.0
    CE = _ce_at(curve, x, rfm, rfM, qfm, qfM, Ts)
    if math.isnan(CE):
        CE = min_E
    ref_E = _ce_at(curve, x_ref, rfm, rfM, qfm, qfM, Ts)
    if math.isnan(ref_E):
        ref_E = ind_E
    ce_end = _ce_at(curve, endpoint, rfm, rfM, qfm, qfM, Ts)
    if math.isnan(ce_end):
        ce_end = min_E

    ## ---- SD / SW / SG --------------------------------------------------
    tv_end = _tv_path(x_ref, endpoint, apex_x, ref_E, ce_end, ind_E)
    tv_obs = _tv_path(x_ref, x, apex_x, ref_E, CE, ind_E)
    if endpoint < x_ref:
        _lo = endpoint
        _hi = x_ref
    else:
        _lo = x_ref
        _hi = endpoint
    apex_between = (_lo < apex_x) and (apex_x < _hi)
    if apex_between:
        D_den = 2.0 * ind_E - ref_E
    else:
        D_den = ref_E
    if D_den > 0.0:
        SW = tv_end / D_den
    else:
        SW = 0.0
    if tv_end > 0.0:
        SG = tv_obs / tv_end
    else:
        SG = 0.0
    if SW < 0.0:
        SW = 0.0
    elif SW > 1.0:
        SW = 1.0
    if SG < 0.0:
        SG = 0.0
    elif SG > 1.0:
        SG = 1.0

    ## ---- EPre ------------------------------------------------------------
    min_run = _epre_min_run(min_overlap, max_overlap, Ts, eps_work)
    ref_num = ref_E
    dx_edge = endpoint - x_ref
    if dx_edge < 0.0:
        dx_edge = -dx_edge
    if dx_edge > min_run and ref_num > 0.0:
        rate_ref = ref_num / dx_edge
        ref_ok = True
    else:
        rate_ref = math.nan
        ref_ok = False
    D_len = x - endpoint
    if D_len < 0.0:
        D_len = -D_len
    if ref_ok and D_len > min_run:
        D_EPre = (CE - ce_end) / D_len - rate_ref
    else:
        D_EPre = math.nan
    if curve == 0:
        if SD < 0:
            O_len = Ts - rfm - qfm + x
        else:
            O_len = qfm - x
    elif curve == 1:
        if SD < 0:
            O_len = qfm - rfm + x
        else:
            O_len = qfM - x
    elif curve == 2:
        if SD < 0:
            O_len = x
        else:
            O_len = rfM - x
    else:
        if SD < 0:
            O_len = x
        else:
            O_len = rfM - x
    if ref_ok and O_len > min_run:
        O_EPre = CE / O_len - rate_ref
    else:
        O_EPre = math.nan
    d_ok = not (math.isnan(D_EPre) or math.isinf(D_EPre))
    o_ok = not (math.isnan(O_EPre) or math.isinf(O_EPre))
    if d_ok and o_ok:
        EPre = max(D_EPre, O_EPre)
    elif d_ok:
        EPre = D_EPre
    elif o_ok:
        EPre = O_EPre
    elif ref_ok:
        # Both mismatch lengths vanished while the reference rate is well defined:
        # a PERFECT SORT with no residual overhang (D = 0 and O = O_min = 0, which
        # requires RFm = QFm, hence SW = 1 and ESS = 1).
        #
        # EP is not merely undefined here -- it DIVERGES. With O(x) = eps and
        # CE(x) ~ -eps*log(eps) near the boundary, CE/O ~ -log(eps) -> +Inf, so the
        # limit is +Inf: maximal significance, which is what a perfect relationship
        # should report. (The divergence is only logarithmic, so no attainable eps
        # ever makes EP *look* large -- which is exactly why this must be caught from
        # the geometry, before the division, and never by testing the size of EP.)
        EPre = math.inf
    else:
        # ref_ok is False: the reference rate itself is undefined. A different
        # degeneracy, and genuinely not a number.
        EPre = math.nan
        flags |= _ESFS2_FLAG_EPRE_UNDEFINED
    return CE, SD, SW, SG, EPre, flags


def _tv_path_vec(x_a, x_b, apex_x, ce_a, ce_b, ind_E, xp_mod):
    """Elementwise TV path length -- twin of `_tv_path`."""
    lo = xp_mod.minimum(x_a, x_b)
    hi = xp_mod.maximum(x_a, x_b)
    between = (lo < apex_x) & (apex_x < hi)
    over = (ind_E - ce_a) + (ind_E - ce_b)
    direct = xp_mod.abs(ce_a - ce_b)
    return xp_mod.where(between, over, direct)


def _curve_metrics_vec(use_curve, x, x_ind, apex_x, CE, ind_E,
                       RFms, RFMs, QFms, QFMs, Ts, min_ov, max_ov, xp_mod,
                       eps_work):
    """`SD`, `SW`, `SG` and the two `EPre` legs for one curve, in one pass.

    The array-module twin of `_curve_metrics`, and it must agree with it
    elementwise. `_reanchored_sorting_vec` and `_epre_vec` each independently
    derived `x_ref`, `ref_E`, `SD`, the endpoint, `min_E` and `ce_end` -- and
    on this path each of those is a FULL ARRAY PASS through `_wbe_vec`, so the
    duplication cost 12 weighted-entropy passes per curve where 6 suffice.
    This matters more here than in the scalar kernel, because the MLX and
    CuPy backends take this branch: `USING_GPU` is False under MLX, so
    `arr_mod` is NumPy and the metric arithmetic runs here rather than in the
    numba kernel.

    Every expression below is the one it replaces, in the same order, so the
    result is bit-identical to the two functions it fuses -- asserted against
    a pre-fusion snapshot, not assumed.

    Returns ``(SD, SW, SG, D_EPre, O_EPre, clamped)``.
    """
    ## ---- the anchor geometry, derived ONCE ------------------------------
    x_ref_raw = x_ind
    x_ref = xp_mod.minimum(xp_mod.maximum(x_ref_raw, min_ov), max_ov)
    clamped = (x_ref_raw < min_ov) | (x_ref_raw > max_ov)
    ref_E = _ce_at_vec(use_curve, x_ref, RFms, RFMs, QFms, QFMs, Ts, xp_mod)
    ref_E = xp_mod.where(xp_mod.isnan(ref_E), ind_E, ref_E)
    SD_neg = x < x_ref
    SD = xp_mod.where(SD_neg, -1.0, 1.0)
    endpoint = xp_mod.where(SD_neg, min_ov, max_ov)
    min_E = _min_e_at_vec(use_curve, SD_neg, RFms, RFMs, QFms, QFMs, Ts, xp_mod)
    min_E = xp_mod.where(xp_mod.isnan(min_E), 0.0, min_E)
    ce_end = _ce_at_vec(use_curve, endpoint, RFms, RFMs, QFms, QFMs, Ts, xp_mod)
    ce_end = xp_mod.where(xp_mod.isnan(ce_end), min_E, ce_end)

    ## ---- SW / SG ---------------------------------------------------------
    tv_end = _tv_path_vec(x_ref, endpoint, apex_x, ref_E, ce_end, ind_E, xp_mod)
    tv_obs = _tv_path_vec(x_ref, x, apex_x, ref_E, CE, ind_E, xp_mod)
    _lo = xp_mod.minimum(x_ref, endpoint)
    _hi = xp_mod.maximum(x_ref, endpoint)
    apex_between = (_lo < apex_x) & (apex_x < _hi)
    D_over = 2.0 * ind_E - ref_E
    D_den = xp_mod.where(apex_between, D_over, ref_E)
    d_den_ok = D_den > 0.0
    SW = xp_mod.where(d_den_ok,
                      tv_end / xp_mod.where(d_den_ok, D_den, 1.0), 0.0)
    e_ok = tv_end > 0.0
    SG = xp_mod.where(e_ok, tv_obs / xp_mod.where(e_ok, tv_end, 1.0), 0.0)

    ## ---- the EPre legs ----------------------------------------------------
    min_run = xp_mod.maximum(
        _EPRE_MIN_RUN_FRAC * xp_mod.maximum(max_ov - min_ov, 0.0),
        _EPRE_ULP_MULT * eps_work * xp_mod.sqrt(Ts)
        * xp_mod.maximum(max_ov, xp_mod.maximum(max_ov - min_ov, 0.0)))
    ref_num = ref_E
    dx_edge = xp_mod.abs(endpoint - x_ref)
    ref_ok = (dx_edge > min_run) & (ref_num > 0.0)
    rate_ref = xp_mod.where(
        ref_ok, ref_num / xp_mod.where(ref_ok, dx_edge, 1.0), xp_mod.nan)
    D_len = xp_mod.abs(x - endpoint)
    d_ok = ref_ok & (D_len > min_run)
    D_EPre = xp_mod.where(
        d_ok, (CE - ce_end) / xp_mod.where(d_ok, D_len, 1.0) - rate_ref,
        xp_mod.nan)
    if use_curve == 0:
        O_len = xp_mod.where(SD_neg, Ts - RFms - QFms + x, QFms - x)
    elif use_curve == 1:
        O_len = xp_mod.where(SD_neg, QFms - RFms + x, QFMs - x)
    else:
        O_len = xp_mod.where(SD_neg, x, RFMs - x)
    o_ok = ref_ok & (O_len > min_run)
    O_EPre = xp_mod.where(
        o_ok, CE / xp_mod.where(o_ok, O_len, 1.0) - rate_ref, xp_mod.nan)
    # PERFECT SORT: both mismatch lengths vanish while the reference rate is well
    # defined. EP diverges to +Inf there (see the scalar twin for the limit), so
    # emit +Inf rather than leaving both legs NaN. It is carried on the D leg
    # because `nanmaximum` merges the two and now preserves +Inf.
    perfect = ref_ok & ~(D_len > min_run) & ~(O_len > min_run)
    D_EPre = xp_mod.where(perfect, xp_mod.inf, D_EPre)
    return (SD, xp_mod.clip(SW, 0.0, 1.0), xp_mod.clip(SG, 0.0, 1.0),
            D_EPre, O_EPre, clamped)



@njit(parallel=True, cache=True)
def _calc_ess_numba(RFms, QFms, RFMs, QFMs, max_ent_options,
                    sample_cardinality, overlaps, inverse_overlaps,
                    case_idxs, case_patterns, overlap_lookup,
                    null_mean, eps_work):
    """Numba-parallel ESS computation fusing ESE1-4, metrics, and curve selection.

    Replaces calc_ESSs_vec + common_ES_metrics_batched + post-processing in a
    single parallel loop. All internal arithmetic uses float64 for precision.

    Returns
    -------
    ESSs, EPs, SWs, SGs : ndarray, shape (n_feats, n_comps), dtype float64
    """
    n_feats = RFms.shape[0]
    n_comps = RFms.shape[1]
    Ts = float(sample_cardinality)

    out_ESSs = np.full((n_feats, n_comps), np.nan, dtype=np.float64)
    out_EPs = np.full((n_feats, n_comps), np.nan, dtype=np.float64)
    out_SWs = np.full((n_feats, n_comps), np.nan, dtype=np.float64)
    out_SGs = np.full((n_feats, n_comps), np.nan, dtype=np.float64)

    for idx in prange(n_feats * n_comps):
        i = idx // n_comps
        j = idx % n_comps
        cidx = case_idxs[i, j]

        # Pre-compute values invariant across curves
        rfm = float(RFms[i, j])
        qfm = float(QFms[i, j])
        rfM = float(RFMs[i, j])
        qfM = float(QFMs[i, j])
        ind_E = -_safe_plogp(qfm / Ts) - _safe_plogp(qfM / Ts)

        best_abs_ess = -1.0
        best_ess = np.nan
        best_ep = np.nan
        best_sw = np.nan
        best_sg = np.nan

        for curve in range(4):
            cp = case_patterns[cidx, curve]
            if cp == 0:
                continue

            ## which overlap statistic this curve reads -- the same index
            ## selects the matching independence point from `null_mean`
            ol_src = overlap_lookup[cidx, curve]
            if ol_src == 0:
                x = float(overlaps[i, j])
            else:
                x = float(inverse_overlaps[i, j])

            ## the apex is still needed, as a LANDMARK: `_tv_path` routes over
            ## it when it lies between the two overlaps, and the SW
            ## denominator uses `2*ind_E - ref_E` on that branch.
            apex_x = float(max_ent_options[curve, i, j])
            ## THE ANCHOR. v2 used `apex_x` here; v3 uses the independence
            ## point, a different point on the same curve whenever the
            ## features are not binary.
            x_ind = float(null_mean[ol_src, i, j])

            ## --- Overlap bounds (unchanged from v2) ---
            if curve == 0:
                min_overlap = 0.0
                max_overlap = rfm
            elif curve == 1:
                min_overlap = 0.0
                max_overlap = min(rfm, qfM)
            elif curve == 2:
                min_overlap = rfM - qfM
                max_overlap = min(qfm, rfM)
            else:
                min_overlap = qfM - rfm
                max_overlap = min(qfM, rfM)

            ## One pass: the anchor geometry is derived once and shared by
            ## the sorting factors and the rate criterion, instead of three
            ## separate derivations of it. See `_curve_metrics`.
            CE, SD, SW, SG, EP, _flags = _curve_metrics(
                curve, x, x_ind, apex_x, ind_E,
                rfm, rfM, qfm, qfM, Ts, min_overlap, max_overlap, eps_work)
            ESS = SW * SG * SD * float(cp)

            ## --- Select best curve by max |ESS| (rule unchanged) ---
            abs_ess = abs(ESS)
            if not math.isnan(abs_ess) and abs_ess > best_abs_ess:
                best_abs_ess = abs_ess
                best_ess = ESS
                best_ep = EP
                best_sw = SW
                best_sg = SG

        out_ESSs[i, j] = best_ess
        out_EPs[i, j] = best_ep
        out_SWs[i, j] = best_sw
        out_SGs[i, j] = best_sg

    return out_ESSs, out_EPs, out_SWs, out_SGs


def _build_case_tables(ff_cardinality, sample_cardinality, feature_sums, FF_QF_vs_RF):
    """Build case_idxs, case_patterns, and overlap_lookup tables for ESS computation."""
    ff_is_min = (ff_cardinality < (sample_cardinality / 2))[:, None]
    sf_is_min = (feature_sums < (sample_cardinality / 2))[None, :]
    case_patterns = np.array([
        [0, -1, 0, 1],
        [0, 0, -1, 1],
        [-1, 0, 1, 0],
        [-1, 1, 0, 0],
        [0, 1, 0, -1],
        [0, 0, 1, -1],
        [1, 0, -1, 0],
        [1, -1, 0, 0],
    ], dtype=np.int8)
    case_idxs = (
        (ff_is_min.astype(int) << 2) + (sf_is_min.astype(int) << 1) + FF_QF_vs_RF.astype(int)
    ).astype(np.int8)
    row_map = np.stack(
        [np.argmax(case_patterns, axis=1), np.argmin(case_patterns, axis=1)],
        axis=1,
    ).astype(np.int8)
    overlap_lookup = np.full((8, 4), -1, dtype=np.int8)
    np.put_along_axis(overlap_lookup, row_map, [0, 1], axis=1)
    return case_idxs, case_patterns, overlap_lookup


@njit(parallel=True, cache=True)
def _fused_overlap_ess_numba(
    ff_data, ff_indices, ff_indptr,
    gs_data, gs_indices, gs_indptr,
    n_fixed_features, n_features,
    RFms, QFms, RFMs, QFMs, max_ent_options,
    sample_cardinality,
    case_idxs, case_patterns, overlap_lookup,
    null_mean, eps_work,
):
    """Fused overlap + ESS kernel: two-pointer merge and ESS in a single pass.

    Eliminates intermediate overlap arrays entirely. Overlap scalars stay in
    registers and are immediately consumed by the ESS computation.

    Returns
    -------
    ESSs, EPs, SWs, SGs : ndarray, shape (n_fixed_features, n_features), dtype float64
    """
    n_feats = n_fixed_features
    n_comps = n_features
    Ts = float(sample_cardinality)

    out_ESSs = np.full((n_feats, n_comps), np.nan, dtype=np.float64)
    out_EPs = np.full((n_feats, n_comps), np.nan, dtype=np.float64)
    out_SWs = np.full((n_feats, n_comps), np.nan, dtype=np.float64)
    out_SGs = np.full((n_feats, n_comps), np.nan, dtype=np.float64)

    for idx in prange(n_feats * n_comps):
        i = idx // n_comps
        j = idx % n_comps

        # ===== Two-pointer merge (overlap + inverse_overlap) =====
        ff_start = ff_indptr[i]
        ff_end = ff_indptr[i + 1]
        gs_start = gs_indptr[j]
        gs_end = gs_indptr[j + 1]

        overlap_sum = 0.0
        inverse_overlap_sum = 0.0
        ff_ptr = ff_start
        gs_ptr = gs_start

        while ff_ptr < ff_end and gs_ptr < gs_end:
            ff_row = ff_indices[ff_ptr]
            gs_row = gs_indices[gs_ptr]
            if ff_row == gs_row:
                ff_val = float(ff_data[ff_ptr])
                gs_val = float(gs_data[gs_ptr])
                overlap_sum += min(ff_val, gs_val)
                inverse_overlap_sum += min(1.0 - ff_val, gs_val)
                ff_ptr += 1
                gs_ptr += 1
            elif ff_row < gs_row:
                ff_ptr += 1
            else:
                inverse_overlap_sum += float(gs_data[gs_ptr])
                gs_ptr += 1
        while gs_ptr < gs_end:
            inverse_overlap_sum += float(gs_data[gs_ptr])
            gs_ptr += 1

        # ===== ESS computation using register-local overlap scalars =====
        cidx = case_idxs[i, j]

        # Pre-compute values invariant across curves
        rfm = float(RFms[i, j])
        qfm = float(QFms[i, j])
        rfM = float(RFMs[i, j])
        qfM = float(QFMs[i, j])
        ind_E = -_safe_plogp(qfm / Ts) - _safe_plogp(qfM / Ts)

        best_abs_ess = -1.0
        best_ess = np.nan
        best_ep = np.nan
        best_sw = np.nan
        best_sg = np.nan

        for curve in range(4):
            cp = case_patterns[cidx, curve]
            if cp == 0:
                continue

            ol_src = overlap_lookup[cidx, curve]
            if ol_src == 0:
                x = overlap_sum
            else:
                x = inverse_overlap_sum

            ## the apex remains, as a LANDMARK for the traversal path
            apex_x = float(max_ent_options[curve, i, j])
            ## THE ANCHOR: the independence point, not the apex
            x_ind = float(null_mean[ol_src, i, j])

            ## --- Overlap bounds (unchanged from v2) ---
            if curve == 0:
                min_overlap = 0.0
                max_overlap = rfm
            elif curve == 1:
                min_overlap = 0.0
                max_overlap = min(rfm, qfM)
            elif curve == 2:
                min_overlap = rfM - qfM
                max_overlap = min(qfm, rfM)
            else:
                min_overlap = qfM - rfm
                max_overlap = min(qfM, rfM)

            ## One pass: the anchor geometry is derived once and shared by
            ## the sorting factors and the rate criterion, instead of three
            ## separate derivations of it. See `_curve_metrics`.
            CE, SD, SW, SG, EP, _flags = _curve_metrics(
                curve, x, x_ind, apex_x, ind_E,
                rfm, rfM, qfm, qfM, Ts, min_overlap, max_overlap, eps_work)
            ESS = SW * SG * SD * float(cp)

            abs_ess = abs(ESS)
            if not math.isnan(abs_ess) and abs_ess > best_abs_ess:
                best_abs_ess = abs_ess
                best_ess = ESS
                best_ep = EP
                best_sw = SW
                best_sg = SG

        out_ESSs[i, j] = best_ess
        out_EPs[i, j] = best_ep
        out_SWs[i, j] = best_sw
        out_SGs[i, j] = best_sg

    return out_ESSs, out_EPs, out_SWs, out_SGs


def calc_ESSs_chunked(
    RFms,
    QFms,
    RFMs,
    QFMs,
    max_ent_options,
    sample_cardinality,
    overlaps,
    inverse_overlaps,
    case_idxs,
    case_patterns,
    overlap_lookup,
    null_mean_stack,
    xp_mod: Optional[ModuleType] = None,
    chunksize: Optional[int] = None,
):
    if xp_mod is None:
        xp_mod = xp
    # If no chunksize is provided, process all at once
    if chunksize is None:
        all_ESSs, all_D_EPs, all_O_EPs, all_SWs, all_SGs = calc_ESSs_vec(
            RFms,
            QFms,
            RFMs,
            QFMs,
            max_ent_options,
            sample_cardinality,
            overlaps,
            inverse_overlaps,
            case_idxs,
            case_patterns,
            overlap_lookup,
            null_mean_stack,
            xp_mod=xp_mod,
        )
        return all_ESSs, all_D_EPs, all_O_EPs, all_SWs, all_SGs
    # Otherwise, process in chunks
    n_feats = RFms.shape[0]
    n_comps = RFms.shape[1]
    final_ESSs = xp_mod.zeros((n_feats, n_comps), dtype=backend.dtype)
    final_D_EPs = xp_mod.zeros((n_feats, n_comps), dtype=backend.dtype)
    final_O_EPs = xp_mod.zeros((n_feats, n_comps), dtype=backend.dtype)
    final_SWs = xp_mod.zeros((n_feats, n_comps), dtype=backend.dtype)
    final_SGs = xp_mod.zeros((n_feats, n_comps), dtype=backend.dtype)

    for start_idx in tqdm(range(0, n_feats, chunksize), desc="ESS Chunks"):
        end_idx = min(start_idx + chunksize, n_feats)
        (
            chunk_ESSs,
            chunk_D_EPs,
            chunk_O_EPs,
            chunk_SWs,
            chunk_SGs,
        ) = calc_ESSs_vec(
            RFms[start_idx:end_idx],
            QFms[start_idx:end_idx],
            RFMs[start_idx:end_idx],
            QFMs[start_idx:end_idx],
            max_ent_options[:, start_idx:end_idx],
            sample_cardinality,
            overlaps[start_idx:end_idx],
            inverse_overlaps[start_idx:end_idx],
            case_idxs[start_idx:end_idx],
            case_patterns,
            overlap_lookup,
            null_mean_stack[:, start_idx:end_idx],
            xp_mod=xp_mod,
        )
        final_ESSs[start_idx:end_idx] = chunk_ESSs
        final_D_EPs[start_idx:end_idx] = chunk_D_EPs
        final_O_EPs[start_idx:end_idx] = chunk_O_EPs
        final_SWs[start_idx:end_idx] = chunk_SWs
        final_SGs[start_idx:end_idx] = chunk_SGs
    return final_ESSs, final_D_EPs, final_O_EPs, final_SWs, final_SGs

def calc_ESSs_vec(
    RFms,
    QFms,
    RFMs,
    QFMs,
    max_ent_options,
    sample_cardinality,
    overlaps,
    inverse_overlaps,
    case_idxs,
    case_patterns,
    overlap_lookup,
    null_mean_stack,
    xp_mod
):
    # When using numpy (CPU mode), ensure all input arrays are numpy arrays
    # This handles the case where arrays were created with CuPy before switching to CPU
    if xp_mod is np:
        RFms = np.asarray(_ensure_numpy(RFms))
        QFms = np.asarray(_ensure_numpy(QFms))
        RFMs = np.asarray(_ensure_numpy(RFMs))
        QFMs = np.asarray(_ensure_numpy(QFMs))
        max_ent_options = np.asarray(_ensure_numpy(max_ent_options))
        overlaps = np.asarray(_ensure_numpy(overlaps))
        inverse_overlaps = np.asarray(_ensure_numpy(inverse_overlaps))
        case_idxs = np.asarray(_ensure_numpy(case_idxs))
        case_patterns = np.asarray(_ensure_numpy(case_patterns))
        overlap_lookup = np.asarray(_ensure_numpy(overlap_lookup))

    n_feats = RFms.shape[0]
    n_comps = RFms.shape[1]
    # Create output arrays, with NaNs for easier later masking/maximum selection
    # NOTE: Using float32 to save memory, should be sufficient precision
    # NOTE: If needed, we can cut the first dim and iteratively store the max
    all_ESSs = xp_mod.full((4, n_feats, n_comps), xp_mod.nan, dtype=backend.dtype)
    all_D_EPs = xp_mod.full((4, n_feats, n_comps), xp_mod.nan, dtype=backend.dtype)
    all_O_EPs = xp_mod.full((4, n_feats, n_comps), xp_mod.nan, dtype=backend.dtype)
    all_SGs = xp_mod.full((4, n_feats, n_comps), xp_mod.nan, dtype=backend.dtype)
    all_SWs = xp_mod.full((4, n_feats, n_comps), xp_mod.nan, dtype=backend.dtype)

    for use_curve in range(4):
        curve_mask = case_patterns[case_idxs, use_curve] != 0
        # Skip this curve if nothing to calculate
        if not xp_mod.any(curve_mask):
            continue
        overlap_source = overlap_lookup[case_idxs, use_curve]
        ## TIER 3: the curve chain needs float64, but under `upcast=True`
        ## `overlaps` ALREADY is float64 and `.astype` copied a full plane for
        ## nothing -- four times per chunk. `copy=False` widens when the input
        ## is float32 (the default config, where the copy is real work) and is
        ## free when it is not. Same values either way.
        curve_overlaps = xp_mod.where(
            overlap_source == 0, overlaps, inverse_overlaps
        ).astype(xp_mod.float64, copy=False)
        ## the apex, kept as a LANDMARK for the traversal path
        max_ent_x = max_ent_options[use_curve]
        min_overlap, max_overlap = get_overlap_bounds_vec(
            use_curve, RFms=RFms, RFMs=RFMs, QFms=QFms, QFMs=QFMs, xp_mod=xp_mod
        )
        ## THE ANCHOR. v2 tipped the sort direction at `max_ent_x`; v3 tips it
        ## at the independence point, clamped into this curve's own overlap
        ## range. `overlap_source` picked the direct/inverse statistic above,
        ## and the same index picks the matching moment.
        # null_mean_stack is float64 on every path (es_null.null_mean_stack returns
        # float64; backend_cuda allocates float64), so `where` already yields
        # float64 and the old .astype here was a full-array copy for nothing.
        x_ind = xp_mod.where(overlap_source == 0,
                             null_mean_stack[0], null_mean_stack[1])
        # `x_ref`, the SD masks and `SDs` used to be derived here. Their ONLY
        # consumer was `min_E` inside `ESE*_batched`, which has been removed (see
        # the note there for why its `CE` fallback is unreachable). They were a
        # stale parallel derivation in any case: `_curve_metrics_vec` recomputes
        # `x_ref` and the sort direction itself, in float64, from `x_ind`,
        # `min_ov` and `max_ov` -- whereas these were at `backend.dtype`.
        # `D` and `O` used to be derived here as well. They were dead: `O` was never
        # read at all, and `D` only fed `O`. `_curve_metrics_vec` derives its own
        # `D_len` / `O_len` in float64 from `x_ind`, `min_ov` and `max_ov` -- these
        # were a stale parallel derivation at `backend.dtype`. Removing them drops two
        # full-array `where` passes per curve per chunk. The docstring of
        # `common_ES_metrics_batched` already said they were no longer passed in.
        if use_curve == 0:
            CE, ind_E = ESE1_batched(
                curve_overlaps,
                RFms,
                RFMs,
                QFms,
                QFMs,
                sample_cardinality,
                max_overlap,
                curve_mask,
                xp_mod,
            )
        elif use_curve == 1:
            CE, ind_E = ESE2_batched(
                curve_overlaps, RFms, RFMs, QFms, QFMs, sample_cardinality, curve_mask, xp_mod
            )
        elif use_curve == 2:
            CE, ind_E = ESE3_batched(
                curve_overlaps,
                RFms,
                RFMs,
                QFms,
                QFMs,
                sample_cardinality,
                min_overlap,
                curve_mask,
                xp_mod,
            )
        elif use_curve == 3:
            CE, ind_E = ESE4_batched(
                curve_overlaps,
                RFms,
                RFMs,
                QFms,
                QFMs,
                sample_cardinality,
                min_overlap,
                max_overlap,
                curve_mask,
                xp_mod,
            )
        all_ESSs, all_SWs, all_SGs, all_D_EPs, all_O_EPs = common_ES_metrics_batched(
            all_ESSs,
            all_SWs,
            all_SGs,
            all_D_EPs,
            all_O_EPs,
            ind_E,
            CE,
            curve_overlaps,
            x_ind,
            max_ent_x,
            RFms,
            RFMs,
            QFms,
            QFMs,
            sample_cardinality,
            min_overlap,
            max_overlap,
            case_patterns,
            case_idxs,
            use_curve,
            curve_mask,
            xp_mod,
        )
    # For each feature pair, accept the orientation with the maximum ESS as it is the least likely to have occurred by chance.
    max_ESS_idxs = xp_mod.nanargmax(xp_mod.absolute(all_ESSs), axis=0)
    # Gather results using advanced indexing
    feature_idx = xp_mod.arange(n_feats)[:, None]
    comparison_idx = xp_mod.arange(n_comps)[None, :]
    return (
        all_ESSs[max_ESS_idxs, feature_idx, comparison_idx],
        all_D_EPs[max_ESS_idxs, feature_idx, comparison_idx],
        all_O_EPs[max_ESS_idxs, feature_idx, comparison_idx],
        all_SWs[max_ESS_idxs, feature_idx, comparison_idx],
        all_SGs[max_ESS_idxs, feature_idx, comparison_idx],
    )

# ===========================================================================
# TIER 4 -- UPPER-TRIANGLE SELF KERNEL
# ===========================================================================
# A Self comparison computes ESS(i, j) for every ordered pair, but the ES
# score is symmetric: `ensure_symmetric` then collapses the two halves with
# `nanmaximum`. Computing only j >= i and mirroring halves the pair count.
#
# NOT BIT-IDENTICAL, and this is the only change in the optimisation series
# that is not. `ESS(i, j)` and `ESS(j, i)` are computed by different routes
# (`inverse_overlap` is genuinely direction-dependent: sum min(1-a, b) one way,
# sum min(1-b, a) the other), so they can differ in the last bits and the
# mirror keeps whichever half was computed instead of the larger. Measured on
# a CPU float64 run: ESS halves agree to 3.4e-13 on dense continuous data and
# 1.2e-15 on sparse, with ZERO one-sided NaN, so the choice is immaterial.
#
# CPU ONLY, DELIBERATELY. Under MLX the same measurement gives 3.3e-3 on
# sparse data, 1.3e-2 on dense, and 2,291 pairs per 719,400 where EP is NaN in
# one orientation and finite in the other -- significance calls that depend on
# which way round the pair is asked. That is an MLX float32 accumulator defect
# (see backend_mlx.get_overlaps_kernel), not a triangle defect, but until it is
# fixed the mirror would silently keep the wrong half, so MLX takes the
# rectangular path. CUDA is excluded because it gets no benefit either way.


@njit(inline='always')
def _row_start(i, a):
    """Flat offset of local row `i` inside the chunk's trapezoid."""
    return i * a - (i * (i - 1)) // 2

@njit(inline='always')
def _tri_decode_row(idx, a):
    """Largest i with _row_start(i, a) <= idx.  Closed form + integer fix-up."""
    b = 2.0 * a + 1.0
    disc = b * b - 8.0 * float(idx)
    if disc < 0.0:
        disc = 0.0
    i = int((b - math.sqrt(disc)) * 0.5)
    if i < 0:
        i = 0
    if i > a - 1:
        i = a - 1
    while i > 0 and _row_start(i, a) > idx:
        i -= 1
    while i + 1 <= a - 1 and _row_start(i + 1, a) <= idx:
        i += 1
    return i

@njit(parallel=True, cache=True)
def _fused_tri_ess_numba(
    ff_data, ff_indices, ff_indptr,
    gs_data, gs_indices, gs_indptr,
    col0, m, a, seg_bounds,
    RFms, QFms, RFMs, QFMs, max_ent_options,
    sample_cardinality,
    case_idxs, case_patterns, overlap_lookup,
    null_mean, eps_work,
    out_ESSs, out_EPs, out_SWs, out_SGs,
):
    """Upper-triangle fused overlap + ESS kernel for one row-chunk.

    The chunk owns global rows [col0, col0 + m).  Local row i is global gene
    col0 + i and is column i of the `ff_*` CSC arrays.  Local column jj is
    global gene col0 + jj and is column col0 + jj of the `gs_*` CSC arrays.
    Only pairs with jj >= i are visited.

    All the per-pair metric arrays (`RFms` ... `null_mean`, `case_idxs`) are
    the chunk's block RESTRICTED TO COLUMNS [col0, n), i.e. shape (m, a) --
    columns below col0 are never touched, which is what lets the null block be
    built on half the gene range.

    Writes into `out_*` of shape (m, a); entries with jj < i are left as the
    caller initialised them and are repaired by `assemble_chunk`.
    """
    Ts = float(sample_cardinality)
    n_seg = seg_bounds.shape[0] - 1

    for s in prange(n_seg):
        lo = seg_bounds[s]
        hi = seg_bounds[s + 1]
        if lo >= hi:
            continue
        # decode ONCE per segment, then walk
        i = _tri_decode_row(lo, a)
        jj = int(lo - _row_start(i, a)) + i

        ff_start = ff_indptr[i]
        ff_end = ff_indptr[i + 1]

        for _ in range(hi - lo):
            if jj >= a:
                i += 1
                jj = i
                ff_start = ff_indptr[i]
                ff_end = ff_indptr[i + 1]

            j = col0 + jj
            gs_start = gs_indptr[j]
            gs_end = gs_indptr[j + 1]

            # ===== Two-pointer merge (overlap + inverse_overlap) =====
            overlap_sum = 0.0
            inverse_overlap_sum = 0.0
            ff_ptr = ff_start
            gs_ptr = gs_start

            while ff_ptr < ff_end and gs_ptr < gs_end:
                ff_row = ff_indices[ff_ptr]
                gs_row = gs_indices[gs_ptr]
                if ff_row == gs_row:
                    ff_val = float(ff_data[ff_ptr])
                    gs_val = float(gs_data[gs_ptr])
                    overlap_sum += min(ff_val, gs_val)
                    inverse_overlap_sum += min(1.0 - ff_val, gs_val)
                    ff_ptr += 1
                    gs_ptr += 1
                elif ff_row < gs_row:
                    ff_ptr += 1
                else:
                    inverse_overlap_sum += float(gs_data[gs_ptr])
                    gs_ptr += 1
            while gs_ptr < gs_end:
                inverse_overlap_sum += float(gs_data[gs_ptr])
                gs_ptr += 1

            # ===== ESS computation (identical to the rectangular kernel) =====
            cidx = case_idxs[i, jj]
            rfm = float(RFms[i, jj])
            qfm = float(QFms[i, jj])
            rfM = float(RFMs[i, jj])
            qfM = float(QFMs[i, jj])
            ind_E = -_safe_plogp(qfm / Ts) - _safe_plogp(qfM / Ts)

            best_abs_ess = -1.0
            best_ess = np.nan
            best_ep = np.nan
            best_sw = np.nan
            best_sg = np.nan

            for curve in range(4):
                cp = case_patterns[cidx, curve]
                if cp == 0:
                    continue
                ol_src = overlap_lookup[cidx, curve]
                if ol_src == 0:
                    x = overlap_sum
                else:
                    x = inverse_overlap_sum
                apex_x = float(max_ent_options[curve, i, jj])
                x_ind = float(null_mean[ol_src, i, jj])
                if curve == 0:
                    min_overlap = 0.0
                    max_overlap = rfm
                elif curve == 1:
                    min_overlap = 0.0
                    max_overlap = min(rfm, qfM)
                elif curve == 2:
                    min_overlap = rfM - qfM
                    max_overlap = min(qfm, rfM)
                else:
                    min_overlap = qfM - rfm
                    max_overlap = min(qfM, rfM)
                CE, SD, SW, SG, EP, _flags = _curve_metrics(
                    curve, x, x_ind, apex_x, ind_E,
                    rfm, rfM, qfm, qfM, Ts, min_overlap, max_overlap, eps_work)
                ESS = SW * SG * SD * float(cp)
                abs_ess = abs(ESS)
                if not math.isnan(abs_ess) and abs_ess > best_abs_ess:
                    best_abs_ess = abs_ess
                    best_ess = ESS
                    best_ep = EP
                    best_sw = SW
                    best_sg = SG

            out_ESSs[i, jj] = best_ess
            out_EPs[i, jj] = best_ep
            out_SWs[i, jj] = best_sw
            out_SGs[i, jj] = best_sg

            jj += 1

def build_segments(nnz, r0, m, n, n_seg, chain_cost=400.0):
    """Split the chunk's trapezoid into `n_seg` equal-estimated-cost segments.

    `nnz` is the per-gene non-zero count of the full matrix (length n).
    Returns an int64 array of length n_seg + 1, non-decreasing, bounds[0] = 0,
    bounds[-1] = W.  Purely a scheduling hint: results do not depend on it.
    """
    a = n - r0
    assert 0 <= m <= a
    W = m * a - (m * (m - 1)) // 2
    bounds = np.zeros(n_seg + 1, dtype=np.int64)
    bounds[n_seg] = W
    if m == 0 or W == 0 or n_seg <= 1:
        return bounds

    col = np.asarray(nnz[r0:n], dtype=np.float64)          # length a
    # suffix_nnz[i] = sum of col[i:]  (the j-side cost of local row i)
    suffix = np.zeros(a + 1, dtype=np.float64)
    suffix[:a] = np.cumsum(col[::-1])[::-1]
    i_arr = np.arange(m, dtype=np.int64)
    lens = (a - i_arr).astype(np.float64)
    row_cost = lens * (chain_cost + np.asarray(nnz[r0:r0 + m], dtype=np.float64))
    row_cost = row_cost + suffix[:m]
    cum = np.concatenate(([0.0], np.cumsum(row_cost)))
    total = cum[-1]
    row_flat = i_arr * a - (i_arr * (i_arr - 1)) // 2       # _row_start per row

    if total <= 0.0:
        for t in range(1, n_seg):
            bounds[t] = (W * t) // n_seg
    else:
        for t in range(1, n_seg):
            target = total * (t / n_seg)
            b = int(np.searchsorted(cum, target, side='right')) - 1
            if b < 0:
                b = 0
            if b > m - 1:
                b = m - 1
            rc = row_cost[b]
            frac = 0.0 if rc <= 0.0 else (target - cum[b]) / rc
            if frac < 0.0:
                frac = 0.0
            if frac > 1.0:
                frac = 1.0
            off = int(frac * lens[b])
            if off > int(lens[b]):
                off = int(lens[b])
            bounds[t] = row_flat[b] + off
    np.maximum.accumulate(bounds, out=bounds)
    np.clip(bounds, 0, W, out=bounds)
    bounds[n_seg] = W
    np.maximum.accumulate(bounds, out=bounds)
    return bounds

def _triangle_chunk_bounds(n, n_chunks):
    """Row boundaries splitting the Self triangle into equal-AREA chunks.

    The triangle chunk starting at row r spans columns [r, n), so uniform row
    chunks do very unequal work: the first covers n columns and the last only
    its own width. Measured at 1600 genes in 20 uniform chunks, the first chunk
    took 28.8x as long as the last while the cost per column stayed flat
    (0.0204-0.0286 ms) -- the imbalance is purely geometric.

    This does NOT make the run faster: total work is n^2/2 whatever the
    boundaries, and `build_segments` already balances each chunk's trapezoid
    across threads. It makes every chunk take the SAME wall time, so progress
    arrives at a steady rhythm rather than accelerating, and it halves the peak
    block allocation (n^2/K -> n^2/2K, i.e. 443 MB -> 221 MB at 16,633 genes
    in float64) because the widest chunk sets the peak.

    Note it cannot make a GENE-counting bar linear. Later genes really are
    cheaper, so genes/second rises through the run under any chunking; only a
    work-denominated bar is linear, and that reads in pairs rather than genes.

    Area from row a to row b is sum_{r=a}^{b-1} (n - r), so the boundary with
    k/K of the area behind it is r_k = n(1 - sqrt(1 - k/K)). Rounding can
    collide on small inputs, so boundaries are forced strictly increasing and
    the tail trimmed rather than allowed to overrun.
    """
    n = int(n)
    if n <= 0:
        return [0]
    n_chunks = max(1, min(int(n_chunks), n))
    bounds = [0]
    for k in range(1, n_chunks):
        r = int(round(n * (1.0 - math.sqrt(max(0.0, 1.0 - k / n_chunks)))))
        r = max(r, bounds[-1] + 1)
        r = min(r, n - (n_chunks - k))
        if r <= bounds[-1]:
            continue
        bounds.append(r)
    if bounds[-1] != n:
        bounds.append(n)
    return bounds


def _array_module(arr):
    """NumPy or CuPy, whichever `arr` belongs to.

    The triangle path assembles chunks into the results planes, which live on
    the device under CUDA and on the host everywhere else. Picking the module
    from the destination keeps one assembly routine for both.
    """
    if USING_GPU:
        try:
            if isinstance(arr, xp.ndarray):
                return xp
        except Exception:
            pass
    return np


def assemble_chunk(out, blk, r0, r1, n):
    """Scatter one chunk's staging block into the full (n, n) output, in place.

    `blk` has shape (m, n - r0); blk[i, jj] is the value for the pair
    (r0 + i, r0 + jj) and is valid for jj >= i.

      1. rows [r0, r1), columns [r0, n)         <- blk           (direct)
      2. lower triangle of the diagonal block   <- its transpose (repair)
      3. rows [r1, n),  columns [r0, r1)        <- blk[:, m:].T  (mirror)

    Columns [0, r0) of rows [r0, r1) are NOT touched: earlier chunks wrote
    them as their own step 3.
    """
    m = r1 - r0
    if m <= 0:
        return
    xpm = _array_module(out)
    out[r0:r1, r0:n] = blk

    ## DIAGONAL REPAIR. The obvious spelling is
    ##     il = np.tril_indices(m, -1); D[il] = D.T[il]
    ## which builds two int64 index arrays of m(m-1)/2 entries and then
    ## fancy-indexes `D.T` into a copy of the same length. That is fine at a
    ## normal chunk size but degenerates when one chunk spans the whole matrix
    ## (chunksize >= n): at m = 13514 it is ~2.2 GB per metric, four metrics.
    ##
    ## A row loop avoids every temporary, but costs m-1 separate writes, which
    ## on a GPU is m-1 kernel launches per chunk. The mask below is the form
    ## that is cheap in both places: one m x m boolean (bounded by the CHUNK,
    ## never n) and a handful of vectorised ops, in whichever array module
    ## `out` belongs to.
    d = blk[:, :m]
    rows = xpm.arange(m).reshape(m, 1)
    cols = xpm.arange(m).reshape(1, m)
    keep_upper = cols >= rows
    out[r0:r1, r0:r0 + m] = xpm.where(keep_upper, d, d.T)
    if r1 < n:
        out[r1:n, r0:r1] = blk[:, m:].T


def calc_es_metrics_triangle(row_start, row_end, sample_cardinality,
                             feature_sums, minority_states, n_seg=None):
    """One chunk of the Self upper triangle: rows [row_start, row_end) x
    columns [row_start, n), pairs with column >= row only.

    Returns four ``(m, n - row_start)`` float64 blocks. Cells below the
    diagonal are left NaN and are filled by `assemble_chunk`, which also
    mirrors the block into the rows beneath.

    Every per-pair input is an elementwise function of the two genes, so
    restricting the column set is exactly slicing the full-width computation
    -- the values a pair receives do not depend on which other columns are
    present. That is what makes the half-width block legitimate rather than an
    approximation.
    """
    n = global_scaled_matrix.shape[1]
    m = row_end - row_start
    a = n - row_start

    ff = global_scaled_matrix[:, row_start:row_end]
    ff = ff.tocsc() if spsparse.issparse(ff) else spsparse.csc_matrix(ff)
    ff.sort_indices()

    ff_card = _exact_column_sums(ff)
    ff_ms = ff_card.copy()
    idxs = ff_ms >= (sample_cardinality / 2)
    if idxs.any():
        ff_ms[idxs] = sample_cardinality - ff_ms[idxs]

    ms_cols = np.asarray(_ensure_numpy(minority_states))[row_start:]
    fs_cols = np.asarray(_ensure_numpy(feature_sums))[row_start:]

    FF_QF_vs_RF = ff_ms[:, None] > ms_cols[None, :]
    RFms = np.where(~FF_QF_vs_RF, ff_ms[:, None], ms_cols[None, :])
    QFms = np.where(FF_QF_vs_RF, ff_ms[:, None], ms_cols[None, :])
    RFMs = sample_cardinality - RFms
    QFMs = sample_cardinality - QFms
    max_ent_options = np.array([
        (RFms * QFms) / (RFms + RFMs),
        (QFMs * RFms) / (RFms + RFMs),
        (RFMs * QFms) / (RFms + RFMs),
        (RFMs * QFMs) / (RFms + RFMs),
    ])
    case_idxs, case_patterns, overlap_lookup = _build_case_tables(
        ff_card, sample_cardinality, fs_cols, FF_QF_vs_RF)

    null_mean_stack = _null_block(
        global_scaled_matrix, secondary_features,
        np.arange(row_start, row_end, dtype=np.int64),
        xp_mod=np, col_start=row_start)

    target_dtype = np.float64 if backend.dtype == np.float64 else np.float32
    nnz_per_gene = np.diff(np.asarray(global_scaled_matrix.indptr, dtype=np.int64))
    if n_seg is None:
        n_seg = max(1, get_num_threads())
    seg = build_segments(nnz_per_gene, row_start, m, n, n_seg)

    ## NaN, not zeros: a cell the kernel fails to reach then stays NaN and the
    ## coverage check in the gate sees it. Zero-filling would make a missed
    ## pair read as ESS = 0.0, a perfectly plausible value.
    blk = [np.full((m, a), np.nan, dtype=np.float64) for _ in range(4)]
    _fused_tri_ess_numba(
        np.ascontiguousarray(ff.data, dtype=target_dtype),
        np.ascontiguousarray(ff.indices, dtype=np.int32),
        np.ascontiguousarray(ff.indptr, dtype=np.int32),
        np.ascontiguousarray(global_scaled_matrix.data, dtype=target_dtype),
        np.ascontiguousarray(global_scaled_matrix.indices, dtype=np.int32),
        np.ascontiguousarray(global_scaled_matrix.indptr, dtype=np.int64),
        row_start, m, a, seg,
        RFms, QFms, RFMs, QFMs, max_ent_options,
        sample_cardinality,
        case_idxs, case_patterns, overlap_lookup,
        np.ascontiguousarray(_ensure_numpy(null_mean_stack), dtype=np.float64),
        _EPS_FLOAT64,
        blk[0], blk[1], blk[2], blk[3])
    return blk


def get_overlap_bounds_vec(use_curve, RFms, RFMs, QFms, QFMs, xp_mod):
    # Return the min and max overlap values for the given curve
    if use_curve == 0:
        return xp_mod.zeros_like(RFms), RFms
    elif use_curve == 1:
        return xp_mod.zeros_like(RFms), xp_mod.minimum(RFms, QFMs)
    elif use_curve == 2:
        return RFMs - QFMs, xp_mod.minimum(QFms, RFMs)
    elif use_curve == 3:
        return QFMs - RFms, xp_mod.minimum(QFMs, RFMs)
    else:
        raise ValueError(f"Invalid use_curve value: {use_curve}")


def common_ES_metrics_batched(
    all_ESSs,
    all_SWs,
    all_SGs,
    all_D_EPs,
    all_O_EPs,
    ind_E,
    CE,
    x,
    x_ind,
    apex_x,
    RFms,
    RFMs,
    QFms,
    QFMs,
    Ts,
    min_ov,
    max_ov,
    case_patterns,
    curve_case_idxs,
    use_curve,
    curve_mask,
    xp_mod,
):
    """SW, SG, ESS and the two EP legs, anchored on the independence point.

    The array-module twin of the per-curve block in `_fused_overlap_ess_numba`,
    and it must agree with it elementwise -- that agreement is the gate, not an
    assumption.

    v2 computed these directly from the apex:
        SW = (ind_E - min_E) / ind_E
        SG = (ind_E - CE) / (ind_E - min_E)
        EP legs referenced to ind_ent = ind_E / |edge - apex|
    v3 replaces all three with the traversal-distance forms measured from
    `x_ind`. On BINARY features x_ind == apex and these reduce to the v2
    expressions above.

    `D`, `O`, `min_E` and the SD masks are no longer passed in: each is derived
    inside `_reanchored_sorting_vec` / `_epre_vec` from the settled sort
    direction, so there is one definition of each rather than two.
    """
    # These six are ALREADY float64 and the casts were six full-array copies per
    # curve (24 per chunk) for nothing. The marginals descend from
    # `_exact_column_sums`, which always returns float64 by design and says so in
    # its docstring; `RFMs`/`QFMs` are `sample_cardinality - RFms`; and
    # `min_ov`/`max_ov` come from `get_overlap_bounds_vec`, which only does
    # `zeros_like` / `minimum` / subtraction on those same float64 arrays.
    # Kept as cheap no-op guards only where the input may legitimately be a
    # python scalar rather than an array.
    f64 = xp_mod.float64
    rfm, rfM, qfm, qfM = RFms, RFMs, QFms, QFMs
    lo = min_ov
    hi = max_ov

    ## One pass: the anchor geometry is derived once and shared by the
    ## sorting factors and the rate criterion. See `_curve_metrics_vec`.
    SD_r, SW_r, SG_r, D_EP, O_EP, _clamped = _curve_metrics_vec(
        use_curve, x, x_ind, apex_x, CE, ind_E,
        rfm, rfM, qfm, qfM, float(Ts), lo, hi, xp_mod, _working_eps())
    ## TIER 3: `where(mask, new, old)` builds a whole new plane and throws the
    ## old one away; `copyto(..., where=)` writes the selected cells straight
    ## into the plane that is already there. Same cells, same values -- the
    ## float64 -> backend.dtype narrowing still happens exactly once, by the
    ## same round-to-nearest, so this is bit-identical.
    ##
    ## It matters more than it looks under the DEFAULT float32 config. `SW_r`,
    ## `D_EP` and the ESS product are float64, `all_*` are float32, and
    ## `xp_mod.where` PROMOTES: each of these five lines was allocating a
    ## full-size *float64* temporary and then narrowing it on assignment. Five
    ## per curve, four curves = 20 per chunk, each n_feats x n_comps x 8 B.
    ## The explicit `.astype(backend.dtype)` on SW_r/SG_r added two more.
    xp_mod.copyto(all_SWs[use_curve], SW_r, where=curve_mask)
    xp_mod.copyto(all_SGs[use_curve], SG_r, where=curve_mask)
    xp_mod.copyto(
        all_ESSs[use_curve],
        SW_r * SG_r * SD_r * case_patterns[curve_case_idxs, use_curve],
        where=curve_mask)
    xp_mod.copyto(all_D_EPs[use_curve], D_EP, where=curve_mask)
    xp_mod.copyto(all_O_EPs[use_curve], O_EP, where=curve_mask)
    return all_ESSs, all_SWs, all_SGs, all_D_EPs, all_O_EPs


def ESE1_batched(x, RFm, RFM, QFm, QFM, Ts, max_overlap, mask, xp_mod):
    """
    Batched version of ESE1 that processes all features simultaneously.
    All inputs are 2D arrays of shape (n_features, n_comparisons).
    """
    # Calculate G1_E and G2_E (fully vectorized)
    G1_E = (RFm / Ts) * (
        (((x) / RFm) * (-xp_mod.log((x) / RFm)))
        + (((RFm - x) / RFm) * (-xp_mod.log((RFm - x) / RFm)))
    )
    G2_E = (RFM / Ts) * (
        (((QFm - x) / RFM) * (-xp_mod.log((QFm - x) / RFM)))
        + (((RFM - QFm + x) / RFM) * (-xp_mod.log((RFM - QFm + x) / RFM)))
    )

    CE = xp_mod.where(xp_mod.isnan(G1_E), 0, G1_E) + xp_mod.where(xp_mod.isnan(G2_E), 0, G2_E)
    ind_E = (QFm / Ts) * (-xp_mod.log((QFm / Ts))) + (QFM / Ts) * (-xp_mod.log((QFM / Ts)))

    # NOTE: `min_E` used to be derived here, selected by `SD`, and used for a single
    # fallback `CE = where(isnan(CE), min_E, CE)`. Both are gone.
    #
    # The fallback is unreachable: `CE` is built as
    # `where(isnan(G1_E), 0, G1_E) + where(isnan(G2_E), 0, G2_E)`, so each addend is
    # NaN-free by construction and the sum can only be NaN via `(+inf) + (-inf)`.
    # A non-NaN infinite addend would need an infinite `p` with a finite non-zero
    # prefactor, which the `(RF/Ts) * (p*-log p + q*-log q)` form cannot produce --
    # as `RFm -> 0` the prefactor drives the product to `0*inf = NaN`, which the
    # guard already catches. Measured on real colon data over 1,280,000 cells:
    # 0 infinite addends and 0 NaN `CE`, i.e. the fallback never fired.
    #
    # `_curve_metrics_vec` computes its own `min_E` via `_min_e_at_vec` for the
    # quantities that actually need one, so nothing downstream lost anything.
    # Removing it also makes `SD` unused here, which in turn kills `x_ref`,
    # `SD_1_mask`, `SD1_mask` and `SDs` in `calc_ESSs_vec`. Measured at ~42% of the
    # array work in this layer.

    # Apply mask and NaN out invalid calcs
    CE = xp_mod.where(mask, CE, xp_mod.nan)
    ind_E = xp_mod.where(mask, ind_E, xp_mod.nan)

    return CE, ind_E


def ESE2_batched(x, RFm, RFM, QFm, QFM, Ts, mask, xp_mod):
    """
    Batched version of ESE2 that processes all features simultaneously.
    All inputs are 2D arrays of shape (n_features, n_comparisons).
    """
    # Calculate G1_E and G2_E (fully vectorized)
    G1_E = (RFm / Ts) * (
        (-(((RFm - x) / RFm) * xp_mod.log((RFm - x) / RFm)) - (((x) / RFm) * xp_mod.log((x) / RFm)))
    )
    G2_E = (RFM / Ts) * (
        (
            -(((RFM - QFM + x) / RFM) * xp_mod.log((RFM - QFM + x) / RFM))
            - (((QFM - x) / RFM) * xp_mod.log((QFM - x) / RFM))
        )
    )

    CE = xp_mod.where(xp_mod.isnan(G1_E), 0, G1_E) + xp_mod.where(xp_mod.isnan(G2_E), 0, G2_E)
    ind_E = (QFm / Ts) * (-xp_mod.log((QFm / Ts))) + (QFM / Ts) * (-xp_mod.log((QFM / Ts)))

    # NOTE: `min_E` used to be derived here, selected by `SD`, and used for a single
    # fallback `CE = where(isnan(CE), min_E, CE)`. Both are gone.
    #
    # The fallback is unreachable: `CE` is built as
    # `where(isnan(G1_E), 0, G1_E) + where(isnan(G2_E), 0, G2_E)`, so each addend is
    # NaN-free by construction and the sum can only be NaN via `(+inf) + (-inf)`.
    # A non-NaN infinite addend would need an infinite `p` with a finite non-zero
    # prefactor, which the `(RF/Ts) * (p*-log p + q*-log q)` form cannot produce --
    # as `RFm -> 0` the prefactor drives the product to `0*inf = NaN`, which the
    # guard already catches. Measured on real colon data over 1,280,000 cells:
    # 0 infinite addends and 0 NaN `CE`, i.e. the fallback never fired.
    #
    # `_curve_metrics_vec` computes its own `min_E` via `_min_e_at_vec` for the
    # quantities that actually need one, so nothing downstream lost anything.
    # Removing it also makes `SD` unused here, which in turn kills `x_ref`,
    # `SD_1_mask`, `SD1_mask` and `SDs` in `calc_ESSs_vec`. Measured at ~42% of the
    # array work in this layer.

    # Apply mask and NaN out invalid calcs
    CE = xp_mod.where(mask, CE, xp_mod.nan)
    ind_E = xp_mod.where(mask, ind_E, xp_mod.nan)

    return CE, ind_E


def ESE3_batched(x, RFm, RFM, QFm, QFM, Ts, min_overlap, mask, xp_mod):
    """
    Batched version of ESE3 that processes all features simultaneously.
    All inputs are 2D arrays of shape (n_features, n_comparisons).
    """
    # Calculate G1_E and G2_E (fully vectorized)
    G1_E = (RFm / Ts) * (
        (
            -(((QFm - x) / RFm) * xp_mod.log((QFm - x) / RFm))
            - (((RFm - QFm + x) / RFm) * xp_mod.log((RFm - QFm + x) / RFm))
        )
    )
    G2_E = (RFM / Ts) * (
        (-(((x) / RFM) * xp_mod.log((x) / RFM)) - (((RFM - x) / RFM) * xp_mod.log((RFM - x) / RFM)))
    )

    CE = xp_mod.where(xp_mod.isnan(G1_E), 0, G1_E) + xp_mod.where(xp_mod.isnan(G2_E), 0, G2_E)
    ind_E = (QFm / Ts) * (-xp_mod.log((QFm / Ts))) + (QFM / Ts) * (-xp_mod.log((QFM / Ts)))

    # NOTE: `min_E` used to be derived here, selected by `SD`, and used for a single
    # fallback `CE = where(isnan(CE), min_E, CE)`. Both are gone.
    #
    # The fallback is unreachable: `CE` is built as
    # `where(isnan(G1_E), 0, G1_E) + where(isnan(G2_E), 0, G2_E)`, so each addend is
    # NaN-free by construction and the sum can only be NaN via `(+inf) + (-inf)`.
    # A non-NaN infinite addend would need an infinite `p` with a finite non-zero
    # prefactor, which the `(RF/Ts) * (p*-log p + q*-log q)` form cannot produce --
    # as `RFm -> 0` the prefactor drives the product to `0*inf = NaN`, which the
    # guard already catches. Measured on real colon data over 1,280,000 cells:
    # 0 infinite addends and 0 NaN `CE`, i.e. the fallback never fired.
    #
    # `_curve_metrics_vec` computes its own `min_E` via `_min_e_at_vec` for the
    # quantities that actually need one, so nothing downstream lost anything.
    # Removing it also makes `SD` unused here, which in turn kills `x_ref`,
    # `SD_1_mask`, `SD1_mask` and `SDs` in `calc_ESSs_vec`. Measured at ~42% of the
    # array work in this layer.

    # Apply mask and NaN out invalid calcs
    CE = xp_mod.where(mask, CE, xp_mod.nan)
    ind_E = xp_mod.where(mask, ind_E, xp_mod.nan)

    return CE, ind_E


def ESE4_batched(x, RFm, RFM, QFm, QFM, Ts, min_overlap, max_overlap, mask, xp_mod):
    """
    Batched version of ESE4 that processes all features simultaneously.
    All inputs are 2D arrays of shape (n_features, n_comparisons).
    """
    # Calculate G1_E and G2_E (fully vectorized)
    G1_E = (RFm / Ts) * (
        (
            -(((RFm - QFM + x) / RFm) * xp_mod.log((RFm - QFM + x) / RFm))
            - (((QFM - x) / RFm) * xp_mod.log((QFM - x) / RFm))
        )
    )
    G2_E = (RFM / Ts) * (
        (-(((RFM - x) / RFM) * xp_mod.log((RFM - x) / RFM)) - (((x) / RFM) * xp_mod.log((x) / RFM)))
    )

    CE = xp_mod.where(xp_mod.isnan(G1_E), 0, G1_E) + xp_mod.where(xp_mod.isnan(G2_E), 0, G2_E)
    ind_E = (QFm / Ts) * (-xp_mod.log((QFm / Ts))) + (QFM / Ts) * (-xp_mod.log((QFM / Ts)))

    # NOTE: `min_E` used to be derived here, selected by `SD`, and used for a single
    # fallback `CE = where(isnan(CE), min_E, CE)`. Both are gone.
    #
    # The fallback is unreachable: `CE` is built as
    # `where(isnan(G1_E), 0, G1_E) + where(isnan(G2_E), 0, G2_E)`, so each addend is
    # NaN-free by construction and the sum can only be NaN via `(+inf) + (-inf)`.
    # A non-NaN infinite addend would need an infinite `p` with a finite non-zero
    # prefactor, which the `(RF/Ts) * (p*-log p + q*-log q)` form cannot produce --
    # as `RFm -> 0` the prefactor drives the product to `0*inf = NaN`, which the
    # guard already catches. Measured on real colon data over 1,280,000 cells:
    # 0 infinite addends and 0 NaN `CE`, i.e. the fallback never fired.
    #
    # `_curve_metrics_vec` computes its own `min_E` via `_min_e_at_vec` for the
    # quantities that actually need one, so nothing downstream lost anything.
    # Removing it also makes `SD` unused here, which in turn kills `x_ref`,
    # `SD_1_mask`, `SD1_mask` and `SDs` in `calc_ESSs_vec`. Measured at ~42% of the
    # array work in this layer.

    # Apply mask and NaN out invalid calcs
    CE = xp_mod.where(mask, CE, xp_mod.nan)
    ind_E = xp_mod.where(mask, ind_E, xp_mod.nan)

    return CE, ind_E


##### Combinatorial cluster marker gene identification functions #####

## For any dataset, we may cluster the samples into groups. We may then be interested in which features best describe different groupings
# of the data. However, we may not know what resolution of the data best describes the patterns we are interested in. This ambuguity may
# be remedied by looking at every combination of clusters for an intentionally overclustered dataset. However, searching every combination
# of clusters quickly becomes computationally intractible.  To overcome this challange, we introduce a combinatorial clustering algorithm
# that turns the the combinatorial problem into a linear one, which can be tractably solved in mamy practical scenarios.


def ES_CCF(adata, secondary_features_label, use_cores: int = -1, chunksize: Optional[int] = None):
    """
    This function takes an anndata object containing an attribute relating to a set of secondary_features and a attributes containing
    the ESS and SG Entropy Sorting metrics calculated pairwise for each feature secondary_features against each feature of the
    variables contained in the anndata object using the parallel_calc_es_matrices function. For combinatorial cluster marker
    gene identification, secondary_features is created using the intentionally over-clustered samples labels of the samples in
    adata and converting them into a 2D-array through one hot encoding. This function will then identify which combination of
    one-hotted clusters maximises the correlation with the expression profile of each gene and hence identifies where in the data
    a gene may be considered a marker gene without providing any prior knowledge. The fucntion then attaches the optimum cluster
    combination and it's correspoinding ESS for each feature to the anndata object, using secondary_features_label as an identifier.
    """
    ###
    ess_label = f"{secondary_features_label}_ESSs"
    if ess_label not in adata.varm.keys():
        raise ValueError(
            f"ESSs for {secondary_features_label} not found in adata.varm. Please run parallel_calc_es_matrices first."
        )
    sg_label = f"{secondary_features_label}_SGs"
    if sg_label not in adata.varm.keys():
        raise ValueError(
            f"SGs for {secondary_features_label} not found in adata.varm. Please run parallel_calc_es_matrices first."
        )
    ## Create the global global_scaled_matrix array for faster parallel computing calculations
    global global_scaled_matrix
    global_scaled_matrix = _convert_sparse_array(adata.layers["Scaled_Counts"], to_scipy=True)
    ### Extract the secondary_features object from adata
    secondary_features = adata.obsm[secondary_features_label]
    # Ensure sparse csc matrix — force CPU since ES_CCF pipeline is CPU-only
    secondary_features = _convert_sparse_array(secondary_features, to_scipy=True)
    ### Extract the secondary_features ESSs from adata (use numpy for ES_CCF)
    all_ESSs = np.asarray(adata.varm[secondary_features_label + "_ESSs"])
    initial_max_ESSs = np.max(all_ESSs, axis=1)
    max_ESSs = initial_max_ESSs.copy()
    ### Extract the secondary_features SGs from adata
    all_SGs = np.asarray(adata.varm[secondary_features_label + "_SGs"]).copy()
    all_SGs[all_ESSs < 0] = (
        all_SGs[all_ESSs < 0] * -1
    )  # For ordering we need to include the SG sort directions which we can extract from the ESSs
    ### For each feature in adata, sort the SGs of the secondary_features from highest to lowest. This is the main step that allows
    # use to turn the intractible combinatorial problem into a tractable linear problem.
    sorted_SGs_idxs = np.argsort(all_SGs)[:, ::-1]
    ### Parallel warpper function
    max_ESSs, max_EPs, top_score_columns_combinations, top_score_secondary_features = (
        parallel_identify_max_ESSs(secondary_features, sorted_SGs_idxs, use_cores=use_cores, chunksize=chunksize)
    )
    # Compile results (use numpy for ES_CCF)
    combinatorial_label_info = np.column_stack(
        [np.asarray(max_ESSs), np.asarray(max_EPs)]
    )
    ### This frame keeps its own copy of var_names, so on pandas >= 3 it carries the
    # nullable string dtype even after obs and var have been put back to object, and the
    # .h5ad write then fails here rather than on var. Built as object from the start.
    combinatorial_label_info = pd.DataFrame(
        combinatorial_label_info,
        index=pd.Index(np.asarray(adata.var_names, dtype=object), dtype=object),
        columns=["Max_ESSs", "EPs"],
    )  # ,"top_score_columns_combinations"])
    ### Save Max_Combinatorial cluster information and scores
    adata.varm[secondary_features_label + "_Max_Combinatorial_ESSs"] = combinatorial_label_info
    print(
        "Max combinatorial ESSs for given sample labels has been saved as 'adata.varm['"
        + secondary_features_label
        + "_Max_Combinatorial_ESSs"
        + "']'"
    )
    ### Save the new features/clusters that maximise the ESS scores of each feature in adata
    adata.obsm[secondary_features_label + "_Max_ESS_Features"] = _convert_sparse_array(
        top_score_secondary_features.astype("f"), to_scipy=True
    )
    print(
        "The features/clusters relating to each max_ESS have been saved in 'adata.obsm['"
        + secondary_features_label
        + "_Max_ESS_Features"
        + "']'"
    )
    return adata


def parallel_identify_max_ESSs(secondary_features, sorted_SGs_idxs, use_cores=-1, chunksize: Optional[int] = None,):
    """
    Parallelised version of identify_max_ESSs function
    """
    #
    feature_inds = np.arange(sorted_SGs_idxs.shape[0])
    # Get number of cores to use (ES_CCF always uses CPU, so force CPU message)
    use_cores = get_num_cores(use_cores, force_cpu_message=True)
    ## Perform calculations
    print("Calculating ESS and EP matricies.")
    with np.errstate(divide="ignore", invalid="ignore"):
        # Always use vectorized path with Numba parallelization (efficient for all backends)
        # Process genes in chunks with progress bar (default: 20 chunks = 5% increments)
        n_genes = len(feature_inds)
        gene_chunk_size = chunksize if chunksize is not None else max(1, (n_genes + 19) // 20)

        all_ESSs_chunks = []
        all_EPs_chunks = []

        with tqdm(total=n_genes, desc="Finding max ESSs", unit="genes") as pbar:
            for chunk_start in range(0, n_genes, gene_chunk_size):
                chunk_end = min(chunk_start + gene_chunk_size, n_genes)
                chunk_gene_inds = feature_inds[chunk_start:chunk_end]
                chunk_sorted_SGs = sorted_SGs_idxs[chunk_start:chunk_end]

                chunk_ESSs, chunk_EPs = identify_max_ESSs_vec(
                    chunk_gene_inds,
                    secondary_features,
                    chunk_sorted_SGs,
                    chunksize=None,
                )
                all_ESSs_chunks.append(chunk_ESSs)
                all_EPs_chunks.append(chunk_EPs)
                pbar.update(chunk_end - chunk_start)

        # Concatenate results
        all_ESSs = np.concatenate(all_ESSs_chunks, axis=0)
        all_EPs = np.concatenate(all_EPs_chunks, axis=0)
        # Convert to list of results for compatibility with downstream code
        results = [(all_ESSs[i], all_EPs[i]) for i in range(len(feature_inds))]
    ## Extract results for each feature in adata
    max_ESSs = np.zeros(len(results), dtype=np.float32)
    max_EPs = np.zeros(len(results), dtype=np.float32)
    top_score_columns_combinations = [[]] * len(results)
    # First pass: extract max ESS/EP and column combinations (fast, no matrix ops)
    for i in range(len(results)):
        ESSs = results[i][0]
        EPs = results[i][1]
        max_ESS_idx = np.argmax(ESSs)
        max_ESSs[i] = ESSs[max_ESS_idx]
        max_EPs[i] = EPs[max_ESS_idx]
        top_score_columns_combinations[i] = sorted_SGs_idxs[i, :][
            np.arange(0, max_ESS_idx + 1)
        ].tolist()
    # Second pass: build sparse output matrix in batches to limit memory
    # This avoids OOM crashes by creating sparse sub-matrices and stacking them
    n_samples = secondary_features.shape[0]
    n_genes = len(results)
    batch_size = 1000  # Process 1000 genes at a time
    sparse_batches = []
    for batch_start in tqdm(range(0, n_genes, batch_size), desc="Building output matrix", unit="batch"):
        batch_end = min(batch_start + batch_size, n_genes)
        # Build sparse matrix for this batch
        row_indices = []
        col_indices = []
        data_values = []
        for i in range(batch_start, batch_end):
            cols = top_score_columns_combinations[i]
            if len(cols) > 0:
                gene_sum = np.asarray(secondary_features[:, cols].sum(axis=1)).flatten()
                nonzero_rows = np.nonzero(gene_sum)[0]
                row_indices.extend(nonzero_rows)
                col_indices.extend([i - batch_start] * len(nonzero_rows))  # Local column index
                data_values.extend(gene_sum[nonzero_rows])
        # Create sparse matrix for this batch
        batch_matrix = spsparse.csc_matrix(
            (data_values, (row_indices, col_indices)),
            shape=(n_samples, batch_end - batch_start),
            dtype=np.float32
        )
        sparse_batches.append(batch_matrix)
    # Horizontally stack all batches
    top_score_secondary_features = spsparse.hstack(sparse_batches, format='csc')
    ## Return results
    return (
        max_ESSs,
        max_EPs,
        top_score_columns_combinations,
        top_score_secondary_features,
    )


def identify_max_ESSs_get_overlap_info(
    fixed_feature,
    fixed_feature_cardinality,
    sample_cardinality,
    feature_sums,
    FF_QF_vs_RF,
    secondary_features,
):
    """
    This function is an adapted version of get_overlap_info where the 1D fixed feature is a variable/column from adata which is being
    compared against a set of secondary features (instead of the reverse scenario in get_overlap_info). This was done because secondary_features
    has to be newly generated in the identify_max_ESSs function for each variable/column in adata.

    For any pair of features the ES mathematical framework has a set of logical rules regarding how the ES metrics
    should be calcualted. These logical rules dictate which of the two features is the reference feature (RF) or query feature
    (QF) and which of the 4 Entropy Sort Equations (ESE 1-4) should be used (Add reference to supplemental figure of
    new manuscript when ready).
    """
    ## Set up an array to track which of ESE equations 1-4 the recorded observed overlap relates to (row), and if it is
    # native correlation (1) or flipped anti-correlation (-1). Row 1 = mm, row 2 = Mm, row 3 = mM, row 4 = MM.
    all_use_cases = np.zeros((4, feature_sums.shape[0]))
    ## Set up an array to track the observed overlaps between the FF and the secondary features.
    all_overlaps_options = np.zeros((4, feature_sums.shape[0]))
    ## Set up a list to track the used inds/features for each ESE
    all_used_inds = [[]] * 4
    #
    nonzero_inds = np.where(fixed_feature != 0)[0]
    sub_secondary_features = secondary_features[nonzero_inds, :]
    B = spsparse.csc_matrix(
        (
            fixed_feature[nonzero_inds].T[0][sub_secondary_features.indices],
            sub_secondary_features.indices,
            sub_secondary_features.indptr,
        )
    )
    overlaps = np.asarray(sub_secondary_features.minimum(B).sum(axis=0)).ravel()
    #
    inverse_fixed_feature = np.max(fixed_feature) - fixed_feature
    nonzero_inds = np.where(inverse_fixed_feature != 0)[0]
    sub_secondary_features = secondary_features[nonzero_inds, :]
    B = spsparse.csc_matrix(
        (
            inverse_fixed_feature[nonzero_inds].T[0][sub_secondary_features.indices],
            sub_secondary_features.indices,
            sub_secondary_features.indptr,
        )
    )
    inverse_overlaps = np.asarray(sub_secondary_features.minimum(B).sum(axis=0)).ravel()
    ## If FF is observed in it's minority state, use the following 4 steps to caclulate overlaps with every other feature
    if fixed_feature_cardinality < (sample_cardinality / 2):
        #######
        ## FF and other feature are minority states & FF is QF
        calc_idxs = np.where((feature_sums < (sample_cardinality / 2)) & (FF_QF_vs_RF == 1))[0]
        ## Track which features are observed as mm (row 1), and which are mM when the secondary feature is flipped (row 3)
        all_use_cases[:, calc_idxs] = np.array([1, -1, 0, 0]).reshape(4, 1)
        ## Calcualte the overlaps as the sum of minimums between samples, using global_scaled_matrix for natural observations
        # and Global_Scaled_Matrix_Inverse for inverse observations.
        all_overlaps_options[0, calc_idxs] = overlaps[calc_idxs]  # Overlaps_mm
        all_used_inds[0] = np.append(all_used_inds[0], calc_idxs)
        all_overlaps_options[1, calc_idxs] = inverse_overlaps[calc_idxs]  # Overlaps_Mm
        all_used_inds[1] = np.append(all_used_inds[1], calc_idxs)
        #######
        ## FF and other feature are minority states & FF is RF
        calc_idxs = np.where((feature_sums < (sample_cardinality / 2)) & (FF_QF_vs_RF == 0))[0]
        ## Track which features are observed as mm (row 1), and which are Mm when the secondary feature is flipped (row 2)
        all_use_cases[:, calc_idxs] = np.array([1, 0, -1, 0]).reshape(4, 1)
        ## Calcualte the overlaps as the sum of minimums between samples, using global_scaled_matrix for natural observations
        # and Global_Scaled_Matrix_Inverse for inverse observations.
        all_overlaps_options[0, calc_idxs] = overlaps[calc_idxs]  # Overlaps_mm
        all_used_inds[0] = np.append(all_used_inds[0], calc_idxs)
        all_overlaps_options[2, calc_idxs] = inverse_overlaps[calc_idxs]  # Overlaps_mM
        all_used_inds[2] = np.append(all_used_inds[2], calc_idxs)
        #######
        ## FF is minority, other feature is majority & FF is QF
        calc_idxs = np.where((feature_sums >= (sample_cardinality / 2)) & (FF_QF_vs_RF == 1))[0]
        ## Track which features are observed as mM (row 4), and which are mm when the secondary feature is flipped (row 1)
        all_use_cases[:, calc_idxs] = np.array([0, 0, 1, -1]).reshape(4, 1)
        ## Calcualte the overlaps as the sum of minimums between samples, using global_scaled_matrix for natural observations
        # and Global_Scaled_Matrix_Inverse for inverse observations.
        all_overlaps_options[3, calc_idxs] = inverse_overlaps[calc_idxs]  # Overlaps_MM
        all_used_inds[3] = np.append(all_used_inds[3], calc_idxs)
        all_overlaps_options[2, calc_idxs] = overlaps[calc_idxs]  # Overlaps_mM
        all_used_inds[2] = np.append(all_used_inds[2], calc_idxs)
        #######
        ## FF is minority, other feature is majority & FF is RF
        calc_idxs = np.where((feature_sums >= (sample_cardinality / 2)) & (FF_QF_vs_RF == 0))[0]
        ## Track which features are observed as Mm (row 2), and which are mm when the secondary feature is flipped (row 1)
        all_use_cases[:, calc_idxs] = np.array([0, 1, 0, -1]).reshape(4, 1)
        ## Calcualte the overlaps as the sum of minimums between samples, using global_scaled_matrix for natural observations
        # and Global_Scaled_Matrix_Inverse for inverse observations.
        all_overlaps_options[3, calc_idxs] = inverse_overlaps[calc_idxs]  # Overlaps_MM
        all_used_inds[3] = np.append(all_used_inds[3], calc_idxs)
        all_overlaps_options[1, calc_idxs] = overlaps[calc_idxs]  # Overlaps_Mm
        all_used_inds[1] = np.append(all_used_inds[1], calc_idxs)
        #
    ## If FF is observed in it's majority state, use the following 4 steps to caclulate overlaps with every other feature
    if fixed_feature_cardinality >= (sample_cardinality / 2):
        #######
        ## FF is majority, other feature is minority & FF is QF
        calc_idxs = np.where((feature_sums < (sample_cardinality / 2)) & (FF_QF_vs_RF == 1))[0]
        ## Track which features are observed as Mm (row 2), and which are MM when the secondary feature is flipped (row 4)
        all_use_cases[:, calc_idxs] = np.array([-1, 1, 0, 0]).reshape(4, 1)
        ## Calcualte the overlaps as the sum of minimums between samples, using global_scaled_matrix for natural observations
        # and Global_Scaled_Matrix_Inverse for inverse observations.
        all_overlaps_options[1, calc_idxs] = overlaps[calc_idxs]  # Overlaps_Mm
        all_used_inds[1] = np.append(all_used_inds[1], calc_idxs)
        all_overlaps_options[0, calc_idxs] = inverse_overlaps[calc_idxs]  # Overlaps_mm
        all_used_inds[0] = np.append(all_used_inds[0], calc_idxs)
        #######
        ## FF is majority, other feature is minority & FF is RF
        calc_idxs = np.where((feature_sums < (sample_cardinality / 2)) & (FF_QF_vs_RF == 0))[0]
        ## Track which features are observed as mM (row 3), and which are MM when the secondary feature is flipped (row 4)
        all_use_cases[:, calc_idxs] = np.array([-1, 0, 1, 0]).reshape(4, 1)
        ## Calcualte the overlaps as the sum of minimums between samples, using global_scaled_matrix for natural observations
        # and Global_Scaled_Matrix_Inverse for inverse observations.
        all_overlaps_options[2, calc_idxs] = overlaps[calc_idxs]  # Overlaps_mM
        all_used_inds[2] = np.append(all_used_inds[2], calc_idxs)
        all_overlaps_options[0, calc_idxs] = inverse_overlaps[calc_idxs]  # Overlaps_mm
        all_used_inds[0] = np.append(all_used_inds[0], calc_idxs)
        #######
        ## FF is majority, other feature is majority & FF is QF
        calc_idxs = np.where((feature_sums >= (sample_cardinality / 2)) & (FF_QF_vs_RF == 1))[0]
        ## Track which features are observed as MM (row 4), and which are Mm when the secondary feature is flipped (row 2)
        all_use_cases[:, calc_idxs] = np.array([0, 0, -1, 1]).reshape(4, 1)
        ## Calcualte the overlaps as the sum of minimums between samples, using global_scaled_matrix for natural observations
        # and Global_Scaled_Matrix_Inverse for inverse observations.
        all_overlaps_options[2, calc_idxs] = inverse_overlaps[calc_idxs]  # Overlaps_mM
        all_used_inds[2] = np.append(all_used_inds[2], calc_idxs)
        all_overlaps_options[3, calc_idxs] = overlaps[calc_idxs]  # Overlaps_MM
        all_used_inds[3] = np.append(all_used_inds[3], calc_idxs)
        #######
        ## FF is majority, other feature is majority & FF is RF
        calc_idxs = np.where((feature_sums >= (sample_cardinality / 2)) & (FF_QF_vs_RF == 0))[0]
        ## Track which features are observed as MM (row 4), and which are mM when the secondary feature is flipped (row 3)
        all_use_cases[:, calc_idxs] = np.array([0, -1, 0, 1]).reshape(4, 1)
        ## Calcualte the overlaps as the sum of minimums between samples, using global_scaled_matrix for natural observations
        # and Global_Scaled_Matrix_Inverse for inverse observations.
        all_overlaps_options[1, calc_idxs] = inverse_overlaps[calc_idxs]  # Overlaps_Mm
        all_used_inds[1] = np.append(all_used_inds[1], calc_idxs)
        all_overlaps_options[3, calc_idxs] = overlaps[calc_idxs]  # Overlaps_MM
        all_used_inds[3] = np.append(all_used_inds[3], calc_idxs)
        #
    return all_use_cases, all_overlaps_options, all_used_inds


def identify_max_ESSs_vec(FF_inds, secondary_features, sorted_SGs_idxs, chunksize: Optional[int] = None):
    """
    Vectorized version of identify_max_ESSs that processes multiple fixed features at once.
    """
    sample_cardinality = global_scaled_matrix.shape[0]
    n_features = len(FF_inds)
    n_clusters = secondary_features.shape[1] - 1  # -1 because we delete the last cluster
    # Extract fixed features
    fixed_features = global_scaled_matrix[:, FF_inds]
    # Calculate fixed feature statistics
    fixed_features_cardinality = _exact_column_sums(fixed_features)
    fixed_feature_minority_states = fixed_features_cardinality.copy()
    idxs = fixed_features_cardinality >= (sample_cardinality / 2)
    if idxs.any():
        fixed_feature_minority_states[idxs] = sample_cardinality - fixed_features_cardinality[idxs]
    ## Get sort orders for all features (delete last cluster from each)
    all_sort_orders = np.zeros((n_features, n_clusters), dtype=np.int32)
    for i in range(n_features):
        all_sort_orders[i] = np.delete(sorted_SGs_idxs[i, :], -1)
    ## Calculate secondary feature sums and minority states for all features
    # Each feature has a unique sort order, so we need arrays for each
    all_SF_sums = np.zeros((n_features, n_clusters), dtype=backend.dtype)
    all_SF_minority_states = np.zeros((n_features, n_clusters), dtype=backend.dtype)
    all_FF_QF_vs_RF = np.zeros((n_features, n_clusters), dtype=bool)
    # Precompute cluster sizes once (O(n_clusters) instead of O(n_samples x n_clusters))
    cluster_sizes = _exact_column_sums(secondary_features)
    # Efficient computation: SF_sums = cumsum of reordered cluster sizes
    # This avoids creating dense (n_samples x n_clusters) arrays per feature
    for i in range(n_features):
        sort_order = all_sort_orders[i]
        # Cumsum of cluster sizes gives the same result as sum(cumsum(dense_matrix), axis=0)
        SF_sums = np.cumsum(cluster_sizes[sort_order])
        SF_minority_states = SF_sums.copy()
        SF_minority_states[SF_minority_states >= (sample_cardinality / 2)] = (
            sample_cardinality - SF_minority_states[SF_minority_states >= (sample_cardinality / 2)]
        )
        all_SF_sums[i] = SF_sums
        all_SF_minority_states[i] = SF_minority_states
        ## Identify where FF is the QF or RF
        FF_QF_vs_RF = np.zeros(SF_minority_states.shape[0])
        FF_QF_vs_RF[np.where(fixed_feature_minority_states[i] > SF_minority_states)[0]] = 1
        all_FF_QF_vs_RF[i] = FF_QF_vs_RF
    # Calculate the QFms, RFms, RFMs and QFMs for each FF and secondary feature pair
    RFms = np.where(~all_FF_QF_vs_RF, fixed_feature_minority_states[:, None], all_SF_minority_states)
    QFms = np.where(all_FF_QF_vs_RF, fixed_feature_minority_states[:, None], all_SF_minority_states)
    RFMs = sample_cardinality - RFms
    QFMs = sample_cardinality - QFms
    # Calculate the values of (x) that correspond to the maximum for each overlap scenario (mm, Mm, mM and MM) (m = minority, M = majority)
    max_ent_x_mm = (RFms * QFms) / (RFms + RFMs)
    max_ent_x_Mm = (QFMs * RFms) / (RFms + RFMs)
    max_ent_x_mM = (RFMs * QFms) / (RFms + RFMs)
    max_ent_x_MM = (RFMs * QFMs) / (RFms + RFMs)
    max_ent_options = np.array([max_ent_x_mm, max_ent_x_Mm, max_ent_x_mM, max_ent_x_MM])
    # Calculate the overlap between the FF states and the secondary features
    overlaps, inverse_overlaps, case_idxs, case_patterns, overlap_lookup = (
        identify_max_ESSs_compute_overlaps_batch(
            fixed_features,
            fixed_features_cardinality,
            secondary_features,
            all_sort_orders,
            sample_cardinality,
            all_SF_sums,
            all_FF_QF_vs_RF,
        )
    )
    ## v3: THE INDEPENDENCE POINT for the (gene, cumulative-cluster-union)
    ## pairs, in closed form -- no null machinery needed here.
    ##
    ## `create_scaled_matrix` clips the gene values into [0, 1] and the
    ## cumulative cluster indicator `v` is BINARY, so for a union S of
    ## cardinality c = |S|:
    ##     sum_i min(u_i, v_i)      = sum_{i in S} u_i
    ##     sum_i min(1 - u_i, v_i)  = c - sum_{i in S} u_i
    ## and the permutation mean of each reduces to the classical
    ## finite-population form below.
    ##
    ## CHECKED, not asserted: against `es_null.null_mean_stack` on
    ## explicitly-built union columns with CONTINUOUS gene values -- max
    ## relative deviation 1.74e-15 (direct) and 1.30e-15 (inverse) -- plus a
    ## 20,000-permutation Monte Carlo control on the inverse leg (the one
    ## derived rather than read), which lands 0.97 s.e. from the closed form,
    ## and a negative control that detects a 0.1% perturbation. Record:
    ## `escc_closed_form_v3.json`.
    _Ts = float(sample_cardinality)
    _S = np.asarray(fixed_features_cardinality, dtype=np.float64).ravel()
    _c = np.asarray(all_SF_sums, dtype=np.float64)
    _nm_dir = _c * (_S[:, None] / _Ts)
    _nm_inv = _c * (1.0 - _S[:, None] / _Ts)
    null_mean = np.ascontiguousarray(np.stack([_nm_dir, _nm_inv]),
                                     dtype=np.float64)
    # Calculate ESS and EPs using fused Numba kernel (CPU-only path)
    all_ESSs, all_EPs, _, _ = _calc_ess_numba(
        RFms, QFms, RFMs, QFMs, max_ent_options,
        sample_cardinality, overlaps, inverse_overlaps,
        case_idxs, case_patterns, overlap_lookup,
        null_mean, _working_eps(),
    )
    return all_ESSs, all_EPs


def identify_max_ESSs_compute_overlaps_batch(
    fixed_features,
    fixed_features_cardinality,
    secondary_features,
    sort_orders,
    sample_cardinality,
    all_SF_sums,
    all_FF_QF_vs_RF,
):
    """
    Compute overlaps between multiple fixed features and their respective cumulative secondary features.
    Also computes case indices and lookup tables needed for ESS calculation.

    Each fixed feature has a unique sort_order that determines how secondary features are reordered
    and cumulatively summed.

    Parameters
    ----------
    fixed_features : sparse matrix (n_samples x n_fixed_features)
        The fixed features to compare
    secondary_features : sparse matrix (n_samples x n_clusters)
        The secondary features (one-hot clusters)
    sort_orders : array (n_fixed_features x n_clusters)
        Sort order for each fixed feature
    sample_cardinality : int
        Number of samples
    all_SF_sums : array (n_fixed_features x n_clusters)
        Secondary feature sums for each feature
    all_FF_QF_vs_RF : array (n_fixed_features x n_clusters)
        QF vs RF assignments for each feature

    Returns
    -------
    overlaps : array (n_fixed_features x n_clusters)
        Overlap values for each fixed feature with its cumulative secondary features
    inverse_overlaps : array (n_fixed_features x n_clusters)
        Inverse overlap values
    case_idxs : array (n_fixed_features x n_clusters)
        Case indices for each feature-cluster pair
    case_patterns : array (8 x 4)
        Case pattern lookup table
    overlap_lookup : array (8 x 4)
        Overlap source lookup table
    """
    n_fixed_features = fixed_features.shape[1] if fixed_features.shape[1] > 1 else len(sort_orders)
    n_clusters = sort_orders.shape[1]
    use_float64 = (backend.dtype == np.float64)
    np_dtype = np.float64 if use_float64 else np.float32

    # CPU (Numba) implementation
    overlaps, inverse_overlaps = identify_max_ESSs_overlaps_numba(
        fixed_features.data.astype(np_dtype),
        fixed_features.indices.astype(np.int32),
        fixed_features.indptr.astype(np.int32),
        secondary_features.data.astype(np_dtype),
        secondary_features.indices.astype(np.int32),
        secondary_features.indptr.astype(np.int32),
        sort_orders.astype(np.int32).ravel(),
        sample_cardinality,
        n_fixed_features,
        n_clusters,
        use_float64=use_float64,
    )
    # Same case idx calculation as before
    ff_is_min = (fixed_features_cardinality[:, None] < (sample_cardinality / 2))
    sf_is_min = (all_SF_sums < (sample_cardinality / 2))
    case_idxs = (
        (ff_is_min.astype(int) << 2) + (sf_is_min.astype(int) << 1) + all_FF_QF_vs_RF.astype(int)
    ).astype(np.int8)
    # Define case patterns (same for all features)
    case_patterns = np.array(
        [
            [0, -1, 0, 1],  # case_8: ff=0, sf=0, FF_QF_vs_RF=0
            [0, 0, -1, 1],  # case_7: ff=0, sf=0, FF_QF_vs_RF=1
            [-1, 0, 1, 0],  # case_6: ff=0, sf=1, FF_QF_vs_RF=0
            [-1, 1, 0, 0],  # case_5: ff=0, sf=1, FF_QF_vs_RF=1
            [0, 1, 0, -1],  # case_4: ff=1, sf=0, FF_QF_vs_RF=0
            [0, 0, 1, -1],  # case_3: ff=1, sf=0, FF_QF_vs_RF=1
            [1, 0, -1, 0],  # case_2: ff=1, sf=1, FF_QF_vs_RF=0
            [1, -1, 0, 0],  # case_1: ff=1, sf=1, FF_QF_vs_RF=1
        ],
        dtype=np.int8,
    )
    # Get overlap lookup
    row_map = np.stack(
        [np.argmax(case_patterns, axis=1), np.argmin(case_patterns, axis=1)],
        axis=1,
    ).astype(np.int8)
    overlap_lookup = np.full((8, 4), -1, dtype=np.int8)
    np.put_along_axis(overlap_lookup, row_map, [0, 1], axis=1)
    return overlaps, inverse_overlaps, case_idxs, case_patterns, overlap_lookup


@njit(parallel=True, cache=True)
def _identify_max_ESSs_overlaps_numba_f32(
    ff_data,
    ff_indices,
    ff_indptr,
    sf_data,
    sf_indices,
    sf_indptr,
    sort_orders,
    n_samples,
    n_fixed_features,
    n_clusters,
):
    """Float32 version with correct min() operations for overlap computation."""
    overlaps = np.zeros((n_fixed_features, n_clusters), dtype=np.float32)
    inverse_overlaps = np.zeros((n_fixed_features, n_clusters), dtype=np.float32)

    for ff_idx in prange(n_fixed_features):
        ff_start = ff_indptr[ff_idx]
        ff_end = ff_indptr[ff_idx + 1]

        # Boolean mask: is sample in any selected cluster?
        active_mask = np.zeros(n_samples, dtype=np.uint8)
        n_active = 0

        for cumsum_idx in range(n_clusters):
            cluster_idx = sort_orders[ff_idx * n_clusters + cumsum_idx]
            cl_start = sf_indptr[cluster_idx]
            cl_end = sf_indptr[cluster_idx + 1]

            # Mark this cluster's samples as active
            for ptr in range(cl_start, cl_end):
                active_mask[sf_indices[ptr]] = 1
            n_active += cl_end - cl_start

            # Compute overlaps for active samples with non-zero ff_val
            overlap = np.float32(0.0)
            inverse_overlap_nonzero = np.float32(0.0)
            n_active_nonzero = 0

            for ptr in range(ff_start, ff_end):
                if active_mask[ff_indices[ptr]]:
                    ff_val = ff_data[ptr]
                    overlap += min(ff_val, np.float32(1.0))
                    inverse_overlap_nonzero += min(np.float32(1.0) - ff_val, np.float32(1.0))
                    n_active_nonzero += 1

            # Active samples with ff_val = 0 contribute 1 each to inverse_overlap
            inverse_overlap = inverse_overlap_nonzero + np.float32(n_active - n_active_nonzero)

            overlaps[ff_idx, cumsum_idx] = overlap
            inverse_overlaps[ff_idx, cumsum_idx] = inverse_overlap

    return overlaps, inverse_overlaps


@njit(parallel=True, cache=True)
def _identify_max_ESSs_overlaps_numba_f64(
    ff_data,
    ff_indices,
    ff_indptr,
    sf_data,
    sf_indices,
    sf_indptr,
    sort_orders,
    n_samples,
    n_fixed_features,
    n_clusters,
):
    """Float64 version with correct min() operations for overlap computation."""
    overlaps = np.zeros((n_fixed_features, n_clusters), dtype=np.float64)
    inverse_overlaps = np.zeros((n_fixed_features, n_clusters), dtype=np.float64)

    for ff_idx in prange(n_fixed_features):
        ff_start = ff_indptr[ff_idx]
        ff_end = ff_indptr[ff_idx + 1]

        # Boolean mask: is sample in any selected cluster?
        active_mask = np.zeros(n_samples, dtype=np.uint8)
        n_active = 0

        for cumsum_idx in range(n_clusters):
            cluster_idx = sort_orders[ff_idx * n_clusters + cumsum_idx]
            cl_start = sf_indptr[cluster_idx]
            cl_end = sf_indptr[cluster_idx + 1]

            # Mark this cluster's samples as active
            for ptr in range(cl_start, cl_end):
                active_mask[sf_indices[ptr]] = 1
            n_active += cl_end - cl_start

            # Compute overlaps for active samples with non-zero ff_val
            overlap = 0.0
            inverse_overlap_nonzero = 0.0
            n_active_nonzero = 0

            for ptr in range(ff_start, ff_end):
                if active_mask[ff_indices[ptr]]:
                    ff_val = ff_data[ptr]
                    overlap += min(ff_val, 1.0)
                    inverse_overlap_nonzero += min(1.0 - ff_val, 1.0)
                    n_active_nonzero += 1

            # Active samples with ff_val = 0 contribute 1 each to inverse_overlap
            inverse_overlap = inverse_overlap_nonzero + float(n_active - n_active_nonzero)

            overlaps[ff_idx, cumsum_idx] = overlap
            inverse_overlaps[ff_idx, cumsum_idx] = inverse_overlap

    return overlaps, inverse_overlaps


def identify_max_ESSs_overlaps_numba(
    ff_data,
    ff_indices,
    ff_indptr,
    sf_data,
    sf_indices,
    sf_indptr,
    sort_orders,
    n_samples,
    n_fixed_features,
    n_clusters,
    use_float64=False,
):
    """
    Numba-accelerated CPU version for computing overlaps with per-feature sort orders.

    Computes min(ff[i], cumsum(sf[:, sort_order[i]])[:, j]) for each i, j combination
    using sparse CSC format. CPU equivalent of identify_max_ESSs_overlaps_cuda.
    Parameters
    ----------
    ff_data, ff_indices, ff_indptr : arrays
        Fixed features in CSC sparse format
    sf_data, sf_indices, sf_indptr : arrays
        Secondary features in CSC sparse format
    sort_orders : array (n_fixed_features × n_clusters, flattened)
        Per-feature sort orders for reordering secondary features
    n_samples, n_fixed_features, n_clusters : int
        Matrix dimensions
    use_float64 : bool
        If True, use float64 output. If False (default), use float32.
    """
    if use_float64:
        return _identify_max_ESSs_overlaps_numba_f64(
            ff_data, ff_indices, ff_indptr,
            sf_data, sf_indices, sf_indptr,
            sort_orders, n_samples, n_fixed_features, n_clusters,
        )
    else:
        return _identify_max_ESSs_overlaps_numba_f32(
            ff_data, ff_indices, ff_indptr,
            sf_data, sf_indices, sf_indptr,
            sort_orders, n_samples, n_fixed_features, n_clusters,
        )


def identify_max_ESSs_overlaps_cuda(
    fixed_features,
    secondary_features,
    sort_orders,
    sample_cardinality,
    n_fixed_features,
    n_clusters,
    use_float64=False,
):
    """
    CUDA kernel for computing overlaps with per-feature sort orders and cumulative sums.
    This kernel computes min(ff[i], cumsum(sf[:, sort_order[i]])[:, j]) for each i, j combination.

    Parameters:
        use_float64: If True, use double precision. If False (default), use float32.
    """
    # Select types based on precision
    dtype_cuda = "double" if use_float64 else "float"
    min_func = "fmin" if use_float64 else "fminf"
    suffix = "" if use_float64 else "f"
    xp_dtype = xp.float64 if use_float64 else xp.float32

    kernel_code = f"""
    extern "C" __global__
    void compute_max_esss_overlaps(
        const {dtype_cuda}* ff_data,
        const int* ff_indices,
        const int* ff_indptr,
        const {dtype_cuda}* sf_data,
        const int* sf_indices,
        const int* sf_indptr,
        const int* sort_orders,
        {dtype_cuda}* overlaps,
        {dtype_cuda}* inverse_overlaps,
        int n_samples,
        int n_fixed_features,
        int n_clusters
    ) {{
        int ff_idx = blockIdx.x * blockDim.x + threadIdx.x;  // fixed feature index
        int cumsum_idx = blockIdx.y * blockDim.y + threadIdx.y;  // cumulative cluster index

        if (ff_idx >= n_fixed_features || cumsum_idx >= n_clusters) return;

        // Get fixed feature column
        int ff_start = ff_indptr[ff_idx];
        int ff_end = ff_indptr[ff_idx + 1];

        {dtype_cuda} overlap = 0.0{suffix};
        {dtype_cuda} inverse_overlap = 0.0{suffix};

        // For each sample (row)
        for (int sample = 0; sample < n_samples; sample++) {{
            // Get fixed feature value at this sample
            {dtype_cuda} ff_val = 0.0{suffix};
            for (int ptr = ff_start; ptr < ff_end; ptr++) {{
                if (ff_indices[ptr] == sample) {{
                    ff_val = ff_data[ptr];
                    break;
                }}
            }}

            // Compute cumulative sum of secondary features up to cumsum_idx
            // using this fixed feature's sort order
            {dtype_cuda} sf_cumsum = 0.0{suffix};
            for (int k = 0; k <= cumsum_idx; k++) {{
                // Get the cluster index from sort_order
                int cluster_idx = sort_orders[ff_idx * n_clusters + k];

                // Get secondary feature value at this sample for this cluster
                int sf_start = sf_indptr[cluster_idx];
                int sf_end = sf_indptr[cluster_idx + 1];

                for (int ptr = sf_start; ptr < sf_end; ptr++) {{
                    if (sf_indices[ptr] == sample) {{
                        sf_cumsum += sf_data[ptr];
                        break;
                    }}
                }}
            }}

            // Accumulate min(ff, sf_cumsum) for overlap
            overlap += {min_func}(ff_val, sf_cumsum);

            // Accumulate min(1-ff, sf_cumsum) for inverse overlap
            inverse_overlap += {min_func}(1.0{suffix} - ff_val, sf_cumsum);
        }}

        overlaps[ff_idx * n_clusters + cumsum_idx] = overlap;
        inverse_overlaps[ff_idx * n_clusters + cumsum_idx] = inverse_overlap;
    }}
    """
    module = xp.RawModule(code=kernel_code)
    kernel = module.get_function("compute_max_esss_overlaps")
    # Prepare arrays with configured precision
    overlaps = xp.zeros((n_fixed_features, n_clusters), dtype=xp_dtype)
    inverse_overlaps = xp.zeros((n_fixed_features, n_clusters), dtype=xp_dtype)
    # Convert to CSC format and ensure contiguous
    ff_csc = fixed_features.tocsc()
    sf_csc = secondary_features.tocsc()
    # Launch kernel
    block = (16, 16)
    grid = (
        (n_fixed_features + block[0] - 1) // block[0],
        (n_clusters + block[1] - 1) // block[1],
    )
    kernel(
        grid,
        block,
        (
            ff_csc.data.astype(xp_dtype),
            ff_csc.indices,
            ff_csc.indptr,
            sf_csc.data.astype(xp_dtype),
            sf_csc.indices,
            sf_csc.indptr,
            sort_orders.astype(xp.int32).ravel(),
            overlaps.ravel(),
            inverse_overlaps.ravel(),
            sample_cardinality,
            n_fixed_features,
            n_clusters,
        ),
    )
    return overlaps, inverse_overlaps

##### Find minimal set of marker genes functions #####


def ES_FMG(
    adata,
    N: int,
    secondary_features_label: str,
    input_genes: None | tuple[str] | list[str] = None,
    num_reheats: int = 3,
    resolution: int = 1,
    use_cores: int = -1,
    random_state: Optional[int] = None,
    max_swaps: Optional[int] = None,
):
    """
    Having used ES_CCF identify a set of features/clusters that maximise the ESS of each variable/column in adata and parallel_calc_es_matrices
    to calculate the ESSs of every varible/column in adata in relation to each ESS_Max feature/cluster, we can now use ES_FMG
    to identify a set of N clusters that maximally capture distinct gene expression patterns in the counts matrix of adata.

    random_state: Seed for the greedy search. ES_FMG starts from a random set of N
        clusters and re-randomises a quarter of them at each reheat, so runs are not
        reproducible by default. Pass an integer to fix both, or leave as None for
        the previous (unseeded) behaviour.

    max_swaps: Hard cap on the number of gene swaps per reheat, as a backstop against
        a search that does not converge. Defaults to 50 * N. A message is printed if
        the cap is reached; the best set found so far is still returned.
    """
    rng = np.random.default_rng(random_state)
    if max_swaps is None:
        max_swaps = 50 * N
    # Get number of cores to use (silent=True because ES_FMG always uses CPU/Numba)
    use_cores = get_num_cores(use_cores, silent=True)
    cores_avail = multiprocess.cpu_count()
    if "SLURM_CPUS_ON_NODE" in os.environ:
        cores_avail = min(cores_avail, int(os.environ["SLURM_CPUS_ON_NODE"]))
    print("Compute: CPU (Numba JIT)")
    print("  Cores Available: " + str(cores_avail))
    print("  Cores Used: " + str(use_cores))
    # Gene set optimisation
    if input_genes is None:
        # input_genes = xp.array(adata.var_names.tolist())
        input_genes = adata.var_names.tolist()
        # No need to calc, since the input genes are from our adata
        input_gene_idxs = range(len(input_genes))
    else:
        input_gene_idxs = adata.var_names.get_indexer(input_genes)
    #
    ###
    clust_ESSs = np.asarray(adata.varm[secondary_features_label + "_ESSs"])[
        np.ix_(input_gene_idxs, input_gene_idxs)
    ]
    clust_ESSs[clust_ESSs < 0] = 0
    ###
    max_ESSs = np.max(clust_ESSs, axis=1)
    ###
    chosen_clusts = rng.choice(clust_ESSs.shape[0], N, replace=False)
    ###
    best_score = -np.inf
    # Initialised here so that a search which converges before making any swap still has
    # something to return rather than raising NameError.
    best_chosen_clusters = chosen_clusts.copy()
    reheat = 1
    while reheat <= num_reheats:
        ###
        chosen_pairwise_ESSs = clust_ESSs[np.ix_(chosen_clusts, chosen_clusts)]
        np.fill_diagonal(chosen_pairwise_ESSs, 0)
        current_score = np.sum(
            max_ESSs[chosen_clusts]
            - (np.max(chosen_pairwise_ESSs, axis=1) * resolution)
        )
        ###
        end = 0
        swaps = 0
        ###
        while end == 0:
            ###
            all_max_changes, all_max_change_idxs, all_max_replacement_scores = (
                parallel_replace_clust(
                    N,
                    chosen_pairwise_ESSs,
                    chosen_clusts,
                    current_score,
                    max_ESSs,
                    clust_ESSs,
                    resolution,
                    use_cores=use_cores,
                )
            )
            ###
            replace_clust_idx = np.argmax(all_max_changes)
            if all_max_changes[replace_clust_idx] > 0:
                # print(all_max_replacement_scores[replace_clust_idx])
                replacement_clust_idx = all_max_change_idxs[replace_clust_idx]
                #
                # print(Replacement_Gene_Ind)
                chosen_clusts[replace_clust_idx] = replacement_clust_idx
                #
                chosen_pairwise_ESSs = clust_ESSs[np.ix_(chosen_clusts, chosen_clusts)]
                np.fill_diagonal(chosen_pairwise_ESSs, 0)
                previous_score = current_score
                current_score = np.sum(
                    max_ESSs[chosen_clusts]
                    - (np.max(chosen_pairwise_ESSs, axis=1) * resolution)
                )
                swaps += 1
                #
                # The predicted gain is computed from the (float32) ESS matrix, while the
                # score above is recomputed in full. When the predicted gain is at the level
                # of floating point noise the recomputed score can fail to increase, and the
                # search can then alternate between two states indefinitely -- each looks like
                # an improvement on the other, so the `> 0` test below never stops it. Treating
                # "no actual increase" as convergence is what bounds the loop.
                if current_score <= previous_score:
                    end = 1
                elif swaps >= max_swaps:
                    print(
                        f"\nReached max_swaps ({max_swaps}) without converging; "
                        f"returning the best set found so far."
                    )
                    end = 1
                #
                if current_score > best_score:
                    best_score = current_score
                    print(f"\rCurrent highest score: {best_score:.6f}    ", end='', flush=True)
                    best_chosen_clusters = chosen_clusts.copy()
            else:
                end = 1
        #
        if reheat <= num_reheats:
            reheat_num = int(np.ceil(N * 0.25))
            random_reheat_1 = rng.choice(
                len(input_genes), reheat_num, replace=False
            )
            random_reheat_2 = rng.integers(chosen_clusts.shape[0], size=reheat_num)
            chosen_clusts[random_reheat_2] = random_reheat_1
            _, first_positions = np.unique(chosen_clusts, return_index=True)
            repeat_positions = np.setdiff1d(np.arange(chosen_clusts.shape[0]), first_positions)
            if repeat_positions.shape[0] > 0:
                unused = np.setdiff1d(np.arange(len(input_genes)), chosen_clusts)
                chosen_clusts[repeat_positions] = rng.choice(
                    unused, repeat_positions.shape[0], replace=False
                )
            print()  # Move to new line to preserve the score
            print(f"Reheat number: {reheat}")
            reheat += 1
    #
    print()  # Finalize the score line
    chosen_pairwise_ESSs = clust_ESSs[np.ix_(chosen_clusts, chosen_clusts)]
    return (
        np.asarray(best_chosen_clusters),
        np.array([input_genes[i] for i in best_chosen_clusters]),
        np.asarray(chosen_pairwise_ESSs),
    )


@njit(cache=True)
def _replace_clust_f32(
    replace_idx,
    chosen_pairwise_ESSs,
    chosen_clusts,
    current_score,
    max_ESSs,
    clust_ESSs,
    resolution,
):
    """Float32 Numba-compiled version of replace_clust."""
    n = len(chosen_clusts)
    n_sub = n - 1
    n_genes = clust_ESSs.shape[1]

    # Build indices of non-replaced clusters (replaces np.ix_)
    sub_indices = np.empty(n_sub, dtype=np.int64)
    sub_chosen_clusts = np.empty(n_sub, dtype=np.int64)
    idx = 0
    for i in range(n):
        if i != replace_idx:
            sub_indices[idx] = i
            sub_chosen_clusts[idx] = chosen_clusts[i]
            idx += 1

    # Extract submatrix manually (replaces np.ix_ indexing)
    sub_chosen_pairwise_ESSs = np.empty((n_sub, n_sub), dtype=np.float32)
    for i in range(n_sub):
        for j in range(n_sub):
            sub_chosen_pairwise_ESSs[i, j] = chosen_pairwise_ESSs[sub_indices[i], sub_indices[j]]

    # Max across rows
    sub_2nd_maxs = np.empty(n_sub, dtype=np.float32)
    for i in range(n_sub):
        max_val = np.float32(-np.inf)
        for j in range(n_sub):
            if sub_chosen_pairwise_ESSs[i, j] > max_val:
                max_val = sub_chosen_pairwise_ESSs[i, j]
        sub_2nd_maxs[i] = max_val

    # Get replacement columns and zero diagonal, then apply maximum
    replacement_columns = np.empty((n_sub, n_genes), dtype=np.float32)
    for i in range(n_sub):
        clust_idx = sub_chosen_clusts[i]
        for j in range(n_genes):
            val = clust_ESSs[clust_idx, j]
            if j == clust_idx:
                val = np.float32(0.0)
            # Apply maximum with sub_2nd_maxs
            if sub_2nd_maxs[i] > val:
                replacement_columns[i, j] = sub_2nd_maxs[i]
            else:
                replacement_columns[i, j] = val

    # replacement_scores_1
    replacement_scores_1 = np.zeros(n_genes, dtype=np.float32)
    for j in range(n_genes):
        for i in range(n_sub):
            replacement_scores_1[j] += max_ESSs[sub_chosen_clusts[i]] - (replacement_columns[i, j] * resolution)

    # Get replacement rows and zero diagonal
    replacement_rows = np.empty((n_genes, n_sub), dtype=np.float32)
    for i in range(n_genes):
        for j in range(n_sub):
            replacement_rows[i, j] = clust_ESSs[i, sub_chosen_clusts[j]]
    for j in range(n_sub):
        replacement_rows[sub_chosen_clusts[j], j] = np.float32(0.0)

    # Max across columns for each row
    max_replacement_rows = np.empty(n_genes, dtype=np.float32)
    for i in range(n_genes):
        max_val = np.float32(-np.inf)
        for j in range(n_sub):
            if replacement_rows[i, j] > max_val:
                max_val = replacement_rows[i, j]
        max_replacement_rows[i] = max_val

    # replacement_scores_2 and combined
    replacement_scores = np.empty(n_genes, dtype=np.float32)
    for j in range(n_genes):
        replacement_scores_2 = max_ESSs[j] - (max_replacement_rows[j] * resolution)
        replacement_scores[j] = replacement_scores_1[j] + replacement_scores_2

    # Mark chosen clusters as invalid
    for i in range(n):
        replacement_scores[chosen_clusts[i]] = np.float32(-np.inf)

    # Find max
    max_idx = np.int64(0)
    max_change = replacement_scores[0] - current_score
    for j in range(1, n_genes):
        change = replacement_scores[j] - current_score
        if change > max_change:
            max_change = change
            max_idx = np.int64(j)

    return np.float32(max_change), max_idx, replacement_scores[max_idx]


@njit(cache=True)
def _replace_clust_f64(
    replace_idx,
    chosen_pairwise_ESSs,
    chosen_clusts,
    current_score,
    max_ESSs,
    clust_ESSs,
    resolution,
):
    """Float64 Numba-compiled version of replace_clust."""
    n = len(chosen_clusts)
    n_sub = n - 1
    n_genes = clust_ESSs.shape[1]

    # Build indices of non-replaced clusters (replaces np.ix_)
    sub_indices = np.empty(n_sub, dtype=np.int64)
    sub_chosen_clusts = np.empty(n_sub, dtype=np.int64)
    idx = 0
    for i in range(n):
        if i != replace_idx:
            sub_indices[idx] = i
            sub_chosen_clusts[idx] = chosen_clusts[i]
            idx += 1

    # Extract submatrix manually (replaces np.ix_ indexing)
    sub_chosen_pairwise_ESSs = np.empty((n_sub, n_sub), dtype=np.float64)
    for i in range(n_sub):
        for j in range(n_sub):
            sub_chosen_pairwise_ESSs[i, j] = chosen_pairwise_ESSs[sub_indices[i], sub_indices[j]]

    # Max across rows
    sub_2nd_maxs = np.empty(n_sub, dtype=np.float64)
    for i in range(n_sub):
        max_val = -np.inf
        for j in range(n_sub):
            if sub_chosen_pairwise_ESSs[i, j] > max_val:
                max_val = sub_chosen_pairwise_ESSs[i, j]
        sub_2nd_maxs[i] = max_val

    # Get replacement columns and zero diagonal, then apply maximum
    replacement_columns = np.empty((n_sub, n_genes), dtype=np.float64)
    for i in range(n_sub):
        clust_idx = sub_chosen_clusts[i]
        for j in range(n_genes):
            val = clust_ESSs[clust_idx, j]
            if j == clust_idx:
                val = 0.0
            # Apply maximum with sub_2nd_maxs
            if sub_2nd_maxs[i] > val:
                replacement_columns[i, j] = sub_2nd_maxs[i]
            else:
                replacement_columns[i, j] = val

    # replacement_scores_1
    replacement_scores_1 = np.zeros(n_genes, dtype=np.float64)
    for j in range(n_genes):
        for i in range(n_sub):
            replacement_scores_1[j] += max_ESSs[sub_chosen_clusts[i]] - (replacement_columns[i, j] * resolution)

    # Get replacement rows and zero diagonal
    replacement_rows = np.empty((n_genes, n_sub), dtype=np.float64)
    for i in range(n_genes):
        for j in range(n_sub):
            replacement_rows[i, j] = clust_ESSs[i, sub_chosen_clusts[j]]
    for j in range(n_sub):
        replacement_rows[sub_chosen_clusts[j], j] = 0.0

    # Max across columns for each row
    max_replacement_rows = np.empty(n_genes, dtype=np.float64)
    for i in range(n_genes):
        max_val = -np.inf
        for j in range(n_sub):
            if replacement_rows[i, j] > max_val:
                max_val = replacement_rows[i, j]
        max_replacement_rows[i] = max_val

    # replacement_scores_2 and combined
    replacement_scores = np.empty(n_genes, dtype=np.float64)
    for j in range(n_genes):
        replacement_scores_2 = max_ESSs[j] - (max_replacement_rows[j] * resolution)
        replacement_scores[j] = replacement_scores_1[j] + replacement_scores_2

    # Mark chosen clusters as invalid
    for i in range(n):
        replacement_scores[chosen_clusts[i]] = -np.inf

    # Find max
    max_idx = np.int64(0)
    max_change = replacement_scores[0] - current_score
    for j in range(1, n_genes):
        change = replacement_scores[j] - current_score
        if change > max_change:
            max_change = change
            max_idx = np.int64(j)

    return max_change, max_idx, replacement_scores[max_idx]


@njit(parallel=True, cache=True)
def _parallel_replace_clust_f32(
    chosen_pairwise_ESSs,
    chosen_clusts,
    current_score,
    max_ESSs,
    clust_ESSs,
    resolution,
):
    """Numba-parallelized version using prange (float32)."""
    N = len(chosen_clusts)
    all_max_changes = np.empty(N, dtype=np.float32)
    all_max_change_idxs = np.empty(N, dtype=np.int64)
    all_max_replacement_scores = np.empty(N, dtype=np.float32)

    for replace_idx in prange(N):
        max_change, max_idx, replacement_score = _replace_clust_f32(
            replace_idx,
            chosen_pairwise_ESSs,
            chosen_clusts,
            current_score,
            max_ESSs,
            clust_ESSs,
            resolution,
        )
        all_max_changes[replace_idx] = max_change
        all_max_change_idxs[replace_idx] = max_idx
        all_max_replacement_scores[replace_idx] = replacement_score

    return all_max_changes, all_max_change_idxs, all_max_replacement_scores


@njit(parallel=True, cache=True)
def _parallel_replace_clust_f64(
    chosen_pairwise_ESSs,
    chosen_clusts,
    current_score,
    max_ESSs,
    clust_ESSs,
    resolution,
):
    """Numba-parallelized version using prange (float64)."""
    N = len(chosen_clusts)
    all_max_changes = np.empty(N, dtype=np.float64)
    all_max_change_idxs = np.empty(N, dtype=np.int64)
    all_max_replacement_scores = np.empty(N, dtype=np.float64)

    for replace_idx in prange(N):
        max_change, max_idx, replacement_score = _replace_clust_f64(
            replace_idx,
            chosen_pairwise_ESSs,
            chosen_clusts,
            current_score,
            max_ESSs,
            clust_ESSs,
            resolution,
        )
        all_max_changes[replace_idx] = max_change
        all_max_change_idxs[replace_idx] = max_idx
        all_max_replacement_scores[replace_idx] = replacement_score

    return all_max_changes, all_max_change_idxs, all_max_replacement_scores


def parallel_replace_clust(
    N,
    chosen_pairwise_ESSs,
    chosen_clusts,
    current_score,
    max_ESSs,
    clust_ESSs,
    resolution,
    use_cores,
):
    """Wrapper using Numba prange (replaces multiprocessing.Pool)."""
    use_cores = get_num_cores(use_cores, silent=True)
    original_threads = get_num_threads()
    set_num_threads(min(use_cores, original_threads))

    try:
        # Ensure arrays are contiguous and correct dtype
        chosen_pairwise_ESSs = np.ascontiguousarray(chosen_pairwise_ESSs)
        chosen_clusts = np.ascontiguousarray(chosen_clusts).astype(np.int64)
        clust_ESSs = np.ascontiguousarray(clust_ESSs)
        max_ESSs = np.ascontiguousarray(max_ESSs)

        # Dispatch based on dtype
        if chosen_pairwise_ESSs.dtype == np.float64:
            all_max_changes, all_max_change_idxs, all_max_replacement_scores = (
                _parallel_replace_clust_f64(
                    chosen_pairwise_ESSs.astype(np.float64),
                    chosen_clusts,
                    np.float64(current_score),
                    max_ESSs.astype(np.float64),
                    clust_ESSs.astype(np.float64),
                    np.float64(resolution),
                )
            )
        else:
            all_max_changes, all_max_change_idxs, all_max_replacement_scores = (
                _parallel_replace_clust_f32(
                    chosen_pairwise_ESSs.astype(np.float32),
                    chosen_clusts,
                    np.float32(current_score),
                    max_ESSs.astype(np.float32),
                    clust_ESSs.astype(np.float32),
                    np.float32(resolution),
                )
            )

        return all_max_changes, all_max_change_idxs, all_max_replacement_scores
    finally:
        set_num_threads(original_threads)

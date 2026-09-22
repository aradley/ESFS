# Installing ESFS v3 for testing

**Source tree**

```
/Users/radleya/The Francis Crick Dropbox/BriscoeJ/Radleya/Paper Revisions/ES_Theory_2026/ESFS_v3
```

It is a full copy of the `memory_optimised` checkout (commit `8f405bf`) with the
v3 changes applied: `src/esfs/ESFS.py` modified and `src/esfs/es_null.py` added.
`backend.py`, `backend_mlx.py`, `plotting.py` and `__init__.py` are otherwise
untouched. The version is `3.0.0` in both `pyproject.toml` and
`esfs.__version__`, and `CHANGELOG.md` carries a `[3.0.0]` entry.

## Install into a fresh conda environment

Use a NEW environment. The package installs under the name `esfs`, so it would
collide with a v2 install in the same environment — which is also the point: a
notebook written against v2 runs unchanged, it just gets v3's numbers.

```bash
conda create -n esfs-v3 python=3.12 -y
conda activate esfs-v3

# note the quotes -- the path contains spaces.
# ON APPLE SILICON USE THE [mlx] EXTRA -- see immediately below for why.
pip install "/Users/radleya/The Francis Crick Dropbox/BriscoeJ/Radleya/Paper Revisions/ES_Theory_2026/ESFS_v3[mlx]"
```

### The `[mlx]` extra is not optional in practice

`mlx` is declared as an OPTIONAL dependency, and the backend auto-detect is

```python
def _try_load_mlx():
    try:
        import mlx.core as mx
        return mx.metal.is_available()
    except ImportError:
        return False
```

so a plain `pip install` into a FRESH environment gives a working package that
reports `CPU (NumPy/Numba)` on a Metal machine -- not because anything is
wrong, but because `mlx` is not in that environment. An existing v2 install
picks MLX because ITS environment has `mlx`. Confirmed both ways: with `mlx`
importable, v2 and v3 select MLX identically; with the `mlx` import blocked,
v3 falls back to CPU with exactly the banner above.

If you already installed without the extra:

```bash
conda activate esfs-v3
pip install mlx
```

and re-import. To check what the environment can offer:

```python
import mlx.core as mx; mx.metal.is_available()   # must be True
import esfs; esfs.get_backend_info()
```

That pulls the dependencies declared in `pyproject.toml`: numpy, scipy, pandas,
matplotlib, plotly, anndata, `scanpy[leiden]`, scikit-learn, umap-learn, numba,
multiprocess, p-tqdm, tqdm and zarr.

**Editable**, if you want to change the source and re-run without reinstalling:

```bash
pip install -e "/Users/radleya/.../ESFS_v3"
```

## Updating after I change the source

The source tree is the one you installed from, so a plain reinstall is enough
-- pip rebuilds from a local path every time, it does NOT skip on "already
satisfied" the way it would for a pinned PyPI name. The version number does
not need to change.

```bash
conda activate esfs-v3
pip install "/Users/radleya/The Francis Crick Dropbox/BriscoeJ/Radleya/Paper Revisions/ES_Theory_2026/ESFS_v3"
```

Then **restart the Jupyter kernel** -- an already-imported `esfs` stays in
memory otherwise, and you will keep running the old code with no error to tell
you so.

To avoid the reinstall entirely on future changes, install editable ONCE:

```bash
pip install -e "/Users/radleya/The Francis Crick Dropbox/BriscoeJ/Radleya/Paper Revisions/ES_Theory_2026/ESFS_v3"
```

After that a kernel restart alone picks up any edit. Verified: an editable
install resolves `esfs.ESFS.__file__` to the Dropbox tree.

Either way the first run after an update recompiles the numba kernels, because
the cache is keyed on the source -- expect about a minute before anything
appears.

To confirm you actually got the new build:

```python
import esfs, inspect
"_curve_metrics" in inspect.getsource(esfs.ESFS)   # True from the fused build on
```

## Jupyter

```bash
pip install jupyterlab ipykernel
python -m ipykernel install --user --name esfs-v3 --display-name "ESFS v3"
jupyter lab
```

Then pick the **ESFS v3** kernel. Check you have the right one:

```python
import esfs
esfs.__version__          # -> '3.0.0'
esfs.get_backend_info()
```

## Things worth knowing before you run it

- **First call compiles.** The numba kernels JIT on first use; a small run takes
  about a minute before it does anything visible. Subsequent runs hit the cache.
- **Backend.** `esfs.use_cpu()`, `esfs.use_mlx()`, `esfs.use_gpu()`. MLX was NOT
  exercised during development — there is no Metal device in the sandbox this
  was built in, so that path is verified by reading the backend wiring only.
  It is the first thing worth testing on your machine. Note also that
  `mx.metal.is_available()` returned True in that sandbox even though every
  MLX operation then raised `No Metal device available` -- the auto-detect is
  optimistic, so selection succeeding is not evidence the device works.
- **float64.** `backend.configure(gpu=..., upcast=True)` selects float64, which
  Metal does not support — `overlaps_and_inverse_mlx` raises rather than
  silently downcasting. Use CPU for float64.
- **Comparing against v2.** Install v2 in a separate environment; both claim the
  import name `esfs`. On binary features the two agree exactly; on continuous
  features they differ, which is the point of the release.
- **Example workflow.** `Example_Workflows/Paragi2022_Mouse_Colon_Example/`
  came with the checkout and runs against
  `ESFS_Paper/Paper_Submission/Data/Paragi2022_Mouse_Colon_Example/ES_adata.h5ad`.

## What was checked before handing this over

| check | result |
|---|---|
| mouse colon, 2604 x 13514 (91,307,341 pairs) vs the ESFS2 build | `ESSs` and `EPs` both exact, 0 NaN-pattern mismatches |
| synthetic binary and continuous | exact on `ESSs`, `EPs`, `SWs`, `SGs` |
| ES-CCF closed-form independence point | max rel 1.74e-15 vs the general machinery; MC control 0.97 s.e. |
| install into a clean environment, import, smoke run | passes; `esfs.__version__` 3.0.0 |
| MLX and CUDA paths | **not executed** — no Metal or NVIDIA device available |

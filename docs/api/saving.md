# Saving

Helpers for writing an AnnData object to disk after an ESFS run.

---

## `write_h5ad`

Save `adata` to `.h5ad`, coercing nullable pandas string dtypes first.

A drop-in replacement for `adata.write_h5ad(filename)`. On pandas 3 the plain anndata call
can fail with:

```
RuntimeError: `anndata.settings.allow_write_nullable_strings` is False, because writing of
`pd.arrays.StringArray` is new and not supported in anndata < 0.11
```

pandas 3 stores text in a nullable `str` dtype, and anndata refuses to write those arrays.
The dtype does not have to come from anything you did — pandas re-infers it when an existing
`.h5ad` is read back in, so a workflow that loads one and saves it again will hit this even
though nothing in between touched a string.

```python
esfs.write_h5ad(adata, "ES_adata.h5ad")
```

### Parameters

| Name | Type | Default | Description |
|------|------|---------|-------------|
| `adata` | `AnnData` | — | The object to save. Its string dtypes are coerced in place. |
| `filename` | `str` | — | Path to write to. |
| `compression` | `str` | `"gzip"` | Passed to anndata. Note this differs from anndata's own default of `None`. |
| `**kwargs` | | | Passed straight through to `anndata.AnnData.write_h5ad`. |

### Returns

`None`.

---

## `sanitise_string_dtypes`

Convert every nullable pandas string dtype in `adata` back to plain object dtype, in place.
This is the step [`write_h5ad()`](#write_h5ad) applies before writing; call it directly if you
want to save through some other route and still have the coercion applied.

Every frame attached to `adata` is covered, not only `obs` and `var`: `obsm` and `varm` hold
DataFrames too, and [`ES_CCF()`](algorithms.md#es_ccf) stores its max combinatorial ESSs as one.

Coercing to object rather than setting `anndata.settings.allow_write_nullable_strings` keeps
the written file readable by older versions of anndata.

```python
esfs.sanitise_string_dtypes(adata)
adata.write_h5ad("ES_adata.h5ad", compression="gzip")
```

### Parameters

| Name | Type | Default | Description |
|------|------|---------|-------------|
| `adata` | `AnnData` | — | The object to coerce. Modified in place. |

### Returns

`AnnData` — the same object, so the call can be chained.

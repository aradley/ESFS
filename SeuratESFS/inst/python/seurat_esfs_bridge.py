"""Python side of the SeuratESFS R package.

The R functions call the methods of `Session`. A session holds the AnnData object that ESFS works
on, so the genes by genes matrices stay in Python. Only small results are returned to R.
"""
import os
import sys


def _available_cpus():
    try:
        n = len(os.sched_getaffinity(0))
    except AttributeError:
        n = os.cpu_count() or 1
    for name in ("SLURM_CPUS_PER_TASK", "SLURM_CPUS_ON_NODE"):
        value = os.environ.get(name, "")
        if value.isdigit() and int(value) > 0:
            n = min(n, int(value))
            break
    return max(int(n), 1)


# These settings only take effect before numba and matplotlib are first imported.
os.environ.setdefault("MPLBACKEND", "Agg")
if "numba" not in sys.modules:
    os.environ.setdefault("NUMBA_NUM_THREADS", str(_available_cpus()))
    if sys.platform == "darwin":
        # The OpenMP runtime of R and the one bundled with numba cannot share a process on macOS.
        os.environ.setdefault("NUMBA_THREADING_LAYER", "workqueue")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scipy.sparse as sp  # noqa: E402
import anndata as ad  # noqa: E402
import scanpy as sc  # noqa: E402
import matplotlib  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import esfs  # noqa: E402

BRIDGE_VERSION = "1"


# ---------------------------------------------------------------------------------------------
# Tables are passed between R and Python as plain columns, never as pandas objects.
# ---------------------------------------------------------------------------------------------

def _frame_to_columns(frame):
    """A data frame as {name: column}, each column a dict that R can rebuild."""
    columns = {}
    for name in frame.columns:
        col = frame[name]
        if isinstance(col.dtype, pd.CategoricalDtype):
            columns[str(name)] = {
                "kind": "factor",
                "codes": np.asarray(col.cat.codes, dtype=np.int32) + 1,
                "levels": [str(x) for x in col.cat.categories],
            }
        elif pd.api.types.is_bool_dtype(col.dtype):
            columns[str(name)] = {"kind": "logical", "values": np.asarray(col, dtype=bool)}
        elif pd.api.types.is_numeric_dtype(col.dtype):
            columns[str(name)] = {"kind": "numeric", "values": np.asarray(col, dtype=np.float64)}
        else:
            values = [None if pd.isna(x) else str(x) for x in col.tolist()]
            columns[str(name)] = {"kind": "character", "values": values}
    return columns


def _columns_to_frame(columns, index):
    """The reverse of `_frame_to_columns`."""
    data = {}
    for name, col in (columns or {}).items():
        kind = col["kind"]
        if kind == "factor":
            codes = np.asarray(col["codes"], dtype=np.int64).ravel() - 1
            levels = [str(x) for x in np.atleast_1d(col["levels"]).tolist()]
            data[name] = pd.Categorical.from_codes(codes, categories=levels)
        elif kind == "logical":
            data[name] = np.asarray(col["values"], dtype=bool).ravel()
        elif kind == "numeric":
            data[name] = np.asarray(col["values"], dtype=np.float64).ravel()
        elif kind == "integer":
            data[name] = np.asarray(col["values"], dtype=np.int64).ravel()
        else:
            data[name] = np.asarray(np.atleast_1d(col["values"]).tolist(), dtype=object)
    return pd.DataFrame(data, index=pd.Index(np.asarray(index, dtype=object), dtype=object))


def _str_list(x):
    if x is None:
        return []
    if isinstance(x, str):
        return [x]
    return [str(v) for v in np.asarray(x, dtype=object).ravel().tolist()]


def _matrix_format(X):
    if sp.issparse(X):
        return X.format
    return "dense"


# ---------------------------------------------------------------------------------------------
# Reading files
# ---------------------------------------------------------------------------------------------

def read_h5ad(path, layer=None, make_unique=True):
    """Read an .h5ad file and return its parts in a form R can turn into a Seurat object."""
    adata = ad.read_h5ad(path)
    if make_unique:
        adata.obs_names_make_unique()
        adata.var_names_make_unique()
    X = adata.X if layer is None else adata.layers[layer]
    fmt = _matrix_format(X)
    dtype = str(X.dtype)
    # Seurat holds genes by cells, column compressed.
    if sp.issparse(X):
        counts = sp.csc_matrix(X.T, dtype=np.float64)
    else:
        counts = sp.csc_matrix(np.asarray(X).T, dtype=np.float64)
    counts.sort_indices()
    obsm = {}
    for key in adata.obsm.keys():
        value = adata.obsm[key]
        if sp.issparse(value) or isinstance(value, pd.DataFrame):
            continue
        value = np.asarray(value)
        if value.ndim == 2 and np.issubdtype(value.dtype, np.number):
            obsm[str(key)] = value.astype(np.float64)
    return {
        "counts": counts,
        "cells": [str(x) for x in adata.obs_names],
        "genes": [str(x) for x in adata.var_names],
        "obs": _frame_to_columns(adata.obs),
        "var": _frame_to_columns(adata.var),
        "obsm": obsm,
        "format": fmt,
        "dtype": dtype,
    }


def read_npy(path):
    """Read a .npy file. Text arrays are returned as lists of strings."""
    value = np.load(path, allow_pickle=True)
    if value.dtype.kind in ("U", "S", "O"):
        if value.ndim == 0:
            return str(value.item())
        return [str(x) for x in value.ravel().tolist()]
    return value


def versions():
    """Versions of Python and of the packages ESFS relies on."""
    from importlib import metadata
    found = {"python": sys.version.split()[0], "executable": sys.executable}
    for name in ("esfs", "numpy", "scipy", "pandas", "anndata", "scanpy", "umap-learn",
                 "pynndescent", "numba", "scikit-learn", "scikit-misc", "leidenalg", "igraph"):
        try:
            found[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            found[name] = None
    found["esfs"] = getattr(esfs, "__version__", found["esfs"])
    found["esfs_location"] = os.path.dirname(os.path.abspath(esfs.__file__))
    found["backend"] = esfs.get_backend_info()
    found["numba_threads"] = os.environ.get("NUMBA_NUM_THREADS")
    return found


def set_backend(backend):
    if backend == "cpu":
        esfs.use_cpu()
    elif backend == "gpu":
        esfs.use_gpu()
    elif backend == "mlx":
        esfs.use_mlx()
    elif backend != "auto":
        raise ValueError("backend must be 'auto', 'cpu', 'gpu' or 'mlx'")
    return esfs.get_backend_info()


# ---------------------------------------------------------------------------------------------
# The session
# ---------------------------------------------------------------------------------------------

class Session:
    """The AnnData object of one Seurat object, with the results that are saved to files."""

    def __init__(self, adata):
        self.adata = adata
        self.results = {}
        self.umap_model = None
        self.umap_genes = None
        self.umap_log = None

    # -- construction -------------------------------------------------------------------------

    @classmethod
    def from_counts(cls, counts, cells, genes, obs=None, fmt="csr", dtype="float32", obsm=None):
        """Build the AnnData object from a genes by cells sparse matrix."""
        X = sp.csc_matrix(counts).T  # cells by genes, row compressed
        X = X.astype(np.dtype(dtype))
        if fmt == "dense":
            X = X.toarray()
        elif fmt == "csc":
            X = X.tocsc()
            X.sort_indices()
        else:
            X = X.tocsr()
            X.sort_indices()
        cells = _str_list(cells)
        genes = _str_list(genes)
        adata = ad.AnnData(
            X=X,
            obs=_columns_to_frame(obs, cells),
            var=pd.DataFrame(index=pd.Index(np.asarray(genes, dtype=object), dtype=object)),
        )
        for key, value in (obsm or {}).items():
            adata.obsm[str(key)] = np.asarray(value, dtype=np.float64).reshape(len(cells), -1)
        return cls(adata)

    @classmethod
    def from_h5ad(cls, path):
        return cls(ad.read_h5ad(path))

    # -- information --------------------------------------------------------------------------

    def info(self):
        adata = self.adata
        return {
            "n_cells": int(adata.n_obs),
            "n_genes": int(adata.n_vars),
            "x_format": _matrix_format(adata.X),
            "x_dtype": str(adata.X.dtype),
            "layers": list(adata.layers.keys()),
            "obsm": list(adata.obsm.keys()),
            "varm": list(adata.varm.keys()),
            "obs": [str(x) for x in adata.obs.columns],
            "uns": list(adata.uns.keys()),
            "results": list(self.results.keys()),
            "has_umap_model": self.umap_model is not None,
        }

    def cells(self):
        return [str(x) for x in self.adata.obs_names]

    def genes(self):
        return [str(x) for x in self.adata.var_names]

    def fingerprint(self):
        """Checksums of the expression matrix, used to compare two AnnData objects."""
        import hashlib
        X = self.adata.X
        out = {"format": _matrix_format(X), "dtype": str(X.dtype), "shape": list(X.shape)}
        if sp.issparse(X):
            for name in ("data", "indices", "indptr"):
                arr = np.ascontiguousarray(getattr(X, name))
                out[name] = hashlib.md5(arr.tobytes()).hexdigest()
                out[name + "_dtype"] = str(arr.dtype)
        else:
            out["data"] = hashlib.md5(np.ascontiguousarray(X).tobytes()).hexdigest()
        out["cells"] = hashlib.md5("\n".join(self.cells()).encode()).hexdigest()
        out["genes"] = hashlib.md5("\n".join(self.genes()).encode()).hexdigest()
        return out

    def set_obs(self, columns):
        """Add or replace columns of adata.obs."""
        frame = _columns_to_frame(columns, self.cells())
        for name in frame.columns:
            self.adata.obs[name] = frame[name].values

    # -- step 1: gene ranking and scaling -----------------------------------------------------

    def rank_variable_genes(self, flavor="seurat_v3", n_top_genes=4000):
        """Rank every gene by variability with Scanpy, on a copy of the counts."""
        adata = self.adata
        hvg = adata.copy()
        if flavor in ("seurat_v3", "seurat_v3_paper"):
            statistic = "variances_norm"
        else:
            sc.pp.normalize_total(hvg, target_sum=1e4)
            sc.pp.log1p(hvg)
            statistic = "dispersions_norm"
        sc.pp.highly_variable_genes(hvg, flavor=flavor, n_top_genes=int(n_top_genes))
        # Genes with an undefined statistic go last.
        score = np.nan_to_num(hvg.var[statistic].values.astype(float), nan=-np.inf)
        ranked = np.asarray(hvg.var_names)[np.argsort(-score)]
        del hvg
        adata.uns["ESFS_HVG_Ranking"] = ranked
        return [str(x) for x in ranked]

    def set_ranking(self, ranked):
        """Store a gene ranking calculated elsewhere."""
        self.adata.uns["ESFS_HVG_Ranking"] = np.asarray(_str_list(ranked))

    def is_integer_counts(self):
        X = self.adata.X
        probe = X.data[:100000] if hasattr(X, "data") and sp.issparse(X) else np.asarray(X).ravel()[:100000]
        return bool(np.allclose(probe, np.round(probe)))

    def normalise(self, target_sum=1e4, exclude_highly_expressed=True, scale=True, max_value=10):
        """Depth normalise the counts, then scale each gene without centring it."""
        adata = self.adata
        sc.pp.normalize_total(adata, target_sum=target_sum,
                              exclude_highly_expressed=bool(exclude_highly_expressed))
        if scale:
            sc.pp.scale(adata, max_value=max_value, zero_center=False)
        adata.uns["ESFS_Preprocessed"] = True

    def scale01(self, clip_percentile=97.5, log_scale=False, min_cells=50):
        """Scale each gene to between 0 and 1. Genes detected in too few cells are removed."""
        self.adata = esfs.create_scaled_matrix(
            self.adata, clip_percentile=clip_percentile, log_scale=bool(log_scale),
            Min_Total_Expression=min_cells)
        return self.genes()

    # -- step 2: ES batch gene filtering ------------------------------------------------------

    def batch_ess(self, column, key="Dataset_Secondary_Features", save_matrices=("ESSs",),
                  use_cores=-1):
        """The ESS between every gene and every label of adata.obs[column]."""
        adata = self.adata
        adata.obsm[key] = sp.csc_matrix(pd.get_dummies(adata.obs[column]).astype("f"))
        self.adata = adata = esfs.parallel_calc_es_matrices(
            adata, secondary_features_label=key,
            save_matrices=np.array(_str_list(save_matrices)), use_cores=int(use_cores))
        ess = np.asarray(adata.varm[key + "_ESSs"])
        return np.nanmax(ess, axis=1).astype(np.float64)

    def batch_genes(self, key="Dataset_Secondary_Features", threshold=0.01):
        adata = self.adata
        rows = np.where(np.asarray(adata.varm[key + "_ESSs"]) > threshold)[0]
        return [str(x) for x in np.unique(np.asarray(adata.var_names[rows]))]

    # -- step 3: ES gene set selection --------------------------------------------------------

    def gene_ess(self, use_cores=-1):
        """The ESS and EP between every pair of genes."""
        self.adata = esfs.parallel_calc_es_matrices(
            self.adata, secondary_features_label="Self",
            save_matrices=np.array(["ESSs", "EPs"]), use_cores=int(use_cores))

    def set_rank(self, exclude=None):
        """Store each gene's position in the ranking as adata.var['ES_Rank']."""
        adata = self.adata
        ranked = np.asarray(adata.uns["ESFS_HVG_Ranking"]).astype(str)
        present = set(np.asarray(adata.var_names).astype(str))
        excluded = set(_str_list(exclude))
        keep = [g for g in ranked if g in present and g not in excluded]
        adata.var["ES_Rank"] = pd.Series(np.arange(len(keep)), index=keep).reindex(
            adata.var_names).values
        return len(keep)

    def gene_clusters(self, n_top, clustering=None, known_genes=None, plot_file=None, dpi=200,
                      **kwargs):
        """Embed the top-ranked genes by their pairwise ESS and cluster them."""
        if isinstance(clustering, float):
            clustering = int(clustering)
        # R passes whole numbers as floats.
        kwargs = {k: int(v) if isinstance(v, float) and v.is_integer() and k != "UMAP_min_dist"
                  else v for k, v in kwargs.items()}
        known = np.array(_str_list(known_genes))
        genes, labels, embedding = esfs.plot_top_ranked_genes_UMAP(
            self.adata, int(n_top), clustering=clustering, known_important_genes=known, **kwargs)
        if plot_file is not None:
            plt.savefig(plot_file, dpi=dpi)
        plt.close("all")
        self.results["ESFS_Top_ESS_Genes"] = genes
        self.results["ESFS_Gene_Clust_Labels"] = labels
        self.results["ESFS_Gene_Embedding"] = embedding
        return {
            "genes": [str(x) for x in genes],
            "labels": np.asarray(labels).astype(np.int64),
            "embedding": np.asarray(embedding, dtype=np.float64),
        }

    def cell_umaps(self, n_neighbors=50, min_dist=0.1, log_transformed=True, clusters=None,
                   random_state=None, keep=False):
        """A cell embedding from each gene cluster, or one from the gene clusters in `clusters`."""
        labels = self.results["ESFS_Gene_Clust_Labels"]
        genes = self.results["ESFS_Top_ESS_Genes"]
        specific = None
        if clusters is not None:
            specific = [int(x) for x in np.atleast_1d(clusters).tolist()]
        if random_state is not None:
            random_state = int(random_state)
        embeddings, selected = esfs.get_gene_cluster_cell_UMAPs(
            self.adata, labels, genes, n_neighbors=int(n_neighbors), min_dist=float(min_dist),
            log_transformed=bool(log_transformed), specific_cluster=specific,
            random_state=random_state)
        names = list(self.adata.uns.get("gene_cluster_labels", []))
        if keep:
            self.results["ES_GSS_Genes"] = selected[0].copy()
            self.results["ES_UMAP_Embedding"] = embeddings[0].copy()
        out = []
        for name, emb, sel in zip(names, embeddings, selected):
            if emb is None:
                continue
            out.append({"label": str(name), "embedding": np.asarray(emb, dtype=np.float64),
                        "genes": [str(x) for x in sel]})
        return out

    def set_selected_genes(self, genes):
        self.results["ES_GSS_Genes"] = _str_list(genes)

    # -- step 4: cell embedding ---------------------------------------------------------------

    def _dense(self, genes, log_transformed):
        X = self.adata[:, genes].X
        X = X.toarray() if sp.issparse(X) else np.asarray(X)
        return np.log2(X + 1) if log_transformed else X

    def fit_umap(self, genes, n_neighbors=50, min_dist=0.1, log_transformed=True,
                 random_state=None, metric="correlation"):
        """Fit a UMAP model on the selected genes and keep it, so that other cells can be projected."""
        import umap
        genes = _str_list(genes)
        if random_state is not None:
            random_state = int(random_state)
        model = umap.UMAP(n_neighbors=int(n_neighbors), metric=metric, min_dist=float(min_dist),
                          n_components=2, random_state=random_state).fit(
                              self._dense(genes, log_transformed))
        self.umap_model = model
        self.umap_genes = genes
        self.umap_log = bool(log_transformed)
        self.results["ES_GSS_Genes"] = genes
        self.results["ES_UMAP_Embedding"] = model.embedding_
        return np.asarray(model.embedding_, dtype=np.float64)

    def project(self, counts, query_genes):
        """Project query cells onto the fitted UMAP model. Genes absent from the query are zero."""
        if self.umap_model is None:
            raise RuntimeError("no fitted UMAP model in this session")
        counts = sp.csc_matrix(counts)  # genes by cells, rows in the order of `query_genes`
        query_genes = _str_list(query_genes)
        position = {g: i for i, g in enumerate(query_genes)}
        dense = np.zeros((counts.shape[1], len(self.umap_genes)), dtype=np.float64)
        rows = counts.tocsr()
        found = 0
        for j, gene in enumerate(self.umap_genes):
            i = position.get(gene)
            if i is not None:
                dense[:, j] = rows[i, :].toarray().ravel()
                found += 1
        if self.umap_log:
            dense = np.log2(dense + 1)
        overlay = self.umap_model.transform(dense)
        return {"embedding": np.asarray(overlay, dtype=np.float64), "found": found,
                "missing": len(self.umap_genes) - found}

    def smooth(self, genes, knn=30, log_scale=False):
        """kNN-smooth the expression of every gene, with neighbours found on `genes`."""
        self.adata = esfs.knn_smooth_gene_expression(
            self.adata, _str_list(genes), knn=int(knn), metric="correlation",
            log_scale=bool(log_scale))

    # -- step 5: over-clustering, ES-CCF and ES-FMG -------------------------------------------

    def cluster(self, genes, n_neighbors=50, log_transformed=True, resolution=1.0,
                obs_key=None, return_graph=False, random_state=0, umap_min_dist=None):
        """Neighbourhood graph by correlation distance on `genes`, then Leiden clustering.

        With `umap_min_dist`, Scanpy's UMAP of the graph is calculated between the two steps.
        Depending on the versions of the Python packages, that UMAP sets the weakest connections
        of the graph to zero, and the clustering then uses the changed graph.
        """
        sub = self.adata[:, _str_list(genes)].copy()
        X = sub.X.toarray() if sp.issparse(sub.X) else np.asarray(sub.X)
        sub.X = np.log2(X + 1) if log_transformed else X
        sc.pp.neighbors(sub, n_neighbors=int(n_neighbors), n_pcs=0, metric="correlation",
                        random_state=int(random_state))
        out = {}
        if umap_min_dist is not None:
            sc.tl.umap(sub, min_dist=float(umap_min_dist))
            out["umap"] = np.asarray(sub.obsm["X_umap"], dtype=np.float64)
        sc.tl.leiden(sub, resolution=resolution, random_state=int(random_state))
        labels = np.asarray(sub.obs["leiden"])
        if obs_key:
            self.adata.obs[obs_key] = labels
        self.results["Overclustering_Labels"] = labels
        out["labels"] = [str(x) for x in labels]
        if return_graph:
            graph = sp.csc_matrix(sub.obsp["connectivities"], dtype=np.float64)
            graph.eliminate_zeros()
            out["connectivities"] = graph
        return out

    def ccf(self, labels, key="Clusts_Secondary_Features", use_cores=-1):
        """ESS and Sort Gain of every gene with every cluster, ES-CCF, then the ESS of every gene
        with every gene's cluster combination."""
        adata = self.adata
        labels = np.asarray(_str_list(labels), dtype=object)
        self.results["Overclustering_Labels"] = labels
        adata.obsm[key] = sp.csc_matrix(pd.get_dummies(labels).astype("f"))
        adata = esfs.parallel_calc_es_matrices(
            adata, secondary_features_label=key, save_matrices=np.array(["ESSs", "SGs"]),
            use_cores=int(use_cores))
        adata = esfs.ES_CCF(adata, key)
        combined = key + "_Max_ESS_Features"
        adata = esfs.parallel_calc_es_matrices(
            adata, secondary_features_label=combined, save_matrices=np.array(["ESSs"]),
            use_cores=int(use_cores))
        self.adata = adata
        self.results["Secondary_Features_Label"] = np.array(combined)
        info = adata.varm[key + "_Max_Combinatorial_ESSs"]
        size = np.asarray(adata.obsm[combined].sum(axis=0)).ravel()
        return {
            "label": combined,
            "max_ess": np.asarray(info["Max_ESSs"], dtype=np.float64),
            "ep": np.asarray(info["EPs"], dtype=np.float64),
            "n_cells": size.astype(np.float64),
            "n_clusters": int(adata.obsm[key].shape[1]),
        }

    def fmg(self, n, label=None, resolution=1.0, num_reheats=3, random_state=None, use_cores=-1):
        """ES-FMG: select `n` marker genes with distinct, minimally overlapping profiles."""
        if label is None:
            label = str(self.results["Secondary_Features_Label"])
        if random_state is not None:
            random_state = int(random_state)
        chosen, genes, pairwise = esfs.ES_FMG(
            self.adata, int(n), label, resolution=resolution, num_reheats=int(num_reheats),
            use_cores=int(use_cores), random_state=random_state)
        genes = np.asarray(genes)
        self.results["ES_FMG_Marker_Genes"] = genes
        self.results["ES_FMG_Chosen_Clusters"] = chosen
        return {"genes": [str(x) for x in genes], "index": np.asarray(chosen, dtype=np.int64),
                "pairwise_ess": np.asarray(pairwise, dtype=np.float64)}

    # -- reading results ----------------------------------------------------------------------

    def cluster_combination(self, genes, label=None):
        """The cells of each gene's ES-CCF cluster combination, as a cells by genes 0/1 matrix."""
        if label is None:
            label = str(self.results["Secondary_Features_Label"])
        idx = self.adata.var_names.get_indexer(_str_list(genes))
        if (idx < 0).any():
            raise KeyError("genes not in the ESFS data")
        return np.asarray(sp.csc_matrix(self.adata.obsm[label])[:, idx].toarray(), dtype=np.float64)

    def ranked_genes(self, gene, n=10):
        """Genes ranked by their ESS with `gene`, most correlated first."""
        adata = self.adata
        names = np.asarray(adata.var_names)
        gene_ind = int(np.where(names == gene)[0][0])
        ess = np.asarray(adata.varm["Self_ESSs"][:, gene_ind]).ravel().astype(float)
        eps = np.asarray(adata.varm["Self_EPs"][:, gene_ind]).ravel().astype(float)
        ess[gene_ind] = -np.inf
        order = np.argsort(-ess)
        rank = np.empty(len(order), dtype=np.int64)
        rank[order] = np.arange(1, len(order) + 1)
        top = order[:int(n)]
        return {"genes": [str(x) for x in names[top]], "ess": ess[top], "ep": eps[top],
                "all_genes": [str(x) for x in names], "rank": rank, "all_ess": ess, "all_ep": eps}

    def expression(self, genes, layer="X", cells=None):
        """Values of `genes` from adata.X or a layer, as a dense cells by genes matrix."""
        adata = self.adata
        idx = adata.var_names.get_indexer(_str_list(genes))
        if (idx < 0).any():
            raise KeyError("genes not in the ESFS data")
        M = adata.X if layer == "X" else adata.layers[layer]
        M = M[:, idx]
        M = M.toarray() if sp.issparse(M) else np.asarray(M)
        return np.asarray(M, dtype=np.float64)

    def score_genes(self, genes, name, layer="Scaled_Counts", n_bins=100, ctrl_size=50,
                    random_state=0):
        """Score each cell for a gene list with Scanpy's score_genes."""
        sc.tl.score_genes(self.adata, gene_list=_str_list(genes), score_name=name,
                          layer=layer, n_bins=int(n_bins), ctrl_size=int(ctrl_size),
                          random_state=int(random_state))
        return np.asarray(self.adata.obs[name], dtype=np.float64)

    # -- saving -------------------------------------------------------------------------------

    def save(self, folder, adata=True, compression="gzip"):
        """Write the results under the file names the Python workflows use."""
        written = []
        for name, value in self.results.items():
            path = os.path.join(folder, name + ".npy")
            np.save(path, value)
            written.append(os.path.basename(path))
        if self.umap_model is not None:
            import joblib
            joblib.dump(self.umap_model, os.path.join(folder, "ES_Embedding_Model.joblib"))
            written.append("ES_Embedding_Model.joblib")
        if adata:
            esfs.write_h5ad(self.adata, os.path.join(folder, "ES_adata.h5ad"),
                            compression=compression)
            written.append("ES_adata.h5ad")
        return written

    def load_results(self, folder):
        """Read back the result files written by `save`."""
        for name in ("ESFS_Top_ESS_Genes", "ESFS_Gene_Clust_Labels", "ESFS_Gene_Embedding",
                     "ES_GSS_Genes", "ES_UMAP_Embedding", "Overclustering_Labels",
                     "ES_FMG_Marker_Genes", "ES_FMG_Chosen_Clusters", "Secondary_Features_Label"):
            path = os.path.join(folder, name + ".npy")
            if os.path.exists(path):
                self.results[name] = np.load(path, allow_pickle=True)
        path = os.path.join(folder, "ES_Embedding_Model.joblib")
        if os.path.exists(path):
            import joblib
            self.umap_model = joblib.load(path)
            if "ES_GSS_Genes" in self.results:
                self.umap_genes = _str_list(self.results["ES_GSS_Genes"])
                self.umap_log = True
        return list(self.results.keys())

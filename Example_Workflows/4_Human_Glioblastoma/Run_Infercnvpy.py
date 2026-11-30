"""Build CNV_Scores.npy, the copy number variation (CNV) score of each spot.

infercnvpy is run on the combined counts with a window of 100 genes, with gene positions from the
Ensembl GRCh38 release 111 annotation. The score of a spot is the mean of its inferred CNV profile.
The workflow notebook stores the scores in adata.obs["CNV_Scores"]. The ESFS steps do not use them.

Reads:  Data/Ravi2022_Combined.h5ad
        Data/Homo_sapiens.GRCh38.111.gtf   (Ensembl release 111, unpacked)
Writes: Outputs/CNV_Scores.npy. Move it into Data/ before running the workflow notebook.

    python Run_Infercnvpy.py
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from workflow_paths import data, result, out

import infercnvpy as cnv
import scanpy as sc
import anndata as ad

adata = ad.read_h5ad(data("Ravi2022_Combined.h5ad"))

import pandas as pd

# Load GTF using pandas
gtf = pd.read_csv(
    data("Homo_sapiens.GRCh38.111.gtf"),
    sep="\t",
    comment="#",
    header=None,
    names=[
        "seqname", "source", "feature", "start", "end",
        "score", "strand", "frame", "attribute"
    ]
)

# Filter for gene rows only
genes = gtf[gtf["feature"] == "gene"].copy()

import re

def extract_attribute(attr_str, key):
    match = re.search(f'{key} "([^"]+)"', attr_str)
    return match.group(1) if match else None

# gene_name matches adata.var_names
genes["gene_name"] = genes["attribute"].apply(lambda x: extract_attribute(x, "gene_name"))
genes["gene_id"] = genes["attribute"].apply(lambda x: extract_attribute(x, "gene_id"))


key = "gene_name"

# Filter to only those genes present in adata
genes_matched = genes[genes[key].isin(adata.var_names)].drop_duplicates(subset=key)

# Index by the gene name/id
genes_matched = genes_matched.set_index(key)

# Intersect adata.var_names and genes_matched.index
common_genes = adata.var_names.intersection(genes_matched.index)

# Assign only to the genes that match
adata.var.loc[common_genes, "chromosome"] = genes_matched.loc[common_genes, "seqname"]
adata.var.loc[common_genes, "start"] = genes_matched.loc[common_genes, "start"]
adata.var.loc[common_genes, "end"] = genes_matched.loc[common_genes, "end"]

# Ensure 'chromosome' column is string and prefixed with 'chr'
adata.var["chromosome"] = adata.var["chromosome"].astype(str)
adata.var["chromosome"] = adata.var["chromosome"].apply(lambda x: x if x.startswith("chr") else f"chr{x}")


# Run infercnv
cnv.tl.infercnv(
    adata,
    window_size=100,
)


# The score of a spot is the mean of its inferred CNV profile
adata.obs["cnv_score"] = adata.obsm["X_cnv"].mean(axis=1)
import numpy as np

CNV_Scores = np.asarray(adata.obs["cnv_score"])

np.save(out("CNV_Scores.npy"),CNV_Scores)

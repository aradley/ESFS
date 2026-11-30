"""Build Ravi2022_Combined.h5ad, the counts file the ESFS workflow starts from.

Reads the 10x Visium output of 15 glioblastoma tumours of Ravi et al. 2022 from the Dryad
repository (https://datadryad.org/dataset/doi:10.5061/dryad.h70rxwdmj). Put the Visium folders in
Data/10XVisium/, one folder per sample, as the repository provides them:

    Data/10XVisium/<sample>/outs/filtered_feature_bc_matrix.h5
    Data/10XVisium/<sample>/outs/spatial/tissue_positions_list.csv

Writes Outputs/Ravi2022_Combined.h5ad. Move it into Data/ before running the workflow notebook.

Output schema:
  X                 raw counts, spots x genes, sparse (genes are the union over tumours)
  obs["sample"]     the tumour of each spot
  obsm["spatial"]   the full-resolution pixel row and column of each spot
  obs_names         <sample>_<barcode>-<sample>

    python Compile_Data_workflow.py
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from workflow_paths import data, result, out

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc

# The Visium folders of the Dryad repository, one per sample
data_dir = data("10XVisium")

# The 15 tumours combined for the analysis
Chosen_Folders = np.array(["#UKF260_T_ST","#UKF256_TI_ST","#UKF255_T_ST","#UKF248_T_ST","#UKF243_T_ST","#UKF275_T_ST",
                           "#UKF269_T_ST","#UKF266_T_ST","#UKF262_T_ST","#UKF304_T_ST","#UKF313_T_ST","#UKF334_T_ST",
                           "#UKF242_T_ST","#UKF265_T_ST","#UKF251_T_ST"])


adatas = []

for folder in Chosen_Folders:
    # Paths to expression data and spatial metadata
    base_path = os.path.join(data_dir, folder, "outs")
    h5_path = os.path.join(base_path, "filtered_feature_bc_matrix.h5")
    spatial_path = os.path.join(base_path, "spatial", "tissue_positions_list.csv")

    # Load gene expression data
    adata = sc.read_10x_h5(h5_path)
    adata.var_names_make_unique()

    # Load spatial metadata
    spatial_df = pd.read_csv(
        spatial_path,
        header=None,
        names=["barcode", "in_tissue", "array_row", "array_col", "pxl_row_in_fullres", "pxl_col_in_fullres"]
    )
    spatial_df.set_index("barcode", inplace=True)

    # Filter spatial_df to only barcodes in adata
    spatial_df = spatial_df.loc[adata.obs_names]

    # Add spatial info to .obs
    adata.obs = adata.obs.join(spatial_df)

    # Add 2D spatial coordinates to .obsm['spatial']
    adata.obsm['spatial'] = spatial_df[["pxl_row_in_fullres", "pxl_col_in_fullres"]].values

    # Add sample identifier
    adata.obs['sample'] = folder

    # Make obs_names unique by prefixing with sample
    adata.obs_names = [f"{folder}_{bc}" for bc in adata.obs_names]

    adatas.append(adata)

# Concatenate all AnnData objects
adata_combined = adatas[0].concatenate(
    adatas[1:], 
    join='outer',
    batch_key="sample", 
    batch_categories=Chosen_Folders
)

spatial_coords = np.vstack([adata.obsm['spatial'] for adata in adatas])
adata_combined.obsm['spatial'] = spatial_coords

adata_combined.write_h5ad(out("Ravi2022_Combined.h5ad"))

# Data

Input data for the human glioblastoma workflow. The files are not part of the repository: download them into this folder. Nothing in this folder is written to by the code.

| File | Size | Source | Read by |
|------|------|--------|---------|
| `Ravi2022_Combined.h5ad` | 723 MB | [figshare](https://figshare.com/s/4e445e7fa03cc4ccd289) | `Human_Glioblastoma_Workflow.ipynb`, `Run_Infercnvpy.py`, `Comparisons/Prep_Inputs.py`, `Comparisons/Ravi2022_Scanpy_Workflow.py`, `Comparisons/Batch_Comparison_Latents.py`, `Comparisons/Step1_Ravi_Prep.py`, `Figure_Scripts/Plot_Factor_Comparison.py` |
| `CNV_Scores.npy` | 0.4 MB | [figshare](https://figshare.com/s/4e445e7fa03cc4ccd289) | `Human_Glioblastoma_Workflow.ipynb` |

`Ravi2022_Combined.h5ad` holds the raw counts of 47,999 Visium spots and 33,538 genes in `X`, the tumour of each spot in `obs["sample"]` (15 tumours) and the pixel row and column of each spot in `obsm["spatial"]`.

`CNV_Scores.npy` holds one copy number variation score per spot, in the spot order of `Ravi2022_Combined.h5ad`. The workflow notebook stores it in `adata.obs["CNV_Scores"]`. The ESFS steps do not use it.

## Building the two files from the Dryad repository

Both files can be built from the data of Ravi et al. 2022 instead of being downloaded.

| Input | Source | Read by |
|-------|--------|---------|
| `10XVisium/` | [Dryad](https://datadryad.org/dataset/doi:10.5061/dryad.h70rxwdmj): the Visium folders, one per sample | `Compile_Data_workflow.py` |
| `Homo_sapiens.GRCh38.111.gtf` | Ensembl release 111, unpacked | `Run_Infercnvpy.py` |

`Compile_Data_workflow.py` reads two files from each of 15 sample folders:

    10XVisium/<sample>/outs/filtered_feature_bc_matrix.h5
    10XVisium/<sample>/outs/spatial/tissue_positions_list.csv

The 15 samples are `#UKF242_T_ST`, `#UKF243_T_ST`, `#UKF248_T_ST`, `#UKF251_T_ST`, `#UKF255_T_ST`, `#UKF256_TI_ST`, `#UKF260_T_ST`, `#UKF262_T_ST`, `#UKF265_T_ST`, `#UKF266_T_ST`, `#UKF269_T_ST`, `#UKF275_T_ST`, `#UKF304_T_ST`, `#UKF313_T_ST` and `#UKF334_T_ST`.

1. Put the sample folders in `10XVisium/` in this folder.
2. From the folder above, run `python Compile_Data_workflow.py`. It writes `Outputs/Ravi2022_Combined.h5ad`. Move that file into this folder.
3. Put `Homo_sapiens.GRCh38.111.gtf` in this folder and run `python Run_Infercnvpy.py` (needs the Python package `infercnvpy`). It writes `Outputs/CNV_Scores.npy`. Move that file into this folder.

## Optional: the H&E images

The H&E images shown in the manuscript are the images in `<sample>/H&E/` of the same repository. `Figure_Scripts/Plot_Ravi_Figure_Panels.py` also draws an overview of the 15 tumours from `10XVisium/<sample>/outs/spatial/tissue_hires_image.png`. That overview is not a published panel, and the script skips it when `10XVisium/` is not in this folder.

# Data

Input data for the mouse neural tube workflow. Download both files from the [figshare record](https://figshare.com/s/4e445e7fa03cc4ccd289) of the manuscript and put them in this folder. Nothing is ever written here.

| File | Size | Contents |
|------|------|----------|
| `Delile2019_Raw_Counts.h5ad` | 146 MB | Raw counts of the Delile et al. 2019 scRNA-seq dataset, 25,135 cells by 19,179 genes, with the cell annotations listed below |
| `Delile2019_Knowledge_Matrix_Genes.npy` | 60 kB | 829 gene names. The workflow notebook marks them on the gene embedding. They take no part in any calculation |

Cell annotations (`obs` columns) of `Delile2019_Raw_Counts.h5ad`:

| Column | Contents |
|--------|----------|
| `Delile_cell_type` | Progenitor or neuron, from Delile et al. 2019 |
| `Delile_domains` | Dorsoventral domain, from Delile et al. 2019. `Null_Domain` marks cells without one |
| `timepoint` | Embryonic day, 8.5 to 13.5 |
| `Radley_cell_class` | Neural Progenitor Cells, Neurons or Non-CNS. Written by `Comparisons/Make_Cell_Class_Labels.py` |
| `Radley_domains`, `This_Paper_Reannoations` | Domain annotations made for the manuscript. They come with the data |

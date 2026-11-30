"""Interneuron domain labels for every cell, from the output of Neuron_Spatial_Domains.py. The
reference labels of the neuron neighbourhood purity comparison
(Plot_Neuron_Domain_Coherence.py).

Neuron_Spatial_Domains.py labels the neurons only and saves the labels in neuron order. This
script puts them in the cell order of the counts matrix. A cell that is not a neuron is
labelled "N/A". In the saved ES_adata.h5ad the same labels are the obs column
Radley_interneuron_domains.

Output: Outputs/Interneuron_Domain_Labels.csv   one row per cell, in the cell order of the
                                                counts matrix (cell, Radley_interneuron_domains)
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from workflow_paths import data, result, out
import numpy as np
import pandas as pd
import anndata as ad

NOT_A_NEURON = "N/A"

A = ad.read_h5ad(data("Delile2019_Raw_Counts.h5ad"), backed="r")
Cells = np.asarray(A.obs_names).astype(str)
A.file.close()

Neuron_Labels = np.load(result("Neuron_Spatial_Domain_Labels.npy"), allow_pickle=True).astype(str)
Neuron_Cells = np.load(result("Neuron_Spatial_Domain_Cells.npy"), allow_pickle=True).astype(str)
assert len(Neuron_Labels) == len(Neuron_Cells) == len(set(Neuron_Cells))
assert set(Neuron_Cells) <= set(Cells), "a labelled neuron is not in the counts matrix"

Label_Of = dict(zip(Neuron_Cells, Neuron_Labels))
Labels = np.array([Label_Of.get(c, NOT_A_NEURON) for c in Cells])

pd.DataFrame({"cell": Cells, "Radley_interneuron_domains": Labels}).to_csv(
    out("Interneuron_Domain_Labels.csv"), index=False)

print(f"wrote Interneuron_Domain_Labels.csv: {len(Neuron_Cells)} neurons labelled, "
      f"{int((Labels == NOT_A_NEURON).sum())} other cells marked {NOT_A_NEURON}")

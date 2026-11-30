"""Progenitor domain labels from the Delile et al. 2019 annotation. The reference labels of the
progenitor neighbourhood purity comparison (Plot_Progenitor_Domain_Coherence.py).

Each cell of class "Neural Progenitor Cells" (obs column Radley_cell_class, written by
Make_Cell_Class_Labels.py) takes the progenitor domain that corresponds to its Delile et al.
domain label (obs column Delile_domains):

    RP -> RP      dI1 ... dI6 -> dp1 ... dp6      V0 -> p0      V1 -> p1      V2 -> p2
    MN -> pMN     V3 -> p3                        FP -> FP

Progenitors without a Delile et al. domain (Null_Domain) and all cells of the other two classes
are labelled "Not a progenitor".

Output: Outputs/Delile_Progenitor_Domains.csv   one row per cell, in the cell order of the
                                                counts matrix (cell, Delile_progenitor_domains)
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from workflow_paths import data, result, out
import numpy as np
import pandas as pd
import anndata as ad

PROGENITOR_CLASS = "Neural Progenitor Cells"
UNASSIGNED = "Not a progenitor"
### Delile et al. domain -> progenitor domain, dorsal to ventral
TO_PROGENITOR = {"RP": "RP", "dI1": "dp1", "dI2": "dp2", "dI3": "dp3", "dI4": "dp4",
                 "dI5": "dp5", "dI6": "dp6", "V0": "p0", "V1": "p1", "V2": "p2", "MN": "pMN",
                 "V3": "p3", "FP": "FP"}

A = ad.read_h5ad(data("Delile2019_Raw_Counts.h5ad"), backed="r")
Cells = np.asarray(A.obs_names).astype(str)
Cls = np.asarray(A.obs["Radley_cell_class"]).astype(str)
Dom = np.asarray(A.obs["Delile_domains"]).astype(str)
A.file.close()

Labels = np.array([TO_PROGENITOR.get(d, UNASSIGNED) if c == PROGENITOR_CLASS else UNASSIGNED
                   for d, c in zip(Dom, Cls)])

pd.DataFrame({"cell": Cells, "Delile_progenitor_domains": Labels}).to_csv(
    out("Delile_Progenitor_Domains.csv"), index=False)

print(f"wrote Delile_Progenitor_Domains.csv: {int((Labels != UNASSIGNED).sum())} of "
      f"{int((Cls == PROGENITOR_CLASS).sum())} progenitors placed in a domain")
for d in list(TO_PROGENITOR.values()) + [UNASSIGNED]:
    print(f"  {d:16s} n = {int((Labels == d).sum()):6d}")

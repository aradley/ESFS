"""The Seurat and Scanpy cell embeddings, coloured by the Delile et al. 2019 domain labels.

The panel code is that of the embedding panels in Mouse_Neural_Tube_Plotting.ipynb -- same
figure size, dpi, palette, marker size, group order and axis handling. Each panel is drawn on
its own embedding:

    Seurat_Embedding_Domains.png   Seurat_umap_coordinates_ESFSMatched.csv
    Scanpy_Embedding_Domains.png   Scanpy_UMAP_ESFSMatched.npy

Those two embeddings come from Comparisons/Export_ESFSMatched_UMAP.R and .py, which run each
default workflow's UMAP with the ESFS workflow's n_neighbors (50) and min_dist (0.3) and nothing
else altered.

Output: Outputs/Figure_Panels/Seurat_Embedding_Domains.png, Scanpy_Embedding_Domains.png
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from workflow_paths import data, result, out
import numpy as np
import pandas as pd
import anndata as ad
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import plotly.express as px

PANEL_SIZE = (2.33, 2.33)
PANEL_DPI = 600
PANEL_TITLE_SIZE = 9.5

Colours = px.colors.qualitative.Dark24
Colours.remove('#222A2A')
plt.rcParams['axes.prop_cycle'] = plt.cycler(color=Colours)
Colours = np.asarray(Colours)


def panel_path(name):
    return out("Figure_Panels", name + ".png")


def save_panel(name):
    plt.xticks([]); plt.yticks([])
    plt.subplots_adjust(0.02, 0.02, 0.98, 0.9)
    plt.savefig(panel_path(name), dpi=PANEL_DPI, bbox_inches="tight")
    plt.close()


def embedding_panel(Embedding, Values, Title, Name, Order=None):
    plt.figure(figsize=PANEL_SIZE)
    plt.title(Title, fontsize=PANEL_TITLE_SIZE)
    Groups = Order if Order is not None else np.unique(Values)
    for Group in Groups:
        Inds = np.where(Values == Group)[0]
        if Inds.shape[0] == 0:
            continue
        plt.scatter(Embedding[Inds, 0], Embedding[Inds, 1], s=0.5, linewidths=0,
                    label=str(Group))
    save_panel(Name)


adata = ad.read_h5ad(data("Delile2019_Raw_Counts.h5ad"), backed="r")
Domain = np.asarray(adata.obs["Delile_domains"])
Cell_Names = np.asarray(adata.obs_names).astype(str)

Seurat_Coords = pd.read_csv(result("Seurat_umap_coordinates_ESFSMatched.csv"))
assert np.array_equal(np.asarray(Seurat_Coords["cell"]).astype(str), Cell_Names)
Seurat_Embedding = np.asarray(Seurat_Coords[["umap_1", "umap_2"]])

Scanpy_Embedding = np.load(result("Scanpy_UMAP_ESFSMatched.npy"))
Scanpy_Cell_Names = np.load(result("Scanpy_Cell_Names.npy"), allow_pickle=True)
assert np.array_equal(np.asarray(Scanpy_Cell_Names).astype(str), Cell_Names)

for Embedding, Title, Name in [
        (Seurat_Embedding, "Seurat embedding", "Seurat_Embedding_Domains"),
        (Scanpy_Embedding, "Scanpy embedding", "Scanpy_Embedding_Domains")]:
    embedding_panel(Embedding, Domain, Title, Name)
    print("written:", os.path.basename(panel_path(Name)))

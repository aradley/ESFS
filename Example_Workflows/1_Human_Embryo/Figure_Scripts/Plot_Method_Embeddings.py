"""The Seurat, Scanpy and ESFS embeddings, coloured by dataset and by timepoint.

    Method_Embedding_Seurat.png                 Seurat
    Method_Embedding_Scanpy.png                 Scanpy
    Method_Embedding_Seurat_IntegrateData.png   Seurat with IntegrateData
    Method_Embedding_Scanpy_Harmony.png         Scanpy with Harmony
    Method_Embedding_ESFS.png                   ESFS

Each embedding is also written coloured by timepoint, as <name>_Timepoints.png.

Panel format, shared with Human_Embryo_Plotting.ipynb: PANEL_SIZE (2.33, 2.33), PANEL_DPI 600,
PANEL_TITLE_SIZE 9.5, no ticks, subplots_adjust(0.02, 0.02, 0.98, 0.9), bbox_inches="tight", s=1
markers, Zhou2019 drawn at zorder=-1, and each panel keeps its own axis limits.

Datasets take plotly Dark24 minus '#222A2A' in alphabetical order, and timepoints use
TIMEPOINT_COLOURS in developmental order. TIMEPOINT_ORDER starts at E3, so E2 cells are not drawn
in the timepoint panels.

Reads   Comparison_Embeddings.npz, ES_UMAP_Embedding.npy
Writes  Figure_Panels/<name>.png and Figure_Panels/<name>_Timepoints.png for the five embeddings above
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from workflow_paths import data, result, out
import os, warnings
import numpy as np
warnings.filterwarnings("ignore")
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

PANEL_SIZE, PANEL_DPI, PANEL_TITLE_SIZE = (2.33, 2.33), 600, 9.5
DARK24_NO_BLACK = ["#2E91E5", "#E15F99", "#1CA71C", "#FB0D0D", "#DA16FF", "#B68100",
                   "#750D86", "#EB663B", "#511CFB", "#00A08B", "#FB00D1", "#FC0080",
                   "#B2828D", "#6C7C32", "#778AAE", "#862A16", "#A777F1", "#620042",
                   "#1616A7", "#DA60CA", "#6C4516", "#0D2A63", "#AF0038"]
TIMEPOINT_ORDER = np.array(["E3","E4","E5","E6","E7","E8","E9","E10","E12","E14"])
TIMEPOINT_COLOURS = np.array(['#e6194b','#3cb44b','#ffe119','#4363d8','#f58231','#911eb4',
                              '#46f0f0','#f032e6','#bcf60c','#fabebe','#008080'])

Z = np.load(result("Comparison_Embeddings.npz"), allow_pickle=True)
ds = Z["dataset"].astype(str); tp = Z["timepoint"].astype(str)
uds = sorted(set(ds))
DSCOL = {d: DARK24_NO_BLACK[i % len(DARK24_NO_BLACK)] for i, d in enumerate(uds)}
# Titles match the labels of the barplots of Plot_Batch_Metric_Barplots.py:
# method name on the first line, configuration bracketed on the second. The two lines need
# different sizes (the longest bracket is 44 characters and will not fit a 2.33 in panel at
# the title size), and one Text object carries one size, so they are drawn separately.
PANELS = [("ESFS",              "ESFS",   "(750 HVG + ESS Gene Filter + Correlation)",       "Method_Embedding_ESFS"),
          ("Seurat",            "Seurat", "(3000 HVG + PCA + Euclidean)",                    "Method_Embedding_Seurat"),
          ("Scanpy",            "Scanpy", "(3000 HVG + PCA + Euclidean)",                    "Method_Embedding_Scanpy"),
          ("Seurat_Integrated", "Seurat", "(3000 HVG + PCA + Euclidean + IntegrateData)",    "Method_Embedding_Seurat_IntegrateData"),
          ("Scanpy_Integrated", "Scanpy", "(3000 HVG + PCA + Euclidean + Harmony)",          "Method_Embedding_Scanpy_Harmony")]
SUB_FS = 6.0   # bracket line; sized so the longest one fits the 2.33 in panel width

# The ESFS panel is the saved cell embedding of the workflow, not one of the comparison embeddings.
ESFS_UMAP = np.load(result("ES_UMAP_Embedding.npy"))


def title_two_line(head, tail):
    plt.title(head, fontsize=PANEL_TITLE_SIZE, fontweight="bold", pad=13)
    plt.gca().text(0.5, 1.015, tail, transform=plt.gca().transAxes,
                   ha="center", va="bottom", fontsize=SUB_FS)


def finish(name):
    plt.xticks([]); plt.yticks([])
    plt.subplots_adjust(0.02, 0.02, 0.98, 0.9)
    plt.savefig(out("Figure_Panels", name + ".png"), dpi=PANEL_DPI, bbox_inches="tight")
    plt.close()
    print(f"  wrote Outputs/Figure_Panels/{name}.png")


for key, head, tail, name in PANELS:
    if key == "ESFS":
        X = ESFS_UMAP
    else:
        k = f"umap_{key}"
        if k not in Z.files:
            print(f"  SKIPPED {name}: {k} absent"); continue
        X = Z[k]
    plt.figure(figsize=PANEL_SIZE); title_two_line(head, tail)
    for d in uds:
        m = ds == d
        plt.scatter(X[m, 0], X[m, 1], s=1, linewidths=0, color=DSCOL[d],
                    label=d, zorder=-1 if d == "Zhou2019" else 1)
    finish(name)
    plt.figure(figsize=PANEL_SIZE); title_two_line(head, tail)
    for i, t in enumerate(TIMEPOINT_ORDER):
        m = tp == t
        if m.sum() == 0: continue
        plt.scatter(X[m, 0], X[m, 1], s=1, linewidths=0, c=TIMEPOINT_COLOURS[i], label=t)
    finish(name + "_Timepoints")

"""The embedding of every condition coloured by dataset, in the panel format of the method embeddings.

One panel is written per condition, as Condition_Embedding_<condition>.png, where <condition> is the
condition's name without its number. For example:

    Condition_Embedding_seurat750_raw_pca.png   Seurat, 750 HVG
    Condition_Embedding_scanpy750_raw_pca.png   Scanpy, 750 HVG
    Condition_Embedding_seurat750_ESS_pca.png   Seurat, 750 HVG with ES batch gene filtering
    Condition_Embedding_scanpy750_ESS_pca.png   Scanpy, 750 HVG with ES batch gene filtering

Panel format, shared with Human_Embryo_Plotting.ipynb:
    PANEL_SIZE = (2.33, 2.33) inches, PANEL_DPI = 600
    no ticks; axis limits padded by 3% of the embedding's range
    plt.subplots_adjust(0.02, 0.02, 0.98, 0.9); savefig(bbox_inches="tight")
    s=1 markers; Zhou2019 drawn at zorder=-1 so the largest study sits underneath
    colours = plotly Dark24 minus '#222A2A', assigned in alphabetical dataset order
    the legend is not on the panel; it is saved separately as Dataset_Legend.png

Reads   UMAPs.npz
Writes  Figure_Panels/Condition_Embedding_<condition>.png (ten conditions), Figure_Panels/Dataset_Legend.png
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from workflow_paths import data, result, out
import os, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

PANEL_SIZE, PANEL_DPI = (2.33, 2.33), 600
DARK24_NO_BLACK = ["#2E91E5", "#E15F99", "#1CA71C", "#FB0D0D", "#DA16FF", "#B68100",
                   "#750D86", "#EB663B", "#511CFB", "#00A08B", "#FB00D1", "#FC0080",
                   "#B2828D", "#6C7C32", "#778AAE", "#862A16", "#A777F1", "#620042",
                   "#1616A7", "#DA60CA", "#6C4516", "#0D2A63", "#AF0038"]
# Titles match the method embeddings and the barplot labels: bold method name, then the
# configuration bracketed beneath at a smaller size. The two lines need different sizes (the
# longest bracket is 45 characters and does not fit a 2.33 in panel at the title size) and one
# Text object carries one size, so they are drawn separately.
PANEL_TITLE_SIZE, SUB_FS = 9.5, 6.0
TITLES = {
 "1_scanpy750_ESS_corr":     ("ESFS",   "(750 HVG + ESS Gene Filter + Correlation)"),
 "2_scanpy750_raw_corr":     ("Scanpy", "(750 HVG + Correlation)"),
 "3_scanpy750_raw_pca":      ("Scanpy", "(750 HVG + PCA + Euclidean)"),
 "4_scanpy750_ESS_pca":      ("Scanpy", "(750 HVG + ESS Gene Filter + PCA + Euclidean)"),
 "5_seurat750_raw_pca":      ("Seurat", "(750 HVG + PCA + Euclidean)"),
 "6_seurat750_ESS_pca":      ("Seurat", "(750 HVG + ESS Gene Filter + PCA + Euclidean)"),
 "7_scanpy3000_default":     ("Scanpy", "(3000 HVG + PCA + Euclidean)"),
 "8_seurat3000_default":     ("Seurat", "(3000 HVG + PCA + Euclidean)"),
 "9_scanpy3000_harmony":     ("Scanpy", "(3000 HVG + PCA + Euclidean + Harmony)"),
 "10_seurat3000_integrated": ("Seurat", "(3000 HVG + PCA + Euclidean + IntegrateData)"),
}

U = np.load(result("UMAPs.npz"), allow_pickle=True)
ds = U["dataset"].astype(str)
uds = sorted(set(ds))
DSCOL = {d: DARK24_NO_BLACK[i % len(DARK24_NO_BLACK)] for i, d in enumerate(uds)}
tags = sorted([k for k in U.files if k not in ("cells", "dataset", "timepoint")],
              key=lambda t: int(t.split("_")[0]))

for tag in tags:
    X = U[tag]
    # the 3% padding rule of the plotting notebook, applied to each embedding's own extent so that no
    # condition is cropped by limits derived from a different embedding
    xp, yp = 0.03 * np.ptp(X[:, 0]), 0.03 * np.ptp(X[:, 1])
    plt.figure(figsize=PANEL_SIZE)
    head, tail = TITLES[tag]
    plt.title(head, fontsize=PANEL_TITLE_SIZE, fontweight="bold", pad=13)
    plt.gca().text(0.5, 1.015, tail, transform=plt.gca().transAxes,
                   ha="center", va="bottom", fontsize=SUB_FS)
    for d in uds:
        m = ds == d
        z = -1 if d == "Zhou2019" else 1
        plt.scatter(X[m, 0], X[m, 1], s=1, linewidths=0, color=DSCOL[d], zorder=z)
    plt.xticks([]); plt.yticks([])
    plt.xlim([X[:, 0].min() - xp, X[:, 0].max() + xp])
    plt.ylim([X[:, 1].min() - yp, X[:, 1].max() + yp])
    plt.subplots_adjust(0.02, 0.02, 0.98, 0.9)
    panel = "Condition_Embedding_" + tag.split("_", 1)[1] + ".png"     # the tag without its condition number
    plt.savefig(out("Figure_Panels", panel), dpi=PANEL_DPI, bbox_inches="tight"); plt.close()
    print(f"  wrote Outputs/Figure_Panels/{panel}")

# the shared dataset legend
plt.figure(figsize=(4, 2))
for d in uds:
    plt.scatter([], [], s=20, color=DSCOL[d], label=d)
plt.legend(markerscale=1.5, fontsize=8, ncol=2, loc="center", frameon=False)
plt.axis("off")
plt.savefig(out("Figure_Panels", "Dataset_Legend.png"), dpi=PANEL_DPI, bbox_inches="tight")
plt.close()
print("  wrote Outputs/Figure_Panels/Dataset_Legend.png")

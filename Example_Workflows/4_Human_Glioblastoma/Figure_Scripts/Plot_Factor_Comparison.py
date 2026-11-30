"""Factor comparison: the tumour-specific marker gene grid drawn from cNMF factors or Hotspot modules
instead of genes.

Each of the tumour-specific marker genes is replaced by the module/factor that best matches it, and
the 4x4 grid is drawn exactly as the expression grid is -- the workflow notebook's
plot_gene_spatial_embedding, same tumours, marker sizes, figure size, 600 dpi, and the same colour
for each slot as the gene it stands for -- so the factor grids line up panel by panel with the
expression grid (Tumour_Marker_Genes/Tumour_Marker_Genes_4x4.png, written by the last cell of
Human_Glioblastoma_Workflow.ipynb).

  gene lists, colours   read from that cell of Human_Glioblastoma_Workflow.ipynb
                        (Marker_Gene_Tumours, Marker_Gene_Lists, Marker_Gene_Colours), so these
                        grids always use the genes the expression grid uses
  matching              the module/factor with the highest Pearson correlation between its per-spot
                        score and the gene's log2(raw count + 1) (Ravi2022_Combined.h5ad), over the
                        spots the method kept
  drawing               the matched score in the panel function's smoothed slot, clipped at 0
                        (Hotspot scores are signed; the clip is rendering only, the matching uses
                        the signed scores), spots the method dropped set to 0. Each slot is named
                        "<gene>><module>", so two genes matched to one module stay separate slots
                        -- and the second never wins a spot, which is the merging being shown.

  python Figure_Scripts/Plot_Factor_Comparison.py --method cnmf_k7          cNMF, 7 factors
  python Figure_Scripts/Plot_Factor_Comparison.py --method hotspot_esgss    Hotspot

Reads:  Data/Ravi2022_Combined.h5ad; ravi_cnmf_usage_k7.csv (Step3b_cNMF_Resume.py) or
        Hotspot_ESGSS/ravi_hotspot_scores_esgss894.csv (Hotspot_ESGSS.py)
Writes: Outputs/Figure_Panels/Factor_Comparison_<method>/  the 16 panels and Factor_Comparison_4x4.png
        Outputs/Factor_Comparison_<method>/matches.csv     gene, module, correlation
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from workflow_paths import data, result, out
import ast
import json
import argparse
import numpy as np
import pandas as pd
import scipy.sparse as sp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import Spatial_Panel_Functions as S

NOTEBOOK = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "Human_Glioblastoma_Workflow.ipynb")
RAW = data("Ravi2022_Combined.h5ad")
METHODS = {
    "cnmf_k7": ("cNMF, k = 7 (stability)", result("ravi_cnmf_usage_k7.csv")),
    "hotspot_esgss": ("Hotspot, 894-gene ES-GSS graph", result("Hotspot_ESGSS", "ravi_hotspot_scores_esgss894.csv")),
}


def notebook_marker_genes():
    """Marker_Gene_Tumours, Marker_Gene_Lists and Marker_Gene_Colours, as literals, from the notebook cell that
    defines the tumour-specific marker genes."""
    nb = json.load(open(NOTEBOOK))
    src = ["".join(c["source"]) for c in nb["cells"] if "Marker_Gene_Lists = {" in "".join(c["source"])]
    assert len(src) == 1, "the notebook should hold exactly one cell that defines Marker_Gene_Lists"
    out = {}
    for name in ["Marker_Gene_Tumours", "Marker_Gene_Lists", "Marker_Gene_Colours"]:
        i = src[0].index(name + " = {") + len(name + " = ")
        depth = 0
        for j in range(i, len(src[0])):
            depth += {"{": 1, "}": -1}.get(src[0][j], 0)
            if depth == 0:
                break
        ### the literal as written; the tumour names themselves start with "#", so no comment stripping
        out[name] = ast.literal_eval(src[0][i:j + 1])
    return out


def raw_logcounts(genes):
    import anndata as ad
    B = ad.read_h5ad(RAW, backed="r")
    cells = np.asarray(B.obs_names).astype(str)
    X = B[:, list(genes)].X
    X = np.asarray(X.todense() if sp.issparse(X) else X, dtype=np.float64)
    out = dict(cells=cells, logc=dict(zip(genes, np.log2(X + 1).T)),
               sample=np.asarray(B.obs["sample"]).astype(str), spatial=np.asarray(B.obsm["spatial"]))
    B.file.close()
    return out


def match(M, R, genes):
    """Closest module to each gene by correlation on the raw signed scores, over shared spots."""
    shared = M.index.intersection(pd.Index(R["cells"]))
    V = M.loc[shared].values.astype(float)
    Vc = V - V.mean(0, keepdims=True); Vn = np.linalg.norm(Vc, axis=0)
    pos = pd.Index(R["cells"]).get_indexer(shared)
    hits = {}
    for g in genes:
        e = R["logc"][g][pos]; e = e - e.mean()
        r = (e @ Vc) / np.maximum(np.linalg.norm(e) * Vn, 1e-12)
        i = int(np.argmax(r))
        hits[g] = (str(M.columns[i]), float(r[i]))
    return hits, shared


def main(method):
    label, path = METHODS[method]
    sub = f"Factor_Comparison_{method}"
    cfg = notebook_marker_genes()
    lists = cfg["Marker_Gene_Lists"]
    genes = list(dict.fromkeys(g for l in lists.values() for g in l))
    M = pd.read_csv(path, index_col=0)
    M.index = M.index.astype(str)
    R = raw_logcounts(genes)
    hits, shared = match(M, R, genes)
    pd.DataFrame([dict(gene=g, module=m, r=round(r, 4)) for g, (m, r) in hits.items()]).to_csv(out(sub, "matches.csv"), index=False)
    print(f"{label}: {M.shape[1]} modules over {len(shared)} of {len(R['cells'])} spots", flush=True)
    for g, (m, r) in hits.items():
        print(f"  {g:>8} -> {m:>4}  r = {r:.3f}", flush=True)
    ### slots in the expression figure's colour order, each named gene>module
    master = [g for g in cfg["Marker_Gene_Colours"] if g in genes]
    slot = {g: f"{g}>{hits[g][0]}" for g in master}
    colours = np.array([cfg["Marker_Gene_Colours"][g] for g in master], dtype=object)
    pos = pd.Index(R["cells"]).get_indexer(shared)
    X = np.zeros((len(R["cells"]), len(master)), dtype=np.float32)
    for j, g in enumerate(master):
        X[pos, j] = np.clip(M.loc[shared, hits[g][0]].values.astype(np.float32), 0, None)
    import anndata as ad
    A = ad.AnnData(X=sp.csr_matrix(X), obs=pd.DataFrame({"sample": R["sample"]}, index=R["cells"]),
                   var=pd.DataFrame(index=[slot[g] for g in master]))
    A.layers["Smoothed_Expression"] = X
    A.obsm["spatial"] = R["spatial"]
    from PIL import Image
    rows = []
    for t, msize in cfg["Marker_Gene_Tumours"].items():
        row = []
        for j, lt in enumerate(cfg["Marker_Gene_Tumours"], start=1):
            arr = np.array([slot[g] if g in lists[lt] else None for g in master], dtype=object)
            S.plot_gene_spatial_embedding(sample=t, genes=arr, adata=A, colours=colours, smoothed=True,
                                          marker_size=msize, figsize=S.FIGSIZE)
            F = out("Figure_Panels", sub, f"{t.strip('#')}_Gene_List_{j}.png")
            plt.savefig(F, dpi=600, bbox_inches="tight", facecolor="black")
            plt.close("all")
            row.append(Image.open(F).convert("RGB"))
        rows.append(row)
    W = max(im.width for r in rows for im in r); H = max(im.height for r in rows for im in r)
    grid = Image.new("RGB", (W * len(rows), H * len(rows)), "black")
    for i, r in enumerate(rows):
        for j, im in enumerate(r):
            grid.paste(im, (j * W + (W - im.width) // 2, i * H + (H - im.height) // 2))
    grid.save(out("Figure_Panels", sub, "Factor_Comparison_4x4.png"))
    print("written: Outputs/Figure_Panels/" + sub, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True, choices=list(METHODS))
    main(ap.parse_args().method)

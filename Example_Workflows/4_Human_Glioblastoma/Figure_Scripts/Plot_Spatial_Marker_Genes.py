"""ES-FMG marker genes with spatially restricted expression in one tumour.

For each of four tumours the script takes a list of genes of interest (TUMOURS below) and finds,
for each gene, the ES-FMG marker gene with the most similar spatial pattern in that tumour:

  1. every gene of interest that is itself among the ES-FMG genes (ES_FMG_Marker_Genes.npy) is kept
  2. SPATIAL PATTERN SIMILARITY: each gene as the panels draw it (log2(X + 1), clipped at its 97.5th
     percentile in the tumour), averaged over each spot and its two rings of hexagonal neighbours
     (Spatial_Panel_Functions.smoother), so regional pattern is compared and not spot noise;
     similarity is the Pearson r of these maps
  3. ASSIGNMENT: linear_sum_assignment over the genes to replace x the ES-FMG genes not kept, so no
     ES-FMG gene stands in for two genes of interest

The genes shown in the published panels were then chosen by eye from these matches. The --drop and
--use arguments record those choices:

  python Figure_Scripts/Plot_Spatial_Marker_Genes.py --tumour UKF269 --drop PTN NDRG1
  python Figure_Scripts/Plot_Spatial_Marker_Genes.py --tumour UKF334 --use MT1G=MT1E
  python Figure_Scripts/Plot_Spatial_Marker_Genes.py --tumour UKF243 --drop CHRNA1 ITM2A
  python Figure_Scripts/Plot_Spatial_Marker_Genes.py --tumour UKF313 --rows 2

Outputs, Outputs/Figure_Panels/Spatial_Marker_Genes_<tumour>/ (matches.csv goes to
Outputs/Spatial_Marker_Genes_<tumour>/):
  Matched_Genes_without_<genes>.png  with --drop: the matched genes with those left out, in two rows
  Matched_Genes_with_<genes>.png     with --use GENE=NEW: NEW (an ES-FMG gene) in place of the rule's
                                     match for gene of interest GENE; matches.csv stays the rule's
  Matched_Genes_<n>rows.png          with --rows n: the matched genes in n rows, each gene panel the
                                     same 5 in as always, so 2 rows match the height of the two-row
                                     --drop panels
  matches.csv                        gene of interest, ES-FMG gene, kept or replaced, r, next candidates
  With none of the three options:
  Matched_Genes.png                  the matched genes, each in the place of its gene of interest
                                     (bwr, 97.5% clip, black)
  Genes_Of_Interest.png              the genes of interest, drawn the same way
  Replacements.png                   each replaced gene above its match, r in the titles

Reads:  ES_adata.h5ad (X, obs and spatial coordinates, through Spatial_Panel_Functions.load) and
        ES_FMG_Marker_Genes.npy
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from workflow_paths import data, result, out
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import linear_sum_assignment
import Spatial_Panel_Functions as S

### tumour -> (sample name, its genes of interest in order, gene panels per row)
TUMOURS = {
    "UKF269": ("#UKF269_T_ST", ["SAA1", "HAMP", "EDNRB", "SEC61G", "IFITM3", "GFAP", "GSN", "RNASE1", "STMN1", "NPAS4"], 5),
    "UKF334": ("#UKF334_T_ST", ["GFAP", "MT1G", "SNAP25", "DBI", "CD99", "CD9", "VEGFA", "LGALS3"], 4),
    "UKF243": ("#UKF243_T_ST", ["RPL28", "VEGFA", "NDRG1", "DBI", "GFAP", "HOPX", "HBA2", "MT1G", "SNAP25", "NDUFA4"], 5),
    "UKF313": ("#UKF313_T_ST", ["IGFBP2", "IFITM3", "HMGN2", "NDRG1", "MALAT1", "MT1G"], 6),
}


def grid(tumour, genes, titles, sample, spatial, cols, path, n_cols=5, title_fs=None):
    """One panel per gene of one tumour: log2(X + 1) clipped at its 97.5th percentile, bwr, on black."""
    m = sample == tumour
    x, y = spatial[m][:, 1], spatial[m][:, 0]
    n_rows = int(np.ceil(len(genes) / n_cols))
    fig, axs = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 5 * n_rows), squeeze=False)
    fig.patch.set_facecolor("black")
    for ax, g, ttl in zip(axs.ravel(), genes, titles):
        e = np.log2(cols[g][m] + 1)
        e = np.clip(e, 0, np.percentile(e, 97.5))
        ax.set_facecolor("black")
        sc_ = ax.scatter(x, y, c=e, cmap="bwr", s=10, edgecolor="none")
        ax.set_xlim(x.min(), x.max()); ax.set_ylim(y.min(), y.max()); ax.invert_yaxis()
        ax.set_aspect("equal", adjustable="box"); ax.axis("off")
        ax.set_title(ttl, color="white", fontsize=16)
        cb = fig.colorbar(sc_, ax=ax, orientation="vertical", fraction=0.046, pad=0.02)
        cb.set_label(g, color="white", fontsize=10)
        cb.ax.yaxis.set_tick_params(color="white")
        plt.setp(cb.ax.yaxis.get_ticklabels(), color="white", fontsize=8)
    for ax in axs.ravel()[len(genes):]:
        ax.axis("off")
    ### a 32 pt title, smaller on grids too narrow for it
    plt.suptitle(f"Spatial Expression of Selected Genes in Sample '{tumour}'", fontsize=title_fs or min(32, 7 * n_cols),
                 color="white")
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(path, dpi=200, facecolor="black")
    plt.close(fig)


def main(tumour="UKF269", drop=(), use=(), n_rows=None):
    TUMOUR, INTEREST, NCOL = TUMOURS[tumour]
    SUB = f"Spatial_Marker_Genes_{tumour}"
    fmg = list(np.load(result("ES_FMG_Marker_Genes.npy"), allow_pickle=True).astype(str))
    keep = [g for g in INTEREST if g in fmg]
    repl = [g for g in INTEREST if g not in fmg]
    cand = [g for g in fmg if g not in keep]
    print(f"{tumour} ({TUMOUR}): keep {keep}; replace {repl}; {len(cand)} candidates", flush=True)
    spots, sample, spatial, cols = S.load(sorted(set(INTEREST) | set(fmg)))
    m = sample == TUMOUR
    W, _ = S.smoother(spatial[m])
    sm = {g: W @ S.panel_values(cols[g][m]) for g in cols}

    def corr(a, b):
        a = a - a.mean(); b = b - b.mean(); d = np.sqrt((a @ a) * (b @ b))
        return float(a @ b / d) if d > 0 else 0.0

    score = np.array([[corr(sm[g], sm[c]) for c in cand] for g in repl])
    r, c = linear_sum_assignment(-score)
    new = {g: g for g in keep}
    new.update({repl[i]: cand[j] for i, j in zip(r, c)})
    rows = []
    for g in INTEREST:
        if g in keep:
            rows.append(dict(gene_of_interest=g, esfmg_gene=g, status="kept", r=1.0, next_candidates=""))
        else:
            i = repl.index(g); o = np.argsort(-score[i])
            rows.append(dict(gene_of_interest=g, esfmg_gene=new[g], status="replaced", r=round(score[i, cand.index(new[g])], 3),
                             next_candidates="; ".join(f"{cand[k]} {score[i, k]:.2f}" for k in o[:4] if cand[k] != new[g])))
    M = pd.DataFrame(rows); M.to_csv(out(SUB, "matches.csv"), index=False)
    print(M.to_string(index=False), flush=True)

    genes = [new[g] for g in INTEREST]
    if n_rows:
        ### the title at the size the four-per-row panels use (min(32, 7 * 4)), so panels placed side by side match
        grid(TUMOUR, genes, genes, sample, spatial, cols, out("Figure_Panels", SUB, f"Matched_Genes_{n_rows}rows.png"),
             n_cols=int(np.ceil(len(genes) / n_rows)), title_fs=28)
        print("written: Outputs/Figure_Panels/" + SUB, flush=True)
        return
    if use:
        swap = dict(u.split("=") for u in use)
        for old, g in swap.items():
            assert old in repl, f"{old} is not a replaced gene of tumour {tumour}: {repl}"
            assert g in cand, f"{g} is not an ES-FMG gene available to tumour {tumour}"
            assert g not in genes or new[old] == g, f"{g} is already among the genes of tumour {tumour}"
            print(f"{old}: {new[old]} (rule, r = {score[repl.index(old), cand.index(new[old])]:.3f}) -> "
                  f"{g} (r = {score[repl.index(old), cand.index(g)]:.3f})", flush=True)
        genes = [swap.get(g, new[g]) for g in INTEREST]
        grid(TUMOUR, genes, genes, sample, spatial, cols, out("Figure_Panels", SUB, f"Matched_Genes_with_{'_'.join(swap.values())}.png"),
             n_cols=NCOL)
        print("written: Outputs/Figure_Panels/" + SUB, flush=True)
        return
    if drop:
        assert all(g in genes for g in drop), f"not in the panel: {[g for g in drop if g not in genes]}"
        kept = [g for g in genes if g not in drop]
        grid(TUMOUR, kept, kept, sample, spatial, cols, out("Figure_Panels", SUB, f"Matched_Genes_without_{'_'.join(drop)}.png"),
             n_cols=int(np.ceil(len(kept) / 2)))
        print("written: Outputs/Figure_Panels/" + SUB, flush=True)
        return
    grid(TUMOUR, genes, genes, sample, spatial, cols, out("Figure_Panels", SUB, "Matched_Genes.png"), n_cols=NCOL)
    grid(TUMOUR, INTEREST, INTEREST, sample, spatial, cols, out("Figure_Panels", SUB, "Genes_Of_Interest.png"), n_cols=NCOL)
    pairs = [g for g in INTEREST if g in repl]
    rr = {d["gene_of_interest"]: d["r"] for d in rows}
    if pairs:
        grid(TUMOUR, pairs + [new[g] for g in pairs],
             [f"{g} (gene of interest)" for g in pairs] + [f"{new[g]} (r = {rr[g]:.2f})" for g in pairs],
             sample, spatial, cols, out("Figure_Panels", SUB, "Replacements.png"), n_cols=len(pairs))
    print("written: Outputs/Figure_Panels/" + SUB, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tumour", default="UKF269", choices=list(TUMOURS))
    ap.add_argument("--drop", nargs="*", default=[], help="ES-FMG genes to leave out of the panel")
    ap.add_argument("--use", nargs="*", default=[], help="GENE=NEW: ES-FMG gene NEW in place of the match of gene of interest GENE")
    ap.add_argument("--rows", type=int, default=None, help="draw the panel in this many rows")
    a = ap.parse_args()
    main(a.tumour, a.drop, a.use, a.rows)

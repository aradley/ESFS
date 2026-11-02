### =====================================================================
### ES-FMG marker genes vs. developmental timepoint
###
### Run after ES_FMG, in the same session, so that `adata`, `Chosen_Genes`,
### `Chosen_Clusters` and `Secondary_Features_Label` are in the namespace.
###
### Step 1 - build the candidate gene set (Chosen_Genes, or the top 3
###          ESS-ranked genes of each Chosen_Clusters Max ESS cluster).
### Step 2 - score every gene against the timepoint labels with ES, using
###          one-hot timepoint classes as ES secondary features. This is
###          done three times: all cells, progenitors only, neurons only.
### Step 3 - rank the candidates by their timepoint ESS and violin plot
###          their expression across the timepoint classes.
### =====================================================================

import numpy as np
import pandas as pd
import anndata as ad
import matplotlib.pyplot as plt
from scipy.sparse import csc_matrix
import esfs


### ---------------------------------------------------------------------
### Parameters
### ---------------------------------------------------------------------

Timepoint_Obs_Key = "timepoint"
Cell_Type_Obs_Key = "cell_type"

# "chosen" = use Chosen_Genes directly.
# "top3"   = use the top 3 ESS-ranked genes of each Chosen_Clusters cluster.
Candidate_Mode = "top3"

# How many top-ranked candidates to violin plot per context.
Num_Genes_To_Plot = 12

# varm key holding the ES-FMG gene x Max-ESS-cluster ESS matrix.
FMG_ESS_Key = Secondary_Features_Label + "_ESSs"


### ---------------------------------------------------------------------
### Step 1: candidate gene set
### ---------------------------------------------------------------------

Gene_Names = np.asarray(adata.var_names)
FMG_ESSs = np.asarray(adata.varm[FMG_ESS_Key])

if Candidate_Mode == "chosen":
    Candidate_Genes = np.asarray(Chosen_Genes)
else:
    # Column c of FMG_ESSs holds the ESS of every gene against the Max ESS
    # cluster of gene c. Chosen_Clusters indexes those columns, so sorting
    # column c in descending order ranks the genes that best mark that cluster.
    Top_Genes = []
    for Cluster_Ind in Chosen_Clusters:
        Cluster_ESSs = FMG_ESSs[:, Cluster_Ind]
        Top_Genes.append(Gene_Names[np.argsort(-Cluster_ESSs)[:3]])
    Candidate_Genes = pd.unique(np.concatenate(Top_Genes))

print("Candidate genes: " + str(Candidate_Genes.shape[0]))


### ---------------------------------------------------------------------
### Step 2: ES metrics of every gene against the one-hot timepoint classes
### ---------------------------------------------------------------------

def timepoint_es_metrics(adata, Cell_Inds, Secondary_Features_Label):
    """
    Calculate the ESS and EP of every gene in adata against each one-hot
    timepoint class, restricted to the cells in Cell_Inds.

    Returns two (n_genes x n_timepoints) DataFrames: ESSs and EPs.
    """
    # Subset the already-scaled ES counts matrix to the cells of interest.
    # A minimal AnnData is built so that the large varm matrices of the parent
    # adata object are not carried into the subset.
    Scaled_Counts = adata.layers["Scaled_Counts"].tocsr()[Cell_Inds].tocsc()
    Sub_adata = ad.AnnData(
        X=Scaled_Counts,
        obs=adata.obs.iloc[Cell_Inds].copy(),
        var=adata.var.iloc[:, :0].copy(),
    )
    Sub_adata.layers["Scaled_Counts"] = Scaled_Counts
    # One-hot encode the timepoints of these cells as ES secondary features.
    Timepoint_Dummies = pd.get_dummies(Sub_adata.obs[Timepoint_Obs_Key]).astype("f")
    Sub_adata.obsm[Secondary_Features_Label] = csc_matrix(Timepoint_Dummies)
    #
    Sub_adata = esfs.parallel_calc_es_matrices(
        Sub_adata,
        secondary_features_label=Secondary_Features_Label,
        save_matrices=np.array(["ESSs", "EPs"]),
        use_cores=-1,
    )
    #
    Timepoint_Labels = np.asarray(Timepoint_Dummies.columns)
    ESSs = pd.DataFrame(
        np.asarray(Sub_adata.varm[Secondary_Features_Label + "_ESSs"]),
        index=Gene_Names,
        columns=Timepoint_Labels,
    )
    EPs = pd.DataFrame(
        np.asarray(Sub_adata.varm[Secondary_Features_Label + "_EPs"]),
        index=Gene_Names,
        columns=Timepoint_Labels,
    )
    return ESSs, EPs


Cell_Types = adata.obs[Cell_Type_Obs_Key].values.astype(str)

Context_Cell_Inds = {}
Context_Cell_Inds["All_Cells"] = np.arange(adata.shape[0])
Context_Cell_Inds["Progenitors"] = np.where(Cell_Types == "Progenitor")[0]
Context_Cell_Inds["Neurons"] = np.where(Cell_Types == "Neuron")[0]

Context_ESSs = {}
Context_EPs = {}
for Context in Context_Cell_Inds:
    print("\nCalculating timepoint ES metrics: " + Context)
    Context_ESSs[Context], Context_EPs[Context] = timepoint_es_metrics(
        adata, Context_Cell_Inds[Context], "Timepoint_Secondary_Features"
    )


### ---------------------------------------------------------------------
### Step 3: rank the candidates by how strongly they sort the timepoints
### ---------------------------------------------------------------------

def rank_timepoint_genes(ESSs, EPs, Candidate_Genes):
    """
    For each candidate gene, take the timepoint class it correlates with most
    strongly. Genes are ranked by that ESS. EP > 0 is the ES significance
    criterion, so it is reported alongside rather than used as a cut-off.
    """
    Candidate_ESSs = ESSs.loc[Candidate_Genes]
    Candidate_EPs = EPs.loc[Candidate_Genes]
    #
    Best_Timepoint = Candidate_ESSs.idxmax(axis=1)
    Best_ESS = Candidate_ESSs.max(axis=1)
    Best_Timepoint_Inds = np.argmax(Candidate_ESSs.values, axis=1)
    Best_EP = Candidate_EPs.values[
        np.arange(Candidate_EPs.shape[0]), Best_Timepoint_Inds
    ]
    #
    Rankings = pd.DataFrame(
        {
            "Best_Timepoint": Best_Timepoint,
            "ESS": Best_ESS,
            "EP": Best_EP,
        }
    )
    Rankings = pd.concat([Rankings, Candidate_ESSs.add_prefix("ESS_")], axis=1)
    Rankings = Rankings.sort_values("ESS", ascending=False)
    return Rankings


Context_Rankings = {}
for Context in Context_ESSs:
    Context_Rankings[Context] = rank_timepoint_genes(
        Context_ESSs[Context], Context_EPs[Context], Candidate_Genes
    )
    print("\n### " + Context + " ###")
    print(Context_Rankings[Context].iloc[:Num_Genes_To_Plot, :3])


### ---------------------------------------------------------------------
### Step 4: violin plots of expression across the timepoint classes
### ---------------------------------------------------------------------

def plot_timepoint_violins(adata, Genes, Cell_Inds, Rankings, Title, Num_Cols=4):
    """
    Violin plot of log2(counts+1) expression for each gene, split by timepoint.
    """
    Timepoints = np.asarray(adata.obs[Timepoint_Obs_Key].values)[Cell_Inds]
    Unique_Timepoints = np.unique(Timepoints)
    #
    Exp = adata[:, Genes].X.tocsr()[Cell_Inds].toarray()
    Exp = np.log2(Exp + 1)
    #
    Num_Rows = int(np.ceil(Genes.shape[0] / Num_Cols))
    fig, axes = plt.subplots(
        Num_Rows, Num_Cols, figsize=(Num_Cols * 3, Num_Rows * 2.6), squeeze=False
    )
    fig.suptitle(Title, fontsize=15)
    #
    for i in np.arange(Genes.shape[0]):
        ax = axes[i // Num_Cols, i % Num_Cols]
        Gene = Genes[i]
        #
        Groups = []
        Positions = []
        for j in np.arange(Unique_Timepoints.shape[0]):
            Group_Exp = Exp[Timepoints == Unique_Timepoints[j], i]
            # gaussian_kde fails on a group with no spread, so draw those as a point.
            if Group_Exp.shape[0] > 1 and np.std(Group_Exp) > 0:
                Groups.append(Group_Exp)
                Positions.append(j)
            else:
                ax.scatter([j], [np.mean(Group_Exp) if Group_Exp.shape[0] > 0 else 0],
                           c="k", s=6, linewidths=0)
        if len(Groups) > 0:
            Parts = ax.violinplot(Groups, positions=Positions, widths=0.85,
                                  showextrema=False, showmedians=True)
            for Body in Parts["bodies"]:
                Body.set_facecolor("#4C72B0")
                Body.set_alpha(0.8)
            Parts["cmedians"].set_color("k")
        #
        ax.set_title(
            Gene
            + "  (ESS " + str(np.round(Rankings.loc[Gene, "ESS"], 3))
            + " @ " + str(Rankings.loc[Gene, "Best_Timepoint"]) + ")",
            fontsize=10,
        )
        ax.set_xticks(np.arange(Unique_Timepoints.shape[0]))
        ax.set_xticklabels(Unique_Timepoints, fontsize=8)
        ax.tick_params(axis="y", labelsize=8)
        if i % Num_Cols == 0:
            ax.set_ylabel("log2(counts+1)", fontsize=9)
    #
    for i in np.arange(Genes.shape[0], Num_Rows * Num_Cols):
        axes[i // Num_Cols, i % Num_Cols].axis("off")
    #
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.show()


for Context in Context_Rankings:
    Plot_Genes = np.asarray(Context_Rankings[Context].index[:Num_Genes_To_Plot])
    plot_timepoint_violins(
        adata,
        Plot_Genes,
        Context_Cell_Inds[Context],
        Context_Rankings[Context],
        "Timepoint expression of top ES-FMG markers - " + Context,
    )

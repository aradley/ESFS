# Understanding ESFS

This page explains the reasoning behind each step of ESFS. Read it alongside the [example workflows](getting_started.md).

ESFS has two parts. The first builds cell neighbourhoods directly in gene expression space. The second identifies marker genes without relying on a single clustering resolution.

---

## Part 1: cell neighbourhoods in gene expression space

### Why gene expression space?

Standard scRNA-seq workflows select highly variable genes, transform the counts with PCA and often batch integration, and compare cells by Euclidean distance in the resulting latent space. This is robust and easy to use, but it has a cost.

- Compression can discard variation. If that variation is biological, it is lost.
- Batch integration removes differences between datasets, and biological differences between conditions or time points can be removed with them.
- A latent dimension has no direct biological meaning, so results are harder to trace back to genes.

ESFS leaves the counts unchanged. It works on the list of genes instead, and then compares cells by correlation distance on the selected genes. Every dimension is a gene, so embeddings, marker genes and trajectories can be read directly from the data.

### Step 1: HVG ranking

Genes are ranked by variability, as in standard workflows, using Scanpy's `highly_variable_genes()` on the raw counts. The ranking is kept in full and the top-ranked genes are carried forward.

A variability ranking scores each gene on its own. It cannot tell whether a gene varies because of the cell states of interest, because of a batch effect, or because of an unrelated process. The next two steps address this. Both are optional.

### Step 2 (optional): ES batch gene filtering

When data are combined from several datasets or samples, some genes are expressed mainly in one of them. These genes pull cells apart by dataset.

ESFS calculates the Entropy Sort Score (ESS) between every gene and every dataset label. The ESS is an information-theoretic measure of correlation between two features. Genes whose ESS with any dataset exceeds a threshold are removed from the ranking before the top-ranked genes are taken.

**In practice:** a threshold of 0.01 was used for both multi-dataset examples. A lower threshold removes more genes and increases dataset mixing, but it also removes genes that carry biological signal. Skip this step for data from a single dataset.

### Step 3 (optional): ES gene set selection (ES-GSS)

The top-ranked genes can still contain groups of genes that follow different signals, for example the cell cycle alongside cell identity.

ES-GSS calculates the ESS between every pair of top-ranked genes. Each gene is then described by its profile of ESS values with all the others. These profiles are embedded with UMAP and clustered, so that genes with the same co-expression pattern fall into the same **gene cluster**. You look at the cell embedding each gene cluster produces, and remove the gene clusters that carry signals you do not want.

**In practice:** in the mouse neural tube example the cell cycle gene cluster and one other were removed (4 of 6 kept). In the glioblastoma example one gene cluster of four was kept. In the human embryo and mouse colon examples every gene cluster was kept.

### Step 4: correlation distance

The cell embedding and the cell neighbourhood graph are built with correlation distance on the log-transformed counts of the selected genes. There is no PCA and no batch integration.

---

## Part 2: unsupervised marker gene identification

### Why intentional over-clustering?

When cells are clustered at one resolution, one partition of the data is assumed to suit every gene. Genes mark populations at different scales. Some are specific to one small population and others are shared across broad groups of related cells. A low resolution hides small populations, and a high resolution splits cells into groups with no molecular distinction.

ESFS over-clusters the cells on purpose, at a much higher resolution than is biologically meaningful, and then lets each gene choose the clusters it belongs to.

### ES-CCF: the best combination of clusters for each gene

For each gene, ES-CCF finds the **combination** of clusters that maximises the ESS between the gene's expression and membership of that combination. Testing every combination would be intractable. ES-CCF ranks the clusters for each gene by their Sort Gain and adds them in that order, which turns the combinatorial search into a linear one.

The result for each gene is the set of cells in which it is most specifically expressed. That set can be one cluster (a small population), several neighbouring clusters (a broad cell type), or clusters that are not neighbours (a program shared across lineages).

**In practice:** the example workflows use Leiden clustering at resolutions of 5 to 40, giving 82 to 369 clusters.

### ES-FMG: a set of distinct marker genes

Differential expression finds genes enriched in one cluster against the rest. The genes depend on the clustering resolution, and genes that mark combinations of clusters are missed.

ES-FMG takes the per-gene cluster combinations from ES-CCF and searches for a set of *N* genes that are:

- **strongly associated with their own population**, with a high ESS for their best cluster combination
- **minimally overlapping**, so that the selected genes mark different populations

The search starts from a random set of genes and improves it by swapping genes in and out.

**Reading the results:**

- Each ES-FMG gene comes with its cluster combination. Plot it on the cell embedding to see which population the gene marks.
- For each ES-FMG gene, the other genes ranked by ESS against the same cluster combination are co-expressed in that population. They are useful as further markers.
- The `resolution` argument (ρ in the manuscript, between 0 and 1) sets how strongly overlap is penalised. At 1, genes marking exclusive populations are favoured. Lower values admit genes that mark overlapping or graded populations.

See the [parameter guide](getting_started.md#parameter-guide) for how to choose *N* and `resolution`.

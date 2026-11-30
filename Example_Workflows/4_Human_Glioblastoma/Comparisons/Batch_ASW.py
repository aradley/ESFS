"""Batch average silhouette width for the glioblastoma workflows, with each tumour sample a batch.

The conditions are the ESFS workflow, Scanpy and Seurat with and without ES batch gene filtering,
the default Scanpy and Seurat workflows, and Scanpy + Harmony / Seurat + IntegrateData.

    batch ASW = mean over spots of 1 - |silhouette(tumour sample)|
    1 = tumours form no separate clusters, 0 = tumours fully separated

Each condition is scored in the space its own neighbour graph is built in. Scanpy arms use all 50
PCs (sc.pp.neighbors' n_pcs=None), Seurat arms PCs 1-10 (FindNeighbors' default dims), the
integrated Seurat arm PCs 1-30 (the dims the integration workflow uses), and ESFS the ES-GSS genes
under correlation distance. silhouette_samples is Euclidean only, so the ESFS rows are centred and
scaled per spot first: for standardised rows squared Euclidean distance is a monotone function of
correlation distance, so the silhouette then scores the geometry the embedding was built with.

    python Comparisons/Batch_ASW.py                  one condition, picked by SLURM_ARRAY_TASK_ID (0-7)
    python Comparisons/Batch_ASW.py --condition X    one named condition (the two IntegrateData
                                                     conditions run this way)
    python Comparisons/Batch_ASW.py --merge          collect every condition scored so far into
                                                     batch_asw.csv

The paper reports Seurat_IntegrateData_RPCA as its Seurat integration.

Reads:  Spots.csv and ESFS_Space_*.npy (Prep_Inputs.py) and each condition's latent space
Writes: Outputs/asw/<condition>.json, Outputs/batch_asw.csv
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from workflow_paths import data, result, out
import json
import argparse
import numpy as np
import pandas as pd

#            tag                     file                            dims  metric         block
CONDITIONS = [
    ("ESFS",                   "ESFS_Space_ES_GSS.npy",          None, "correlation", "ESS gene filtering"),
    ("Scanpy_6000HVG_ESS",     "Scanpy_6000HVG_ESS_PCA.npy",     50,   "euclidean",   "ESS gene filtering"),
    ("Seurat_6000HVG_ESS",     "Seurat_6000HVG_ESS_PCA.csv",     10,   "euclidean",   "ESS gene filtering"),
    ("Scanpy_6000HVG",         "Scanpy_6000HVG_PCA.npy",         50,   "euclidean",   "no batch correction"),
    ("Seurat_6000HVG",         "Seurat_6000HVG_PCA.csv",         10,   "euclidean",   "no batch correction"),
    ("Scanpy_default",         "Scanpy_PCA.npy",                 50,   "euclidean",   "no batch correction"),
    ("Seurat_default",         "Seurat_PCA.csv",                 10,   "euclidean",   "no batch correction"),
    ("Scanpy_Harmony",         "Scanpy_Harmony.npy",             50,   "euclidean",   "batch integration"),
    ("Seurat_IntegrateData",   "Seurat_Integrated_PCA.csv",      30,   "euclidean",   "batch integration"),
    ### reciprocal PCA anchors (Rscript Ravi2022_Seurat_Integrate.R rpca)
    ("Seurat_IntegrateData_RPCA", "Seurat_Integrated_RPCA_PCA.csv", 30, "euclidean",   "batch integration"),
]


def load_latent(file, dims, spots, keep):
    """The latent for the kept spots, in Spots.csv order. CSV latents are aligned by spot name,
    because the IntegrateData export holds only the spots with counts."""
    path = result(file)
    if file.endswith(".csv"):
        df = pd.read_csv(path).set_index("cell")
        missing = set(spots[keep]) - set(df.index.astype(str))
        assert not missing, f"{file}: {len(missing)} scored spots absent"
        X = df.loc[spots[keep]].values
    else:
        X = np.load(path)
        assert X.shape[0] == len(spots), f"{file}: {X.shape[0]} rows for {len(spots)} spots"
        X = X[keep]
    return np.asarray(X if dims is None else X[:, :dims], np.float64)


def score(tag):
    from sklearn.metrics import silhouette_samples
    _, file, dims, metric, block = next(c for c in CONDITIONS if c[0] == tag)
    Spots = pd.read_csv(result("Spots.csv"))
    ### every condition is scored on the same spots: those holding counts (the IntegrateData arm
    ### cannot place the 4 zero-count spots, SCTransform stops on log(0)) and detecting a gene in
    ### both ESFS spaces (see Program_Coherence.valid_spots)
    from Program_Coherence import valid_spots
    keep = valid_spots()
    X = load_latent(file, dims, Spots["spot"].astype(str).values, keep)
    if metric == "correlation":
        X = X - X.mean(1, keepdims=True)
        X = X / np.maximum(X.std(1, keepdims=True), 1e-12)
    s = silhouette_samples(X, Spots["sample"].astype(str).values[keep])
    res = dict(condition=tag, block=block, file=file, dims=int(X.shape[1]), metric=metric,
               n_spots=int(len(s)), batch_ASW=float(np.mean(1 - np.abs(s))),
               mean_silhouette=float(np.mean(s)))
    json.dump(res, open(out("asw", tag + ".json"), "w"), indent=1)
    print(json.dumps(res), flush=True)


def merge():
    rows = []
    for tag, *_ in CONDITIONS:
        f = result("asw", tag + ".json")
        if os.path.exists(f):
            rows.append(json.load(open(f)))
        else:
            print(f"  {tag}: not scored yet", flush=True)
    R = pd.DataFrame(rows)
    R.to_csv(out("batch_asw.csv"), index=False)
    print(R[["condition", "dims", "metric", "batch_ASW"]].round(4).to_string(index=False), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--condition", choices=[c[0] for c in CONDITIONS])
    ap.add_argument("--merge", action="store_true")
    a = ap.parse_args()
    if a.merge:
        merge()
    else:
        score(a.condition or CONDITIONS[int(os.environ["SLURM_ARRAY_TASK_ID"])][0])


if __name__ == "__main__":
    main()

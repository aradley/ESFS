#!/bin/bash
#SBATCH --job-name=esfs_cuda_gate
#SBATCH --partition=ga100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=02:00:00
#SBATCH --output=/flask/scratch/briscoej/radleya/esfs_v3/logs/cudagate_%j.out
#SBATCH --error=/flask/scratch/briscoej/radleya/esfs_v3/logs/cudagate_%j.err
set -euo pipefail
R=/flask/scratch/briscoej/radleya/esfs_v3
export NUMBA_CACHE_DIR=$R/work/.numba_v3
export COLON_H5AD=$R/data/ES_adata.h5ad
mkdir -p "$NUMBA_CACHE_DIR"
hostname; nvidia-smi --query-gpu=name --format=csv,noheader
/nemo/lab/briscoej/home/users/radleya/.conda/envs/esfs_v3_cuda/bin/python \
    $R/work/ESFS_v3/optimisation/nemo/gate_cuda_null.py --colon "${1:-2000}"

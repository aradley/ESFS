#!/bin/bash
#SBATCH --job-name=esfs_stage_a
#SBATCH --partition=ga100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=03:00:00
#SBATCH --output=/flask/scratch/briscoej/radleya/esfs_v3/logs/stagea_%j.out
#SBATCH --error=/flask/scratch/briscoej/radleya/esfs_v3/logs/stagea_%j.err
set -uo pipefail
R=/flask/scratch/briscoej/radleya/esfs_v3
export NUMBA_CACHE_DIR=$R/work/.numba_v3
export COLON_H5AD=$R/data/ES_adata.h5ad
mkdir -p "$NUMBA_CACHE_DIR"
PY=/nemo/lab/briscoej/home/users/radleya/.conda/envs/esfs_v3_cuda/bin/python
N=$R/work/ESFS_v3/optimisation/nemo
hostname; nvidia-smi --query-gpu=name --format=csv,noheader
echo; echo "########## A1: cost of -fmad=false ##########"
$PY $N/bench_fmad.py "${1:-4000}"
echo; echo "########## A3: ensure_symmetric under CuPy ##########"
$PY $N/verify_symmetric.py
echo; echo "########## A4: CUDA null-mean gate ##########"
$PY $N/gate_cuda_null.py --colon "${1:-4000}"

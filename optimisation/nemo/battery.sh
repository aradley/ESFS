#!/bin/bash
#SBATCH --job-name=es_battery
#SBATCH --partition=ncpu
#SBATCH --array=0-59
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --output=/flask/scratch/briscoej/radleya/esfs_v3/logs/bat_%A_%a.out
#SBATCH --error=/flask/scratch/briscoej/radleya/esfs_v3/logs/bat_%A_%a.err
set -euo pipefail
R=/flask/scratch/briscoej/radleya/esfs_v3
OUT=$R/battery; mkdir -p $OUT
export NUMBA_NUM_THREADS=1
export PYTHONPATH=$R/work/ESFS_v3/src
/nemo/lab/briscoej/home/users/radleya/.conda/envs/esfs_v3_cuda/bin/python \
    $R/work/ESFS_v3/optimisation/nemo/battery.py ${SLURM_ARRAY_TASK_ID} 60 $OUT

#!/bin/bash
#SBATCH --job-name=stage6c2
#SBATCH --partition=nodes
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=08:00:00
#SBATCH --output=jobs/logs/stage6c2_%j.out
#SBATCH --error=jobs/logs/stage6c2_%j.err

set -eo pipefail
cd /home/rizk_lab/shared/kiran/kernel-specialization-3d-splatting
: "${CONDA_PREFIX:?Submit from the active Experiment 6 CPU environment}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1

exec /usr/bin/time -v "$CONDA_PREFIX/bin/python" \
    -m experiments.tpami_kernel_approximation.run_stage6c2 --mode pilot "$@"

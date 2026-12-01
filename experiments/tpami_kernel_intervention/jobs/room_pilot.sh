#!/usr/bin/env bash
#SBATCH --job-name=exp5-room-pilot
#SBATCH --partition=gpu
#SBATCH --nodelist=gpu005
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=jobs/logs/exp5_room_pilot_%j.out
#SBATCH --error=jobs/logs/exp5_room_pilot_%j.err
set -eo pipefail

if [[ $# -ne 2 ]]; then
    echo "Usage: sbatch $0 OUTPUT_DIRECTORY VALIDATED_RASTERIZER_DIRECTORY" >&2
    exit 2
fi
cd "${SLURM_SUBMIT_DIR:?Submit from the project root}"
module load cuda/12.3
source /home/usd.local/kiran.prasannannair/miniforge3/etc/profile.d/conda.sh
conda activate /home/rizk_lab/shared/kiran/envs/kernel_exp5
export PYTHONHASHSEED=42
nvidia-smi
python -u experiments/tpami_kernel_intervention/scripts/room_pilot.py \
    --output "$1" --rasterizer-dir "$2"

#!/bin/bash
#SBATCH --job-name=isim_denoise
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=2:00:00
#SBATCH --output=logs/denoise_%A_%a.out
#SBATCH --error=logs/denoise_%A_%a.err
#
# Submit as a job array — one task per FOV (single timepoint):
#   N=$(python -c "import yaml; c=yaml.safe_load(open('config.yml')); print(c['data']['n_fovs'])")
#   sbatch --array=0-$((N-1)) 1_denoising/denoise.sh <working_dir>

WORKING_DIR="$1"

if [[ -z "$WORKING_DIR" ]]; then
    echo "Usage: $0 <working_dir>"
    exit 1
fi

FOV="${SLURM_ARRAY_TASK_ID:-0}"
TIMEPOINT=0

SCRIPT_DIR="${ISIM_SCRIPT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"

[[ -n "$SLURM_JOB_ID" ]] && module load anaconda/latest
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-16}"
conda run -n isim-denoise python -u "$SCRIPT_DIR/denoise.py" \
    --working_dir "$WORKING_DIR" \
    --fov         "$FOV" \
    --timepoint   "$TIMEPOINT"

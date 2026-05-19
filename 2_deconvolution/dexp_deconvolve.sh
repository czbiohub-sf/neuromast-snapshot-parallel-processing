#!/bin/bash
#SBATCH --job-name=isim_dexp_deconvolve
#SBATCH --partition=preempted
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=1:00:00
#SBATCH --output=logs/deconvolve_%A_%a.out
#SBATCH --error=logs/deconvolve_%A_%a.err
#
# Submit as a job array — one task per FOV (single timepoint):
#   N=$(python -c "import yaml; c=yaml.safe_load(open('config.yml')); print(c['data']['n_fovs'])")
#   sbatch --array=0-$((N-1)) --dependency=afterok:<combine_denoise_job> \
#          2_deconvolution/dexp_deconvolve.sh <working_dir>

WORKING_DIR="$1"

if [[ -z "$WORKING_DIR" ]]; then
    echo "Usage: $0 <working_dir>"
    exit 1
fi

FOV="${SLURM_ARRAY_TASK_ID:-0}"
TIMEPOINT=0

SCRIPT_DIR="${ISIM_SCRIPT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"

[[ -n "$SLURM_JOB_ID" ]] && module load anaconda
conda run -n isim-dexp-deconvolve python -u "$SCRIPT_DIR/dexp_deconvolve.py" \
    --working_dir "$WORKING_DIR" \
    --fov         "$FOV" \
    --timepoint   "$TIMEPOINT"

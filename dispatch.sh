#!/bin/bash
#SBATCH --job-name=snapshot_dispatch
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=0:15:00
#SBATCH --output=logs/dispatch_%j.out
#SBATCH --error=logs/dispatch_%j.err
#
# Runs after step 0 (convert) to submit steps 1-3 with correct array sizes
# derived from the config.yml that step 0 writes.

WORKING_DIR="$1"
START_STEP="${2:-1}"
END_STEP="${3:-3}"
PIPELINE_DIR="${ISIM_SCRIPT_DIR}"

if [[ -z "$WORKING_DIR" || -z "$PIPELINE_DIR" ]]; then
    echo "Usage: $0 <working_dir> [start_step] [end_step]"
    exit 1
fi

[[ -n "$SLURM_JOB_ID" ]] && module load anaconda/latest
conda run -n isim-pipeline python -u "$PIPELINE_DIR/run_pipeline.py" \
    --working_dir "$WORKING_DIR" \
    --start_step  "$START_STEP" \
    --end_step    "$END_STEP" \
    --mode slurm

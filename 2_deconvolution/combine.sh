#!/bin/bash
#SBATCH --job-name=isim_deconvolve_combine
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=1:00:00
#SBATCH --output=logs/deconvolve_combine_%j.out
#SBATCH --error=logs/deconvolve_combine_%j.err
#
# sbatch --dependency=afterok:<deconvolve_array_job_id> 2_deconvolution/combine.sh <working_dir>

WORKING_DIR="$1"
if [[ -z "$WORKING_DIR" ]]; then echo "Usage: $0 <working_dir>"; exit 1; fi
SCRIPT_DIR="${ISIM_SCRIPT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
[[ -n "$SLURM_JOB_ID" ]] && module load anaconda/latest
conda run -n isim-pipeline python -u "$SCRIPT_DIR/combine.py" --working_dir "$WORKING_DIR"

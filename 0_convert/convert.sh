#!/bin/bash
#SBATCH --job-name=isim_convert
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=1:00:00
#SBATCH --output=logs/convert_%j.out
#SBATCH --error=logs/convert_%j.err
#
# Single job — no array.
#
# Usage:
#   sbatch 0_convert/convert.sh <source_dir> <working_dir>
#   bash   0_convert/convert.sh <source_dir> <working_dir>

SOURCE_DIR="$1"
WORKING_DIR="$2"

if [[ -z "$SOURCE_DIR" || -z "$WORKING_DIR" ]]; then
    echo "Usage: $0 <source_dir> <working_dir>"
    exit 1
fi

SCRIPT_DIR="${ISIM_SCRIPT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"

[[ -n "$SLURM_JOB_ID" ]] && module load anaconda/latest
conda run -n isim-denoise python -u "$SCRIPT_DIR/convert_and_config.py" \
    --source_dir  "$SOURCE_DIR" \
    --working_dir "$WORKING_DIR"

#!/bin/bash
#SBATCH --job-name=ctf_M1_M4
#SBATCH --partition=general
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=R-%x_%j.out
set -eo pipefail
source "${CTF_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}/ctf_common.sh"
python -u ctf_knn_polar_comparison.py \
    --run-dir "$CTF_OUTPUT_DIR" \
    --angular-step 1 --radial-bins 56 \
    --block 512 --query-batch 8 "$@"

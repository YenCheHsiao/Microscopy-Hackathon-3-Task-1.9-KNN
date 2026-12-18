#!/bin/bash
#SBATCH --job-name=ctf_evaluate
#SBATCH --partition=general
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=R-%x_%j.out
set -eo pipefail
source "${CTF_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}/ctf_common.sh"
python -u run_ctf_hpc.py "${CTF_ARGS[@]}" --evaluate "$@"

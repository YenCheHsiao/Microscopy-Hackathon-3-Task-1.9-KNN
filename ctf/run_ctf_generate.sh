#!/bin/bash
#SBATCH --job-name=ctf_generate
#SBATCH --partition=general
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=12:00:00
#SBATCH --array=0-7
#SBATCH --output=R-%x_%A_%a.out
set -eo pipefail
source "${CTF_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}/ctf_common.sh"
[[ "${SLURM_ARRAY_TASK_COUNT:?Submit as a job array}" == "$CTF_WORKERS" && "${SLURM_ARRAY_TASK_MIN}" == 0 && "${SLURM_ARRAY_TASK_MAX}" == "$((CTF_WORKERS-1))" ]] || { echo 'Array must match CTF_WORKERS in ctf_settings.sh'; exit 1; }
python -u run_ctf_hpc.py "${CTF_ARGS[@]}" --mode worker --workers "$CTF_WORKERS" --worker-id "$SLURM_ARRAY_TASK_ID" "$@"

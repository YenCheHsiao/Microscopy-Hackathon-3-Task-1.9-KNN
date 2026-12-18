ROOT="${CTF_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
cd "$ROOT"
source "$ROOT/ctf_settings.sh"
module purge
source /gpfs/homefs1/ych22001/miniconda3/etc/profile.d/conda.sh
conda activate "$CTF_ENV"
set -euo pipefail
export MPLBACKEND=Agg PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-2}"
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS" MKL_NUM_THREADS="$OMP_NUM_THREADS"
CTF_ARGS=(--kit-dir "$ROOT/TEM-view-hackathon-2026" --sim-dir "$ROOT/TEM-view-pinned" --output-dir "$CTF_OUTPUT_DIR" --samples-per-bin "${CTF_LAYERS[@]}" --n-validation 600 --n-test 600 --checkpoint-every 100)

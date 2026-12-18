#!/bin/bash
# Run once in a network-enabled shell, with Conda already installed.
set -eo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -f /gpfs/homefs1/ych22001/miniconda3/etc/profile.d/conda.sh ]]; then
    source /gpfs/homefs1/ych22001/miniconda3/etc/profile.d/conda.sh
fi
ENV="${CTF_ENV:-$ROOT/tem_ctf_env}"
if ! command -v conda >/dev/null 2>&1; then
    for base in "$HOME/miniconda3" "$HOME/miniforge3" "$HOME/anaconda3"; do
        if [[ -f "$base/etc/profile.d/conda.sh" ]]; then
            source "$base/etc/profile.d/conda.sh"; break
        fi
    done
fi
command -v conda >/dev/null || { echo 'Conda not found. Load your existing Conda installation first.' >&2; exit 1; }
if [[ ! -x "$ENV/bin/python" ]]; then
    conda create -y -p "$ENV" --override-channels -c conda-forge python=3.11 'nodejs>=20,<23' numpy scipy pandas scikit-learn matplotlib tqdm python-docx git
fi
export PATH="$ENV/bin:$PATH"
KIT="$ROOT/TEM-view-hackathon-2026"
SIM="$ROOT/TEM-view-pinned"
[[ -d "$KIT/.git" ]] || git clone https://github.com/Advanced-EM/TEM-view-hackathon-2026.git "$KIT"
[[ -d "$SIM/.git" ]] || git clone https://github.com/Advanced-EM/TEM-view.git "$SIM"
PIN=$(tr -d '\r\n' < "$KIT/TEMVIEW_COMMIT")
if [[ $(git -C "$SIM" rev-parse HEAD) != $(git -C "$SIM" rev-parse "$PIN" 2>/dev/null || true) ]]; then
    git -C "$SIM" checkout "$PIN"
fi
export TEMVIEW_ROOT="$SIM" PYTHONPATH="$KIT/kit${PYTHONPATH:+:$PYTHONPATH}" MPLBACKEND=Agg
node --version
python -c 'import numpy, scipy, pandas, sklearn, matplotlib, tqdm, docx, temview_kit; print("Imports OK:", temview_kit.__file__)'
conda list -p "$ENV" --explicit > "$ROOT/ctf_environment_explicit.txt"
echo 'Installation complete. Submit a smoke test before full generation.'

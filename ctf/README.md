# Reproducing CTF estimation with Cartesian and hybrid polar KNN

This repository contains the workflow for the CTF estimation task (Part A of
the TEM-view Analysis & Ground Truth challenge). It generates labeled synthetic
TEM images, constructs nested reference datasets, evaluates two KNN regression
methods, and produces predictions for the challenge images.

- **M1:** Conventional Cartesian Fourier-spectrum KNN regression.
- **M4:** Cartesian KNN for defocus and astigmatism magnitude, combined with a
  rotation-aligned polar-spectrum KNN for astigmatism orientation.

The instructions below assume a fresh HPC account with a Slurm scheduler.
All installation, data generation, merging, and evaluation jobs execute on
compute nodes. The diffraction task is not included in this workflow.

## 1. Requirements and repository layout

### Software and hardware

- A Linux HPC system with Slurm and a shared filesystem accessible to all
  compute nodes.
- An existing Conda installation (e.g., Miniconda or Miniforge).
- Python 3.11 and Node.js >= 20, < 23.
- NumPy, SciPy, pandas, scikit-learn, Matplotlib, tqdm, python-docx, and Git.
  The installation script creates a separate environment containing these
  dependencies.
- Network access from an HPC-approved compute node for package installation and
  cloning the TEM-view repositories. Access to the challenge dataset is required.
- CPU resources only; no GPU is required. The default generation jobs use eight
  workers with two CPU cores and 8 GB RAM per worker. Evaluation jobs request
  eight CPU cores and 32 GB RAM.
- Approximately 11 GiB for the stored feature arrays, including nested datasets
  and worker shards, plus space for software, labels, logs and evaluation caches.
  Check the available filesystem space and storage quota before running.

### Files

The contents of the base HPC archive and M4 add-on archive must reside together
in a single directory. For example:

```text
ctf/
├── README.md
├── ctf_common.sh
├── ctf_settings.sh
├── install_ctf_env.sh
├── run_ctf_hpc.py
├── ctf_knn_stratified_hpc.py
├── run_ctf_generate.sh
├── run_ctf_merge.sh
├── run_ctf_evaluate.sh
├── ctf_knn_polar_comparison.py
└── run_ctf_polar_comparison.sh
```

If starting from `ctf_hpc_sbatch.zip` and `ctf_m4_addon.zip`, extract them
and place the files from the base archive's inner `ctf_hpc_sbatch/` directory
and the add-on in the same `ctf/` directory. The old `README.txt` files are
superseded by this README.

Enter the directory on the HPC login node:

```bash
cd /path/to/ctf
pwd
ls -l
```

Replace `/path/to/ctf` with the actual directory. Submit all subsequent jobs
from this directory.

## 2. Configure the HPC environment

### 2.1 Conda installation path

The distributed shell scripts contain a site-specific Conda path. Before
submitting jobs, configure them for the local HPC system. Set the base directory
of an existing Conda installation; for example, if Miniconda is installed in the
home directory:

```bash
export CONDA_BASE="$HOME/miniconda3"
test -f "$CONDA_BASE/etc/profile.d/conda.sh" && echo "Conda setup found"
```

Use the actual Conda base path on the system rather than the example if it is
different. The variable must be set in every submission shell. Slurm inherits
exported environment variables by default unless the site's submission
configuration overrides this behavior.

Make the following portability edits to the supplied shell scripts:

1. In `ctf_common.sh`, replace the existing absolute Conda `source` line with:

   ```bash
   source "${CONDA_BASE:?Set CONDA_BASE}/etc/profile.d/conda.sh"
   ```

   Keep the following `conda activate "$CTF_ENV"` line unchanged.

2. In `install_ctf_env.sh`, replace the initial site-specific Conda bootstrap
   block (the first conditional that checks for an absolute
   `etc/profile.d/conda.sh` path) with:

   ```bash
   if [[ -n "${CONDA_BASE:-}" && -f "$CONDA_BASE/etc/profile.d/conda.sh" ]]; then
       source "$CONDA_BASE/etc/profile.d/conda.sh"
   fi
   ```

   Leave the rest of the installer unchanged.

3. If the HPC does not use the Environment Modules system, replace
   `module purge` in `ctf_common.sh` with the guarded form:

   ```bash
   if command -v module >/dev/null 2>&1; then module purge; fi
   ```

These are portability changes only; they do not alter the simulator, sampling
procedure, feature extraction, models or evaluation.

### 2.2 Slurm resources

The supplied scripts request the CPU partition named `general`. Replace the
`#SBATCH --partition=general` directive with a valid CPU partition for the
local HPC system if needed. Respect any required account, QoS, wall-time or
memory limits. The defaults are:

| Stage | Array | CPUs per task | RAM per task | Time limit |
|---|---|---:|---:|---|
| Installation | No | 2 | 8 GB | 2 h |
| Generation | 0–7 | 2 | 8 GB | 12 h |
| Merge | No | 2 | 16 GB | 12 h |
| M1 evaluation | No | 8 | 32 GB | 12 h |
| M4 evaluation | No | 8 | 32 GB | 12 h |

These are resource requests, not measured runtimes. They can be adjusted for the
system. The generation array consists of eight tasks, rather than eight GPUs.

### 2.3 Experimental configuration

The default shared settings in `ctf_settings.sh` are:

```bash
CTF_WORKERS=8
CTF_LAYERS=(1 2 3)
CTF_ENV="${CTF_ENV:-$ROOT/tem_ctf_env}"
CTF_OUTPUT_DIR="${CTF_OUTPUT_DIR:-$ROOT/KNN_CTF_Parallel_Results}"
```

For reproduction, keep the eight-worker layout and the three training layers.
All paths default to subdirectories of the project directory. An alternate
environment or output directory can be supplied with the exported variables
`CTF_ENV` and `CTF_OUTPUT_DIR`. Use fresh output paths for a fresh reproduction.

Do not change the settings, worker count, seeds, or source datasets while jobs
are running. The array indices in `run_ctf_generate.sh` must match
`CTF_WORKERS`.

## 3. Install dependencies and obtain the simulator

The installation script `install_ctf_env.sh` creates the Conda environment,
clones the challenge and simulator repositories, checks out the simulator
commit specified by the challenge, and verifies imports. To run it on a compute
node, create the following file, `run_install_ctf_env.sh`, if it is not
included in the distribution:

```bash
cat > run_install_ctf_env.sh <<'SH'
#!/bin/bash
#SBATCH --job-name=ctf_install
#SBATCH --partition=general
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --output=R-%x_%j.out

set -eo pipefail
if command -v module >/dev/null 2>&1; then module purge; fi
source "${CONDA_BASE:?Set CONDA_BASE}/etc/profile.d/conda.sh"
cd "$SLURM_SUBMIT_DIR"
bash install_ctf_env.sh
SH
```

Adjust the partition and account directives if necessary, then submit:

```bash
sbatch run_install_ctf_env.sh
```

The installer obtains these repositories:

- https://github.com/Advanced-EM/TEM-view-hackathon-2026
- https://github.com/Advanced-EM/TEM-view

They are placed in `TEM-view-hackathon-2026/` and `TEM-view-pinned/`,
respectively. The simulator version is determined by the `TEMVIEW_COMMIT`
file in the hackathon repository; the launcher validates the checkout before
executing the pipeline.

Monitor the installation:

```bash
squeue -u "$USER"
sacct -j JOB_ID --format=JobID,JobName,State,ExitCode,Elapsed
tail -n 40 R-ctf_install_JOB_ID.out
```

Replace `JOB_ID` with the installation job ID. The job must complete with
state `COMPLETED` and exit code `0:0`. The installation log should contain
`Imports OK:` and `Installation complete`. If network access is unavailable
on the chosen partition, request an HPC-approved environment for installation.

### Version and data verification

The simulator commit used for the reported results was:

```text
54f8bba11a448ea0872020695580ede2923d27b8
```

After installation, verify the repositories and challenge data:

```bash
cat TEM-view-hackathon-2026/TEMVIEW_COMMIT
git -C TEM-view-pinned rev-parse HEAD
git -C TEM-view-hackathon-2026 rev-parse HEAD
ls TEM-view-hackathon-2026/challenges/03-analysis-ground-truth/data/cases.csv
ls ctf_environment_explicit.txt
```

The first two commit values should agree with the reported simulator commit.
If the current challenge revision pins a different simulator, obtain the
corresponding challenge revision before attempting exact reproduction. Do not
silently change the simulator pin or the case data.

The installer records the installed packages in
`ctf_environment_explicit.txt` using Conda's explicit package listing.
The exact original challenge-repository commit and original resolved package
list are not included in the two distributed archives. For this reason, the
specified simulator commit and experimental configuration are known, but
bit-for-bit reproduction of the original run is not guaranteed by the archives
alone. Preserve the challenge repository revision, simulator revision,
installed package list, and resulting configuration for every new run.
If the original environment specification and challenge commit are made
available, use them for exact environment and data matching.

## 4. Optional smoke test

Before generating the full dataset, verify that simulation and merging work on
the chosen system. The smoke test creates an isolated small dataset and is not
used for reporting the scientific results.

```bash
SMOKE_JOB=$(sbatch --parsable --time=00:15:00 run_ctf_generate.sh --smoke-test)
SMOKE_JOB=${SMOKE_JOB%%;*}

SMOKE_MERGE=$(sbatch --parsable \
    --dependency=afterok:$SMOKE_JOB \
    run_ctf_merge.sh --smoke-test)
SMOKE_MERGE=${SMOKE_MERGE%%;*}

echo "Smoke generation job: $SMOKE_JOB"
echo "Smoke merge job: $SMOKE_MERGE"
```

Inspect both job statuses and logs. The smoke-test output is stored under
`KNN_CTF_Parallel_Results/smoke_test/` (or the configured output directory).
Do not run the scientific M1/M4 evaluation on the smoke-test data.

## 5. Reproduce the full experiment

After environment installation and, if used, the smoke test have completed
successfully, submit the following dependent jobs from the project directory.

```bash
(
    set -e

    GEN_JOB=$(sbatch --parsable run_ctf_generate.sh)
    GEN_JOB=${GEN_JOB%%;*}

    MERGE_JOB=$(sbatch --parsable \
        --dependency=afterok:$GEN_JOB \
        run_ctf_merge.sh)
    MERGE_JOB=${MERGE_JOB%%;*}

    M1_JOB=$(sbatch --parsable \
        --dependency=afterok:$MERGE_JOB \
        run_ctf_evaluate.sh)
    M1_JOB=${M1_JOB%%;*}

    M4_JOB=$(sbatch --parsable \
        --dependency=afterok:$M1_JOB \
        run_ctf_polar_comparison.sh)
    M4_JOB=${M4_JOB%%;*}

    echo "Generation job: $GEN_JOB"
    echo "Merge job:      $MERGE_JOB"
    echo "M1 job:         $M1_JOB"
    echo "M4 job:         $M4_JOB"
)
```

Record the four Slurm job IDs. The jobs execute in the following order:

1. `run_ctf_generate.sh`: generate the maximum training dataset using eight
   parallel workers.
2. `run_ctf_merge.sh`: merge worker outputs and prepare the nested training
   datasets and independent validation/test banks.
3. `run_ctf_evaluate.sh`: evaluate M1 across the training sizes and K values,
   choose the best configuration on validation, and produce test/challenge
   predictions.
4. `run_ctf_polar_comparison.sh`: reuse the exact same banks to evaluate M4,
   compare it with M1, and produce M4 test/challenge predictions.

The `afterok` dependencies ensure each downstream stage starts only after
successful completion of the preceding stage (including all array tasks).
Alternatively, each script can be submitted separately after its prerequisites
complete. Do not submit both workflows concurrently into the same output folder.

## 6. Experimental methodology

### 6.1 Training, validation and test data generation

Synthetic TEM images are generated using the TEM-view simulator with the
`generic200` preset, Au specimen, accelerating voltage of 200 kV, spherical
aberration coefficient of 1.2 mm, and no aberration corrector. The challenge's
shared image dimensions and pixel calibration are read from
`challenges/03-analysis-ground-truth/data/cases.csv` and the case files.
The reported data use 224 x 224 images and a pixel size of approximately
0.892857 Å.

The simulator produces noise-free images for the sampled defocus and
astigmatism settings. For finite-dose cases, independent Poisson noise is
subsequently applied in Python after scaling the mean intensity to the chosen
counts per pixel. The `None` dose setting represents noise-free data.

| Parameter | Training range | Interval or settings | Bins |
|---|---|---|---:|
| Defocus (nm) | -150 to -20 | 5 nm | 26 |
| Astigmatism magnitude (nm) | 0 to 42 | 3 nm | 14 |
| Astigmatism orientation (degrees) | 0 to 180 | 10 degrees | 18 |
| Electron dose (counts/pixel) | Four settings | 50, 200, 1000, noise-free | 4 |

There are 26 x 14 x 18 x 4 = **26,208 joint parameter bins**. For each layer,
one sample is drawn uniformly within every joint bin, using the specified dose.
The order of the bins is deterministically randomized for each layer.
This yields balanced training coverage without narrowing the sampling to
specific challenge targets.

| Dataset | Training samples (N) | Samples per joint bin |
|---|---:|---:|
| Small | 26,208 | 1 |
| Medium | 52,416 | 2 |
| Large | 78,624 | 3 |

Only the largest dataset is generated in full. The merge creates smaller
datasets as nested prefixes, so no additional simulations are required to
construct the smaller banks. Duplicate feature vectors are checked during
generation and merging.

The validation and test sets each contain **600 independently generated
samples**. Defocus and orientation use the same ranges as training,
astigmatism magnitude is sampled from 0 to 40 nm, and the four doses are
balanced (150 samples per dose). Validation and test samples are not used in
the reference banks. The three random seeds are:

| Split | Seed |
|---|---:|
| Training | 42 |
| Validation | 12345 |
| Test | 54321 |

The implementation checks feature duplication across the cached/generated
splits. The training, validation, and test features are saved on disk.

### 6.2 M1: Cartesian KNN

Each image is mean-centered, Fourier-transformed, and converted to a
log-transformed power spectrum (log(1 + power)). The spectrum is Gaussian
smoothed (sigma = 1.5), normalized within a frequency annulus from 0.025 to
0.50 inverse Å, masked outside that annulus, and spatially downsampled by a
factor of two. The resulting 112 x 112 feature image is flattened into a vector
of 12,544 features.

KNN uses exhaustive Euclidean-distance search and inverse-distance weighting.
The orientation is represented using doubled-angle astigmatism components
(magnitude times cos(2 × angle), magnitude times sin(2 × angle)), so
orientations near 0 and 180 degrees are treated consistently. Defocus and the
two astigmatism components are estimated by weighted averaging and decoded to
magnitude and axial orientation.

The experiment evaluates all 15 combinations of:

- N = 26,208; 52,416; 78,624.
- K = 1; 3; 5; 10; 20.

The configuration with the highest mean validation CTF score is selected.
Ties in M1 are resolved by preferring smaller N, then smaller K. The test set
is evaluated only after selection.

### 6.3 M4: hybrid Cartesian and polar KNN

M4 reuses the original training features and the same validation/test banks.
No new training samples are generated. At a given N and K, defocus and
astigmatism magnitude retain the M1 Cartesian estimates; astigmatism orientation
is replaced by an orientation estimate obtained with rotation-aligned polar
features.

The existing spectra are transformed into polar coordinates with 56 radial
bins and a 1-degree angular step over an axial 180-degree period. An exhaustive
circular-shift search aligns each reference spectrum to each query. The K
closest aligned references predict orientation through shift-corrected,
inverse-distance- and astigmatism-magnitude-weighted doubled-angle averaging.

The M4 search uses blocks of 512 references and query batches of eight. It
evaluates the same N and K grid and selects the angular sign convention, N
and K using validation scores only. The independent test set is not used to
select these settings. The evaluation also reports M1 at the M4-selected N
and K, enabling a comparison that isolates the change in orientation features.

M4 saves its results in a separate directory and does not overwrite M1 outputs.

## 7. Evaluation metrics and interpretation

For an individual test case, define:

- ef: absolute defocus error (nm).
- ea: absolute astigmatism magnitude error (nm).
- ep: smallest absolute axial orientation error (degrees), modulo 180 degrees.
- w: min(1, true astigmatism magnitude / 3).

The CTF scoring implementation is:

```text
score = 100 * exp(-(ef / 5)^2 - (ea / 3)^2)
        * (1 - w + w * exp(-(ep / 10)^2))
```

This is the local implementation of the organizer's Gaussian scoring
description. Mean scores are the arithmetic mean over test cases, and MAEs
are the means of their absolute errors. Organizer-side scoring equivalence
should be verified against the official scorer if available.

The measurement tolerances are 5 nm for defocus, 3 nm for astigmatism
magnitude, and 10 degrees for axial orientation. The original distributed M1/M4
code reports a **binary failure** if defocus or magnitude exceeds its
tolerance, or if the angle exceeds 10 degrees and true astigmatism is at least
3 nm. This binary criterion is separate from the continuous CTF score.

For strict tolerance analysis, apply the 10-degree criterion to all samples,
including those with astigmatism below 3 nm. See Section 10 for a reproducible
strict audit. Do not interpret a zero original failure rate as proof that all
three tolerances were satisfied by every sample.

## 8. Expected results and output files

By default, the result directory is `KNN_CTF_Parallel_Results/`. The M4
comparison directory is `M1_M4_comparison_angle1_radial56/` inside it.

```bash
OUT="${CTF_OUTPUT_DIR:-$PWD/KNN_CTF_Parallel_Results}"
COMP="$OUT/M1_M4_comparison_angle1_radial56"

cat "$OUT/selected_model.json"
cat "$OUT/test_summary.csv"
cat "$COMP/selected_models.json"
cat "$COMP/test_comparison.csv"
```

### Reported independent synthetic test results

| Method | N | K | Test samples | Defocus MAE (nm) | Magnitude MAE (nm) | Orientation MAE (degrees) | Mean CTF score |
|---|---:|---:|---:|---:|---:|---:|---:|
| M1 | 78,624 | 20 | 600 | 0.208853 | 0.337791 | 0.878080 | 96.849159 |
| M4 | 78,624 | 20 | 600 | 0.208853 | 0.337791 | 0.864252 | 96.911422 |

The selected M4 angular convention was +1. On these selected configurations,
M1 and M4 share their defocus and magnitude estimates. The original binary
failure rate in the reported logs was 0% for both methods; the strict failure
count should be computed separately.

These are reference values for checking the reproduction. They were obtained
on 600 independent **synthetic** test samples, not on the 60 challenge cases
with hidden ground truth. They are not official challenge submission scores
and should not be directly compared with reference scores measured on a
different dataset. Numerical differences may arise from different software or
data versions.

### M1 outputs (inside `$OUT`)

| File/directory | Description |
|---|---|
| `config.json` | Experimental configuration |
| `generated_banks.json` | Locations and sizes of the saved splits |
| `dataset_inventory.json` | Nested data inventory |
| `datasets/N_26208/`, `datasets/N_52416/`, `datasets/N_78624/` | Saved training datasets |
| `training_coverage.csv` | Counts per training parameter bin |
| `training_labels.csv` | Ground truth and dose for training samples |
| `sample_count_sweep.csv` | Summary of results for all 15 validation configurations |
| `validation_all_settings.csv` | Per-sample validation results for every setting |
| `selected_model.json` | Selected model settings and bank locations |
| `test_summary.csv` | Independent test metrics |
| `test_results.csv` | Per-sample test truth, predictions, errors and scores |
| `failed_predictions.csv` | Original failure labels for validation/test |
| `predictions_knn_ctf.csv` | M1 predictions for 60 challenge CTF cases |
| `predictions.csv` | M1 CTF-only submission-format file |

### M1/M4 comparison outputs (inside `$COMP`)

| File/directory | Description |
|---|---|
| `orientation_sign_validation.csv` | Validation results for the angular conventions |
| `validation_comparison.csv` | Validation comparison across N and K |
| `validation_per_sample.csv` | Per-sample validation predictions |
| `selected_models.json` | Selected M1/M4 N, K and M4 angle sign |
| `test_comparison.csv` | Independent test summary for selected and matched settings |
| `test_per_sample.csv` | Per-sample test truth, predictions, errors and scores |
| `failed_test_predictions.csv` | Failures under the original criterion |
| `test_by_dose.csv`, other `test_by_*.csv` | Grouped test results |
| `mean_score_validation.png`, `orientation_MAE_deg_validation.png` | Validation comparison plots |
| `CTF_M1_M4_Comparison.docx` | Word report |
| `predictions_knn_ctf_M4.csv` | M4 predictions for 60 challenge CTF cases |
| `predictions_M4.csv` | M4 CTF-only submission-format file |
| `cache/` | Polar-alignment checkpoints |

The full output directory should be retained for reproducibility, including
worker shards, canonical banks, nested datasets and caches. Some of the
largest-dataset files are symbolic links, so they must be preserved together
with their targets. Save the final configuration, package list, source
revisions and logs alongside the scores.

## 9. Monitoring and restarting jobs

The following commands can be run on the login node:

```bash
squeue -u "$USER"
sacct -j JOB_ID --format=JobID,JobName,State,ExitCode,Elapsed
ls -lt R-ctf*.out | head
```

Replace `JOB_ID` with the numeric job ID. For example, inspect the relevant
log file using:

```bash
tail -f R-ctf_generate_JOB_ID_TASK_ID.out
# Or, for subsequent stages:
tail -f R-ctf_merge_JOB_ID.out
tail -f R-ctf_evaluate_JOB_ID.out
tail -f R-ctf_M1_M4_JOB_ID.out
```

Replace `TASK_ID` with the array task index when examining generation.
Press Ctrl+C to stop following a log; this does not terminate a job.

If an upstream job fails, downstream `afterok` dependencies cannot be
satisfied. Inspect the log, cancel only the identified blocked downstream jobs
with `scancel JOB_ID`, resolve the problem, and resubmit the affected stages
with new dependencies.

Completed stages need not be rerun:

- Completed generation: `sbatch run_ctf_merge.sh`.
- Completed merge: `sbatch run_ctf_evaluate.sh`.
- Completed M1 evaluation: `sbatch run_ctf_polar_comparison.sh`.
- Interrupted generation: resubmit the same array with identical experimental
  settings, worker count, and output path to reuse saved shards.
- Interrupted M4: resubmit the same M4 command after the old job terminates.
  The saved alignment checkpoints are reused if the source banks and settings
  remain identical.

To limit simultaneous generation workers to four without changing the eight
array indices, use `sbatch --array=0-7%4 run_ctf_generate.sh` and then attach
the merge/evaluation dependencies to that job. Do not submit overlapping jobs
that write to the same experiment directory. If inputs or parameters change,
start a fresh output directory instead of reusing incompatible caches.

## 10. Optional strict test tolerance audit

The distributed M1/M4 code includes the original failure criterion described
in Section 7. The stricter analysis can be reproduced directly from its saved
test predictions, without simulating new images or refitting either model.

Create the following Slurm script in the project directory:

```bash
cat > run_ctf_strict_summary.sh <<'SH'
#!/bin/bash
#SBATCH --job-name=ctf_strict_summary
#SBATCH --partition=general
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:15:00
#SBATCH --output=R-%x_%j.out

set -eo pipefail
source "${CTF_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}/ctf_common.sh"

python -u - "$CTF_OUTPUT_DIR/M1_M4_comparison_angle1_radial56" <<'PY'
from pathlib import Path
import sys
import pandas as pd
import numpy as np

folder = Path(sys.argv[1])
t = pd.read_csv(folder / "test_per_sample.csv")
t = t.loc[(t["split"] == "test") &
          (t["role"] == "selected model")].copy()

# Exclude the extra matched-M4 M1 rows to count each selected model once.
assert set(t["method"]) == {"M1", "M4"}
for method, g in t.groupby("method"):
    assert len(g) == 600 and g["sample_index"].nunique() == 600
    assert len(g[["N", "K"]].drop_duplicates()) == 1

columns = [
    "true_defocus_nm", "pred_defocus_nm",
    "true_astigmatism_nm", "pred_astigmatism_nm",
    "true_astigmatism_deg", "pred_astigmatism_deg"
]
assert np.isfinite(t[columns].to_numpy(dtype=float)).all()

t["exceeds_defocus"] = (
    t["pred_defocus_nm"] - t["true_defocus_nm"]
).abs() > 5
t["exceeds_magnitude"] = (
    t["pred_astigmatism_nm"] - t["true_astigmatism_nm"]
).abs() > 3
angle_error = (
    (t["pred_astigmatism_deg"] - t["true_astigmatism_deg"] + 90)
    % 180 - 90
).abs()
t["exceeds_orientation"] = angle_error > 10
t["failed_strict"] = (
    t["exceeds_defocus"] |
    t["exceeds_magnitude"] |
    t["exceeds_orientation"]
)

rows = []
for (method, n, k), g in t.groupby(["method", "N", "K"]):
    rows.append({
        "method": method, "N": n, "K": k,
        "samples": len(g),
        "defocus_over_5_nm": int(g["exceeds_defocus"].sum()),
        "magnitude_over_3_nm": int(g["exceeds_magnitude"].sum()),
        "orientation_over_10_deg": int(g["exceeds_orientation"].sum()),
        "failed_strict": int(g["failed_strict"].sum()),
        "passed_strict": int((~g["failed_strict"]).sum()),
        "mean_score": g["score"].mean()
    })

summary = pd.DataFrame(rows)
summary.to_csv(folder / "strict_test_summary.csv", index=False)
t.to_csv(folder / "strict_test_per_sample.csv", index=False)
t[t["failed_strict"]].to_csv(
    folder / "strict_test_failures.csv", index=False
)
print(summary.to_string(index=False))
PY
SH
```

Adapt the partition if necessary and submit only after M4 is complete:

```bash
sbatch run_ctf_strict_summary.sh
```

Inspect the strict results:

```bash
cat "$COMP/strict_test_summary.csv"
```

This generates a summary, complete per-sample results and a CSV of strict
failure cases in the M4 comparison directory. It preserves the original
Gaussian case scores and original M1/M4 results. The later, separately
distributed strict image-analysis scripts can provide failed-case images
in multiple domains; they are not required to reproduce the numeric
tolerance audit and are not contained in the two original archives.
Raw spatial images were not stored in the feature banks; regeneration
requires the matching simulator/environment and seed, and should be
identified as reconstruction rather than original stored data.

## 11. Challenge predictions

The M1 and M4 challenge prediction files contain CTF estimates for the 60 CTF
images, with case IDs and the three estimated parameters (defocus_nm,
astigmatism_nm, astigmatism_deg). Choose the model by validation performance.
The CTF-only `predictions.csv` and `predictions_M4.csv` also contain empty
diffraction fields to match the challenge submission column layout.

A combined Part A/Part B submission additionally requires the 32 diffraction
specimen and lattice-parameter predictions from a separate pipeline. The
CTF-only files are not full combined submissions; do not overwrite an existing
diffraction submission with them. The challenge's actual score requires the
organizer's hidden ground truth and official evaluation.


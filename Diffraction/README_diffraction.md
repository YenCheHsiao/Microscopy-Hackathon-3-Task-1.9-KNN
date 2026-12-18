# Reproducing diffraction analysis: global lattice-first KNN regression

This guide describes the diffraction task (Part B of the TEM-view Analysis &
Ground Truth challenge). The method predicts a continuous lattice parameter
from a diffraction pattern and then identifies the specimen from the estimated
lattice parameter. It uses one shared KNN reference bank for all specimens,
camera lengths and electron doses.

The workflow is implemented in the Google Colab notebook
`Diffraction_predic_specimen_from_Lattice.ipynb`. It generates noise-free
reference patterns with TEM-view, generates synthetic training and independent
evaluation examples, selects KNN settings on a validation set, evaluates the
selected model on a held-out synthetic test set, and produces predictions for
the 32 diffraction challenge images. A separate dose stress test evaluates
the selected model without retraining.

This README describes the configuration actually used in the notebook. It
does not describe the earlier distance-count grid adaptation (DCGA) method,
which uses a different prediction procedure.

## 1. Requirements and files

- Google Colab or an equivalent Python notebook environment with network
  access and sufficient RAM and disk space.
- Python 3, Node.js compatible with the pinned TEM-view simulator (Node.js
  20–22 is the supported environment used for the companion CTF pipeline),
  Git and the TEM-view kit.
- NumPy, SciPy, pandas, scikit-learn, Matplotlib, tqdm and python-docx.
- Access to the official challenge and simulator repositories.
- A CPU runtime is sufficient; a GPU is not required for this implementation.

The largest training feature array alone is approximately 0.49 GiB. Allow
several gigabytes of free disk space for the saved feature banks, duplicate
cached copies, temporary files, reports, archives and simulator software.

Distribute all four source files together:

```text
diffraction/
├── README_diffraction.md
├── Diffraction_predic_specimen_from_Lattice.ipynb
├── global_diffraction_knn_v2.py
├── label_global_diffraction_evaluation.py
└── diffraction_stress_evaluation.py
```

The notebook does not embed the three helper scripts; the corresponding
Python files are required for the cells that execute them. The first script
runs the main experiment. The second produces the labeled evaluation report.
The third runs the separate stress-test experiment.

## 2. Start a fresh Colab runtime

Open `Diffraction_predic_specimen_from_Lattice.ipynb` in Google Colab and
connect to a CPU runtime. Upload the three Python scripts into the Colab
working directory `/content/` using the Files sidebar. Alternatively, run
the following upload cell:

```python
from google.colab import files
files.upload()
```

Select the three Python scripts. Verify their locations and install any missing
Python libraries before running the notebook:

```python
from pathlib import Path
import subprocess
import sys

subprocess.run([
    sys.executable, "-m", "pip", "install", "-q",
    "numpy", "scipy", "pandas", "scikit-learn",
    "matplotlib", "tqdm", "python-docx"
], check=True)

for name in [
    "global_diffraction_knn_v2.py",
    "label_global_diffraction_evaluation.py",
    "diffraction_stress_evaluation.py"
]:
    assert (Path("/content") / name).is_file(), f"Missing: {name}"

subprocess.run(["node", "--version"], check=True)
```

The notebook uses absolute paths under `/content/`. On another system,
adjust all notebook and helper-script paths consistently. The Python
dependencies can be installed using the corresponding Python environment.
If the installed Node.js version is not compatible, install a supported
version (e.g. Node.js 22) before initializing TEM-view. For a reproduction
using a runtime with an incompatible Node.js version and available npm:

```python
import os
import subprocess

subprocess.run([
    "npm", "install", "--prefix", "/content/temview-node", "node@22"
], check=True)
os.environ["PATH"] = (
    "/content/temview-node/node_modules/.bin:" + os.environ["PATH"]
)
subprocess.run(["node", "--version"], check=True)
```

This optional cell modifies only the runtime setup, not the experimental
parameters. If an exact environment lockfile is available, use it rather
than resolving new package versions.

## 3. Initialize TEM-view (notebook cell 1)

Run the first original notebook code cell. It:

1. Clones the hackathon repository into
   `/content/TEM-view-hackathon-2026/`.
2. Reads the challenge's `TEMVIEW_COMMIT` file.
3. Clones the simulator into `/content/TEM-view-pinned/` and checks out the
   pinned commit.
4. Sets `TEMVIEW_ROOT` and adds the hackathon repository's **kit/** directory
   to the Python module path.
5. Imports `temview_kit`, connects to the simulator and selects the
   `generic200` preset.

Repositories:

- https://github.com/Advanced-EM/TEM-view-hackathon-2026
- https://github.com/Advanced-EM/TEM-view

A successful connection prints the module path and
`TEM-view successfully initialized.` The kit may apply its own compatibility
patch to the pinned simulator; the recorded notebook output includes a message
about such a patch.

### Record environment and data versions

The notebook uses the official pin specified in the challenge repository. The
exact simulator SHA was not printed in the recorded diffraction notebook
output. The companion CTF experiment used
`54f8bba11a448ea0872020695580ede2923d27b8`, but this does not independently
establish the diffraction run's SHA. Preserve the actual pin, repository
revisions, and software versions rather than assuming they are identical.

After the setup cell, the following optional cell records the version
information needed for a subsequent reproduction:

```python
import subprocess
import sys
from pathlib import Path

record = [
    f"Python: {sys.version}",
    "Node: " + subprocess.check_output(
        ["node", "--version"], text=True
    ).strip(),
    "Challenge commit: " + subprocess.check_output(
        ["git", "-C", str(KIT_DIR), "rev-parse", "HEAD"], text=True
    ).strip(),
    "Simulator commit: " + subprocess.check_output(
        ["git", "-C", str(SIM_DIR), "rev-parse", "HEAD"], text=True
    ).strip(),
    "Challenge simulator pin: " + SIM_COMMIT,
    "Installed Python packages:",
    subprocess.check_output(
        [sys.executable, "-m", "pip", "freeze"], text=True
    ),
]
Path("/content/diffraction_environment.txt").write_text(
    "\n".join(record), encoding="utf-8"
)
print("\n".join(record[:5]))
```

The recorded original notebook does not include a resolved package lockfile
or the exact challenge-repository revision. Therefore the experimental
configuration and recorded results can be reproduced procedurally, but exact
bit-for-bit equality is not guaranteed with newly resolved software or data
versions. Use the original source revisions and lockfile if available.

## 4. Generate the noise-free reference patterns (notebook cell 2)

Run the second original notebook code cell. It reads the challenge metadata
from:

```text
/content/TEM-view-hackathon-2026/challenges/03-analysis-ground-truth/data/cases.csv
```

It filters the diffraction cases and reads their camera lengths, reciprocal-space
calibrations and image dimensions. The simulator is configured in diffraction
mode with the `generic200` preset, accelerating voltage of 200 kV, the
specified specimen and camera length, and `realistic=False`.

The nominal lattice constants used by the regression and data generation code
are:

| Specimen | Identifier | Nominal lattice parameter (Å) |
|---|---|---:|
| Gold | au | 4.078 |
| Silicon | si | 5.431 |
| Strontium titanate (SrTiO3) | sto | 3.905 |

The five camera lengths and calibrated reciprocal-space pixel sizes in the
recorded notebook are:

| Camera length (mm) | Reciprocal-space calibration (Å⁻¹/pixel) |
|---:|---:|
| 600 | 0.01142205 |
| 800 | 0.00856654 |
| 1000 | 0.00685323 |
| 1500 | 0.00456882 |
| 2000 | 0.00342661 |

For each of the three specimens at each of the five camera lengths, the
simulator generates one clean pattern. Each acquisition is resampled by linear
interpolation to the matching challenge calibration and 256 x 256 image shape.
This produces **15 noise-free reference patterns**. The code checks their
dimensions, finite values and positive mean intensity.

The references are saved in memory as `reference_patterns[(specimen, camera)]`
and to:

```text
/content/diffraction_reference_patterns.npz
```

The cell also displays the 15 reference patterns. Keep the reference NPZ file:
the stress-test code checks that its templates match those used in training.

## 5. Generate synthetic data and run global KNN (notebook cell 3)

Run the third original notebook code cell. It sets the experimental
configuration and executes `global_diffraction_knn_v2.py`. For clarity, the
important settings from the notebook are:

```python
GLOBAL_DIFF_OVERRIDES = {
    "FULL_CAMERA_DOSE_GRID": True,
    "N_SAMPLES_LIST": [300, 600, 1000, 2000, 4000, 8000],
    "K_LIST": [3, 5, 10, 20],
    "N_VALIDATION": 600,
    "N_TEST": 600,
    "SEED": 42,
    "VALIDATION_SEED": 12345,
    "TEST_SEED": 54321,
    "LATTICE_SCALE_RANGE": (0.98, 1.02),
    "SMOOTH_SIGMA": 1.5,
    "DOWNSAMPLE": 2,
    "CAMERA_WEIGHT": 30.0,
    "DOSE_WEIGHT": 10.0,
    "FAILURE_TOLERANCE": 0.02,
    "MAX_FAILED_FIGURES": 12,
    "SHOW_FIGURES": True,
    "CACHE_BANKS": True,
    "OUTPUT_DIR": "/content/Global_Diffraction_KNN_Results_v2",
}

GLOBAL_DIFF_SKIP_RUN = False
exec(
    open("/content/global_diffraction_knn_v2.py").read(),
    globals(),
)
```

This explicit override is important: the standalone helper's default lattice
scale range and K list differ from the configuration used to obtain the
recorded results. Retain the notebook settings for reproduction.

### 5.1 Synthetic data generation

Four electron-dose settings are obtained from the challenge metadata:
50, 200, 1000 counts/pixel, and noise-free. The full camera-dose grid crosses the
five camera/calibration pairs with these four doses. It contains 20
camera-dose combinations: 17 observed in the challenge and three additional
combinations:

- 800 mm, 50 counts/pixel.
- 1000 mm, 50 counts/pixel.
- 1000 mm, noise-free.

Camera calibration is always paired with the corresponding camera length. With
three specimens, the grid contains **60 specimen–camera–dose strata**.

For each generated sample:

1. Select a specimen and camera-dose stratum. Each cycle randomly permutes
   all 60 strata, maintaining balanced coverage.
2. Uniformly draw a reciprocal-space scale factor s from [0.98, 1.02].
3. Scale the corresponding clean reference pattern about its center using
   linear interpolation. The true synthetic lattice parameter is:

   ```text
   a_true = a_nominal / s
   ```

4. Clip negative intensities to zero. For finite-dose cases, sample Poisson
   counts after normalizing the mean intensity to the selected dose. For
   noise-free cases, retain the scaled clean pattern.
5. Extract the image features and metadata features. Reject exact duplicate
   feature vectors across training, validation and test splits.

There are separate random seeds for data generation:

| Split | Seed | Samples |
|---|---:|---:|
| Largest training reference bank | 42 | 8,000 |
| Validation | 12345 | 600 |
| Independent test | 54321 | 600 |

The six training dataset sizes are 300, 600, 1,000, 2,000, 4,000 and 8,000.
They are nested prefixes of the largest generated bank, not separate
independently generated banks. The stratified generation distributes samples
as evenly as possible across the 60 categories; the 600-example validation
and test datasets each have exactly ten samples per category.

No hidden challenge labels or target-dependent distance filtering are used to
generate or select the training samples. The additional three camera-dose
settings are included in all three synthetic splits and therefore are not
unseen conditions in the independent test.

### 5.2 Feature extraction

Diffraction patterns are processed in the image domain (not with the CTF
Fourier-transform pipeline):

1. Apply log(1 + 100 × intensity / mean intensity).
2. Gaussian smooth with sigma = 1.5 pixels.
3. Normalize by the mean and standard deviation within a centered annular
   mask with radii from 5 to 126 pixels for the 256 x 256 patterns; set values
   outside the mask to zero.
4. Downsample by a factor of two, resulting in 128 x 128 = 16,384 image
   features.
5. Append five one-hot camera/calibration features and four one-hot dose
   features, resulting in 16,393 total features per pattern.

The camera and dose blocks are scaled by 30/sqrt(2) and 10/sqrt(2),
respectively, so a camera mismatch contributes 30² and a dose mismatch
contributes 10² to squared Euclidean distance. These are soft distance
penalties, not hard filters restricting neighbors to identical settings.

### 5.3 Lattice-first KNN regression

For each training dataset size N and neighbor count K, the method obtains the
K nearest synthetic reference features by exhaustive Euclidean-distance
search. Lattice parameters are estimated with inverse-distance weighting;
if one or more selected features have exactly zero distance, only the
zero-distance neighbors contribute.

The specimen is then determined by selecting the nominal lattice parameter
closest to the predicted lattice parameter. The regression uses the lattice
labels of **all K selected neighbors**. There is no specimen-voting
classifier or separately trained specimen-specific KNN.

The experiment compares all 24 combinations:

- N = 300, 600, 1,000, 2,000, 4,000, 8,000.
- K = 3, 5, 10, 20.

Each combination is evaluated on the same 600 validation samples. The best
configuration is selected by the highest mean validation score, with ties
resolved by lower lattice MAE, then smaller N, then smaller K. Only the
selected configuration is evaluated on the 600 independent test samples.
The selected model is then applied to all 32 challenge diffraction images.

### 5.4 Evaluation metrics

For a given case, the local implementation of the Gaussian diffraction score is:

```text
error_A = abs(predicted_lattice - true_lattice)
score = 50 * correct_specimen + 50 * exp(-(error_A / 0.02)^2)
```

The correct-specimen indicator is one for a correct classification and zero
otherwise. Scores range from 0 to 100; the mean score is averaged over all
evaluated samples. The code also reports specimen accuracy, mean absolute
lattice error (MAE), and the MAE among correctly classified samples.

A binary failure is defined as either an incorrect specimen or a lattice
error strictly greater than 0.02 Å. This failure count is separate from the
continuous score. Exact equivalence of this locally implemented metric to
the organizer's scoring script should be verified against the official
scorer if available.

## 6. Expected validation and independent test results

The notebook's recorded validation sweep selected **N = 8,000, K = 5**.
The complete 24-setting validation table is written to
`sample_count_sweep.csv`. The best K per training size was:

| N | Best validation K | Specimen accuracy (%) | Lattice MAE (Å) | Mean validation score |
|---:|---:|---:|---:|---:|
| 300 | 3 | 100 | 0.010853 | 86.825393 |
| 600 | 3 | 100 | 0.008260 | 90.841358 |
| 1,000 | 3 | 100 | 0.005291 | 94.899686 |
| 2,000 | 3 | 100 | 0.003212 | 97.706349 |
| 4,000 | 3 | 100 | 0.001794 | 99.183728 |
| 8,000 | 5 | 100 | 0.001223 | 99.605237 |

The recorded results for the selected model on the independent test set were:

| N | K | Samples | Specimen accuracy (%) | Lattice MAE (Å) | Mean score | Failure rate (%) |
|---:|---:|---:|---:|---:|---:|---:|
| 8,000 | 5 | 600 | 100 | 0.001152 | 99.645104 | 0 |

These are results on independently generated **synthetic** test patterns
using the same 15 clean reference templates and simulation assumptions.
They are not the official score of the challenge's 32 hidden-label images
and do not establish accuracy on arbitrary experimental diffraction patterns.

The chosen lattice-scaling interval also avoids overlap between the
generated Au and STO lattice ranges: the upper STO lattice bound is about
3.9847 Å and the lower Au bound about 3.9980 Å. A wider lattice range could
create overlap and make lattice-only specimen classification intrinsically
ambiguous. Do not generalize the reported 100% specimen accuracy outside
the tested domain.

## 7. Generate the labeled evaluation report (notebook cell 4)

Run the fourth original notebook code cell after the main experiment.
It executes `label_global_diffraction_evaluation.py` against
`GLOBAL_DIFF_OUTPUT_PATH`.

This step annotates saved predictions with the source run, split, N, K,
evaluation seed, training seed, scaling range and feature/distance settings.
It produces grouped results by specimen, dose, camera length, camera-dose
combination, and challenge versus additional camera-dose settings.

The reporting step does not generate new data, fit another KNN model or
modify the predictions. Validation results for different model settings
are kept separate, even though the same validation examples are evaluated
repeatedly.

## 8. Independent dose stress test (notebook cells 6 and 7)

The fifth original notebook cell is an optional submission-update operation,
described separately in Section 9. Skip it when reproducing evaluation
without a combined submission.

Run the sixth original notebook code cell to execute
`diffraction_stress_evaluation.py` using the model saved by the main
experiment. The notebook specifies:

```python
from pathlib import Path

DIFF_STRESS_RUN_DIR = Path(GLOBAL_DIFF_OUTPUT_PATH)
DIFF_STRESS_OPTIONS = {
    "SEED": 98765,
    "SAMPLES_PER_SPECIMEN_CAMERA": 10,
    "DOSES": [10, 20, 30, 40, 50, 200, 1000, None],
    "LATTICE_STRESS": False,
    "SAVE_ALL_PATTERNS": False,
    "SHOW_FIGURES": True,
    "SOURCE_SCRIPT": "/content/global_diffraction_knn_v2.py",
    "REFERENCE_FILE": "/content/diffraction_reference_patterns.npz",
}

DIFF_STRESS_SKIP_RUN = False
exec(
    open("/content/diffraction_stress_evaluation.py").read(),
    globals(),
)
```

The selected N and K are frozen. The stress test draws ten fresh lattice
values for every specimen–camera combination and evaluates the same lattice
values under each of the eight dose conditions. Thus, each dose has
3 x 5 x 10 = 150 samples, for a total of **1,200 stress-test samples**.
The lattice range remains [0.98, 1.02]; no lattice extrapolation is performed.

Doses 10, 20, 30 and 40 counts/pixel are absent from training. The code treats
an unseen dose as a new one-hot category, retaining the full mismatch distance
penalty against known training doses. It uses the same KNN distance and
regression rule and does not retrain on those stress cases.

The original notebook recorded:

| Dose (counts/pixel) | Seen in training? | Samples | Specimen accuracy (%) | Lattice MAE (Å) | Mean score | Failure rate (%) |
|---|---|---:|---:|---:|---:|---:|
| 10 | No | 150 | 100 | 0.009429 | 89.634774 | 12.666667 |
| 20 | No | 150 | 100 | 0.005039 | 94.657863 | 4.666667 |
| 30 | No | 150 | 100 | 0.003548 | 97.071207 | 0 |
| 40 | No | 150 | 100 | 0.002722 | 98.092565 | 0 |
| 50 | Yes | 150 | 100 | 0.002152 | 98.920964 | 0 |
| 200 | Yes | 150 | 100 | 0.001400 | 99.617155 | 0 |
| 1000 | Yes | 150 | 100 | 0.000985 | 99.749386 | 0 |
| Noise-free | Yes | 150 | 100 | 0.000541 | 99.917673 | 0 |

A total of 26 stress-test cases exceeded the lattice tolerance (19 at dose
10 and seven at dose 20), despite correct specimen classification. The
stress results show the effect of lower doses on lattice-parameter
estimation; they do not imply failures on the main independent 600-sample
test set. Use the grouped CSVs and camera–dose heatmap to investigate the
effect of camera length rather than inferring camera-specific failure rates
from this dose-averaged table.

The seventh notebook cell downloads the separate stress-test ZIP. The option
`SAVE_ALL_PATTERNS=False` means the stress code retains one worst-scoring
example per experimental condition rather than every raw pattern. All
per-sample settings, predictions and errors are saved in the stress CSVs.

## 9. Generate challenge submission predictions (optional notebook cell 5)

The selected model generates all 32 diffraction predictions automatically.
The results are stored in
`predictions_global_knn_diffraction.csv` and `predictions.csv` inside
`GLOBAL_DIFF_OUTPUT_PATH`. These are **diffraction-only** submission-format
files.

If a combined 92-case submission already exists from the CTF and diffraction
pipelines, upload it to `/content/predictions.csv` and run the fifth original
notebook code cell. The cell:

1. Reads the saved best-model settings.
2. Validates the 60 CTF and 32 diffraction IDs in the existing CSV against the
   new diffraction results.
3. Creates `predictions_before_global_knn.csv` if no such backup exists.
4. Replaces only the specimen and lattice fields of the 32 diffraction rows
   and verifies the 60 CTF rows are unchanged.
5. Saves a comparison of the old and new diffraction predictions.
6. Rewrites and downloads the combined `/content/predictions.csv`.

The combined CSV must already include all 92 cases for this specific cell.
If only diffraction evaluation or diffraction prediction files are desired,
skip it. Back up any existing submission before running this optional
overwrite operation. The CTF task is reproduced separately.

## 10. Locate and preserve the outputs

The main output directory is
`/content/Global_Diffraction_KNN_Results_v2/` by default, with a suffix
such as `_01` if that folder already exists. Use the returned global variable
`GLOBAL_DIFF_OUTPUT_PATH` to identify the current run rather than assuming
the default name.

```python
from pathlib import Path

run_dir = Path(GLOBAL_DIFF_OUTPUT_PATH)
print(run_dir)
print((run_dir / "selected_model.json").read_text())
print((run_dir / "test_summary.csv").read_text())
```

### Main result files

| File or directory | Description |
|---|---|
| `config.json` | Generator settings, template hashes, feature extraction and experiment configuration |
| `sample_category_counts.csv` | Coverage of the 60 strata for each split and training size |
| `sample_count_sweep.csv` | Validation summaries for all 24 N/K configurations |
| `validation_all_settings.csv` | Per-sample validation predictions for every configuration |
| `selected_model.json` | Selected N/K and validation/test scores |
| `best_global_knn_bank.npz` | Selected training features, labels, settings, hashes and K |
| `test_summary.csv` | Independent test performance |
| `test_results.csv` | Per-sample settings, truth, predictions, errors, failures and scores |
| `failed_predictions.csv` | Failed independent test predictions |
| `failed_figures/` | Up to 12 failed test examples (if any) |
| `by_dose.csv`, `by_camera.csv`, `by_specimen.csv`, `by_setting_group.csv`, `by_camera_dose.csv` | Grouped independent test results |
| `confusion_matrix.csv` | Specimen classification confusion matrix |
| `predictions_global_knn_diffraction.csv` | Selected model's 32 challenge predictions |
| `predictions_by_N/` | Challenge predictions using the validation-selected K for each N |
| `challenge_neighbors.csv` | Neighbor distances, labels and setting indices for challenge cases |
| `Global_Diffraction_KNN_Report.docx` | Main Word report |
| `labeled_evaluation/` | Annotated evaluation CSVs, plots and labeled Word report |
| `diffraction_stress_evaluation/` | Stress-test results, examples, plots and Word report |

The main script creates a ZIP immediately after the main experiment. It will
not include files generated later by the labeled-report and stress-test
cells. The stress-test cell creates its own ZIP, which is downloaded by the
last original notebook cell.

### Preserve the complete run

Colab's runtime filesystem is temporary. Download or copy the following
before ending the session:

- The result directory, including labeled evaluation and stress-test
  subdirectories.
- `diffraction_reference_patterns.npz`.
- `Global_Diffraction_KNN_Results_v2_cache/` (the cached full training,
  validation and test banks; stored alongside the output directories).
- `diffraction_environment.txt`, if generated in Section 3.
- The notebook and source scripts, and any combined submission and its backup.

To create a fresh archive of the main result directory **after** all evaluation
cells have finished:

```python
from pathlib import Path
import shutil
from google.colab import files

run_dir = Path(GLOBAL_DIFF_OUTPUT_PATH)
archive = shutil.make_archive(
    str(run_dir) + "_complete", "zip", root_dir=run_dir
)
files.download(archive)
```

The reference NPZ, cache directory and environment record are outside the main
result directory by default; preserve them separately. This is especially
important for the stress test, which checks the exact training-template hashes
and checks for overlap with the saved banks when the cache files are available.

## 11. Troubleshooting

- **ModuleNotFoundError: temview_kit** — run the first notebook cell and ensure
  `KIT_DIR / "kit"` (not just the repository root) is in `sys.path`.
- **Missing helper Python file** — upload the three source scripts listed in
  Section 1 into `/content/`.
- **reference_patterns is required** — run cell 2 before the main experiment.
  If reusing saved references, load them into the same dictionary format:

  ```python
  import numpy as np

  with np.load(
      "/content/diffraction_reference_patterns.npz", allow_pickle=False
  ) as z:
      reference_patterns = {
          (key.rsplit("_", 1)[0], int(key.rsplit("_", 1)[1])): z[key].copy()
          for key in z.files
      }
  ```

- **Template differs from original training** — use the exact saved reference
  patterns from the matching training run. Do not bypass the template hash
  checks.
- **Out-of-date output path** — use `GLOBAL_DIFF_OUTPUT_PATH` to refer to the
  returned output directory rather than a previous run with the same name.
- **Out-of-date or incompatible cache** — preserve important existing data,
  then use a fresh, separately named output directory and cache for a new
  configuration. Exact template hashes, settings and seeds determine cache
  identity.
- **Missing combined predictions.csv** — skip the optional fifth notebook cell
  unless a 92-row combined submission is available.
- **Reset Colab runtime** — restore the saved files or run the setup and
  reference-generation cells again, then rerun the main experiment with
  the original settings.


# Microscopy Hackathon 3 — Task 1.9: KNN-Based TEM Image Analysis

This repository contains a reproducible nearest-neighbor-based approach to
the CTF estimation and diffraction analysis tasks of the TEM-view
[Analysis & Ground Truth challenge](https://github.com/Advanced-EM/TEM-view-hackathon-2026/tree/main/challenges/03-analysis-ground-truth).
Synthetic data generated with the [TEM-view simulator](https://github.com/Advanced-EM/TEM-view)
are used to construct labeled reference datasets for K-nearest-neighbor (KNN)
regression. The two tasks are implemented independently and can be reproduced
using the workflows in their respective directories.

## Repository structure

| Directory or file | Description |
|---|---|
| [ctf/](ctf/) | CTF estimation using conventional Cartesian KNN (M1) and hybrid Cartesian–polar KNN (M4), with Slurm scripts for HPC |
| [ctf/README.md](ctf/README.md) | Complete CTF reproduction instructions, settings and evaluation |
| [Diffraction/](Diffraction/) | Global lattice-first KNN regression, specimen identification and dose stress testing |
| [Diffraction/README.md](Diffraction/README.md) | Complete diffraction reproduction instructions |
| [Diffraction notebook](Diffraction/Diffraction_predic_specimen_from_Lattice.ipynb) | Google Colab workflow for the diffraction experiment |
| [Final Documentation.docx](Final%20Documentation.docx) | Project report |
| [LICENSE](LICENSE) | MIT license |

## Methods

### Part A — CTF estimation

The CTF workflow estimates defocus, astigmatism magnitude and astigmatism
orientation from synthetic TEM images. The simulator is configured with the
generic200 preset, an accelerating voltage of 200 kV and a spherical
aberration coefficient of 1.2 mm. Balanced data are generated over defocus
(−150 to −20 nm), astigmatism magnitude (0 to 42 nm), axial orientation
(0 to 180°) and four electron doses (50, 200, 1000 counts/pixel and
noise-free). The training intervals are 5 nm, 3 nm and 10°, respectively,
yielding 26,208 joint parameter bins.

| Method | Description |
|---|---|
| M1 | Distance-weighted KNN regression using normalized Cartesian Fourier power spectra |
| M4 | Hybrid approach retaining Cartesian estimates for defocus and magnitude while using a rotation-aligned polar-spectrum search for orientation |

Three nested training dataset sizes (26,208, 52,416 and 78,624) and five
neighbor counts (K = 1, 3, 5, 10 and 20) are evaluated. M4 uses the same
reference datasets as M1. Both methods are selected using validation scores
rather than test results.

### Part B — Diffraction analysis

The diffraction workflow generates clean reference patterns for Au, Si and
SrTiO3 at camera lengths of 600, 800, 1000, 1500 and 2000 mm. The four
electron-dose settings are 50, 200, 1000 counts/pixel and noise-free. This
creates 60 specimen–camera–dose strata. Synthetic examples are produced by
scaling the reference patterns within [0.98, 1.02] in reciprocal space and
adding dose-dependent Poisson noise.

A single global KNN regressor estimates the lattice parameter through
inverse-distance weighting. The specimen is then identified by comparing the
estimated lattice parameter with the three nominal lattice constants.
Camera/calibration and dose metadata contribute soft penalties to the
feature distance. No separate specimen-specific model or majority-vote
classifier is required.

Six nested training dataset sizes (300, 600, 1000, 2000, 4000 and 8000) and
four neighbor counts (K = 3, 5, 10 and 20) are evaluated.

## Reported results

Both tasks use 600 synthetic validation samples for model selection and
600 independently generated synthetic test samples for final evaluation.
The model configurations and mean scores below are from the independent
test evaluations.

### CTF estimation

| Method | Training N | K | Defocus MAE (nm) | Astigmatism MAE (nm) | Orientation MAE (°) | Mean CTF score (/100) |
|---|---:|---:|---:|---:|---:|---:|
| M1 — Cartesian KNN | 78,624 | 20 | 0.208853 | 0.337791 | 0.878080 | 96.849159 |
| M4 — Hybrid polar KNN | 78,624 | 20 | 0.208853 | 0.337791 | 0.864252 | **96.911422** |

### Diffraction analysis

| Method | Training N | K | Specimen accuracy | Lattice MAE (Å) | Mean diffraction score (/100) | Failure rate |
|---|---:|---:|---:|---:|---:|---:|
| Global lattice-first KNN | 8,000 | 5 | 100% | 0.001152 | **99.645104** | 0% |

For diffraction, a failure is an incorrect specimen prediction or a lattice
parameter error exceeding 0.02 Å. For CTF, the original and strict tolerance
failure definitions are described separately in the CTF guide.

**Interpretation:** These are local scores on independent synthetic test
sets, not official challenge submission scores on hidden ground-truth
images. The synthetic test sets share the simulation assumptions used to
construct the reference banks; the results do not demonstrate performance
on arbitrary experimental microscopy data. A separate diffraction stress
test extends the evaluation to unseen low-dose conditions.

## Reproduce the experiments

Clone the repository:

```bash
git clone https://github.com/YenCheHsiao/Microscopy-Hackathon-3-Task-1.9-KNN.git
cd Microscopy-Hackathon-3-Task-1.9-KNN
```

### CTF: HPC with Slurm

1. Enter the [ctf/](ctf/) directory.
2. Follow the [CTF reproduction guide](ctf/README.md) to configure Conda and
   the local Slurm partition and install the dependencies and pinned
   simulator. Create the installation wrapper as described in the guide.
3. Run the optional smoke test.
4. Submit the generation, merging, M1 evaluation and M4 comparison jobs in
   that order, using the Slurm dependencies provided in the guide.
5. Inspect the selected model configuration, independent test results and
   optional strict tolerance audit.

CPU resources are sufficient. The provided shell scripts contain site-specific
setup paths that must be configured for the HPC installation.

### Diffraction: Google Colab

1. Open the [diffraction notebook](Diffraction/Diffraction_predic_specimen_from_Lattice.ipynb)
   in Colab and connect to a runtime.
2. Follow the [diffraction reproduction guide](Diffraction/README.md) to
   upload the accompanying Python scripts and install dependencies.
3. Run the TEM-view setup and reference-pattern generation cells, followed
   by the global KNN experiment and labeled-evaluation report.
4. Run the optional independent dose stress test without retraining the model.
5. Download the results, reports and challenge predictions. Skip the
   optional combined submission update unless a valid existing combined
   submission is available.

A CPU runtime is sufficient for this workflow. Both pipelines obtain
the challenge data and simulator from the official repositories, using the
challenge's simulator pin. The individual reproduction guides record the
known version information and discuss the limitations of exact environment
reproduction.

## Challenge submission

Each workflow generates predictions in the requested submission format:
60 CTF cases and 32 diffraction cases, respectively. A combined submission
must contain all 92 cases, with the appropriate defocus, astigmatism,
orientation, specimen and lattice fields. Preserve the predictions for the
other task when updating a combined submission.

## Acknowledgments and license

This project uses the TEM-view simulator and challenge infrastructure from
the [Advanced-EM TEM-view Hackathon 2026 repository](https://github.com/Advanced-EM/TEM-view-hackathon-2026).
The code in this repository is released under the [MIT License](LICENSE).
The upstream simulator and challenge data remain subject to their respective
terms.

# FAST-DRAG and Cosine-DRAG Single-Qubit Control

This Physics 763 project studies FAST-DRAG following [Hyyppa et al., PRX Quantum 5, 030353 (2024)](https://doi.org/10.1103/PRXQuantum.5.030353), with cosine DRAG as a comparison. It has two parts:

- **QuTiP simulations:** pulse design, calibration, and gate-error/leakage calculations in `Phys763_Final_Project_QuTiP/`.
- **QoLab experiments:** calibration and randomized benchmarking on a QoLab transmon. Project-developed or modified code is in `1Q_calibrations/` and `calibration_utils/`.

The [final report](report/Phys763_FAST_DRAG_final_report.pdf), LaTeX source, and figures are in `report/`.

## Contents

| Path | Contents |
|---|---|
| `1Q_calibrations/` | FAST Power Rabi, phase-error amplification, BangBang, frame diagnostics, and phase-corrected RB nodes |
| `calibration_utils/` | Supporting pulse-design and calibration utilities |
| `Phys763_Final_Project_QuTiP/` | Simulation code, notebooks, and saved scans |
| `Phys763_Final_Project_QoLab_DATA/` | Experimental archives for both pulse types at 20, 28, and 32 ns |
| `report/` | Final report source, PDF, and `report_images/` |

The two root notebooks reproduce the experimental RB comparison (`Phys763_Experimental_RB_Calibration_Comparison.ipynb`) and gate-error/leakage duration plots (`Phys763_Gate_Error_Leakage_vs_Duration.ipynb`).

## Hardware setup

An existing configured [qolab-start](https://github.com/qolaboration/qolab-start) installation is required. Merge the project extensions into these locations, preserving subdirectories and existing framework files:

| Source | Destination inside `qolab-start` |
|---|---|
| `1Q_calibrations/` | `qualibration_graphs/superconducting/calibrations/1Q_calibrations/` |
| `calibration_utils/` | `qualibration_graphs/superconducting/calibration_utils/` |

The upstream framework is obtained separately; this repository contains project extensions and adaptations.

## Reading the data

### QoLab experiments

`Phys763_Final_Project_QoLab_DATA/` contains six archives named by pulse type (`cosine` or `fast`), duration (20, 28, or 32 ns), and date. Within each archive, `#...` folders identify individual calibration or RB runs.

- `figures.*.png`: saved plots for a quick overview.
- `node.json` and `data.json`: run parameters, result metadata, and saved-file references.
- `ds_raw.h5` and `ds_fit.h5`, where present: measured datasets and fitted results.
- `quam_state/`: configuration snapshots. State JSON files retain only `qubits.q1` and cannot be loaded as complete hardware configurations; `wiring.json` was not modified.

### QuTiP simulations

`Phys763_Final_Project_QuTiP/output/` groups results by pulse family, run type, and timestamp. In duration-scan folders:

- `coarse_duration_summary.png`: overview of the scan.
- `sweep_summary.pkl`: numerical summary across gate durations.
- `calibration_results_tg_*.pkl`: results for individual gate durations.
- `tg_*.log`, when present: execution logs.

Use the root duration-comparison notebook to read the selected scans and compare them with experiment.

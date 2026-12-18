# FAST-DRAG and Cosine-DRAG Single-Qubit Control

A Physics 763 final project comparing cosine DRAG and FAST-DRAG using QuTiP simulations and QoLab transmon experiments, including calibration, randomized benchmarking (RB), and the final report.

**This repository provides project-developed or modified extensions, not the complete `qolab-start` framework.** Upstream code remains attributed to its original authors; retain applicable notices when using modified files.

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

First install and configure [qolab-start](https://github.com/qolaboration/qolab-start) following the [upstream documentation](https://start.docs.qolab.ai). Merge this project's files into the following locations, preserving subdirectories:

| Source | Destination inside `qolab-start` |
|---|---|
| `1Q_calibrations/` | `qualibration_graphs/superconducting/calibrations/1Q_calibrations/` |
| `calibration_utils/` | `qualibration_graphs/superconducting/calibration_utils/` |

Back up same-named files before merging; do not replace entire upstream directories. The nodes depend on upstream routines and the QUA/QUAM/QUAlibrate environment. Use your own authorized hardware configuration.

**Q1-only snapshots:** Published `state.json` and `state_q1_*.json` retain only `qubits.q1`; other qubits and top-level configuration were removed. These are parameter records, **not loadable, complete hardware configurations**; references to omitted objects may remain. This reduction did not modify `wiring.json` or sanitize other archived files.

## Offline analysis

Use Python 3.12 with `requirements-offline.txt`. These pins describe the tested release environment, not necessarily the original acquisition environment. The inherited `pyproject.toml` and `uv.lock` concern the hardware environment.

From the repository root, with [uv](https://docs.astral.sh/uv/) installed, run in PowerShell:

```powershell
uv venv .venv-offline --python 3.12
uv pip install --python .venv-offline/Scripts/python.exe -r requirements-offline.txt
.\.venv-offline\Scripts\python.exe -m ipykernel install --user --name fast-drag-offline --display-name "FAST-DRAG offline (Python 3.12)"
.\.venv-offline\Scripts\python.exe -m jupyterlab
```

Select the **FAST-DRAG offline (Python 3.12)** kernel and run either root notebook from top to bottom. Preserve the directory structure and archived data. Figures and source tables are saved in `report/report_images/`, with additional RB outputs in `report/analysis/fig4_experimental_rb/`. No hardware access or new simulation sweep is needed.

For new simulations, run notebooks with `Phys763_Final_Project_QuTiP/` as the working directory so local modules resolve.

## Report and interpretation

Read [the final report](report/Phys763_FAST_DRAG_final_report.pdf) for methods and results. To rebuild it, run `pdflatex -interaction=nonstopmode -halt-on-error Phys763_FAST_DRAG_final_report.tex` twice from `report/` using a LaTeX installation with REVTeX 4.2.

Simulation single-gate errors and experimental RB-derived estimates are different metrics. Experimental squares show the lowest archived estimate per pulse type and duration; leakage is simulation-only. Simulated durations include 1 ns padding. Three-state readout and leakage RB remain future work.

## Acknowledgments

FAST-DRAG follows E. Hyypp? et al., *PRX Quantum* **5**, 030353 (2024), [doi:10.1103/PRXQuantum.5.030353](https://doi.org/10.1103/PRXQuantum.5.030353). This individual project received substantial assistance from Codex with programming, analysis, and report preparation. Literature figures are attributed in the report.

"""Offline q2 design; reads state.json, prints result, writes nothing.

From project root:
  $env:PYTHONPATH = "$PWD/qualibration_graphs/superconducting"
  .\.venv\Scripts\python.exe -m calibration_utils.fast_drag.example_design
"""
import json
from pathlib import Path
from .design import design_from_state


def main():
    superconducting = Path(__file__).resolve().parents[2]
    state_path = superconducting / "calibrations/1Q_calibrations/quam_state/state.json"
    # Explicit 32 ns design; changing duration requires recomputing coefficients.
    result = design_from_state(state_path, duration_ns=32, qubit="q2", variant="L")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

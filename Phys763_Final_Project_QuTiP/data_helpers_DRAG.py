"""Save parameter snapshots and numerical data without pickling Python objects."""

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import ArrayLike


def _json_value(value: Any) -> Any:
    """Convert NumPy parameters to JSON values; undefined floats become null."""
    if isinstance(value, dict):
        return {key: _json_value(item) for key, item in value.items()}
    if isinstance(value, np.ndarray):
        return _json_value(value.tolist())
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    if isinstance(value, np.generic):
        return _json_value(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, Path):
        return str(value)
    return value


def save_parameters(path: str | Path, parameters: dict[str, Any]) -> Path:
    """Save nested parameter dictionaries as JSON (no operators or functions).

    NumPy arrays become lists; NaN/inf placeholders become null (loaded as None).
    Complex numerical data belong in save_data instead. Existing files overwrite.
    """
    text = json.dumps(_json_value(parameters), indent=2, ensure_ascii=False,
                      allow_nan=False)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text + "\n", encoding="utf-8")
    return path


def save_data(path: str | Path, data: dict[str, ArrayLike]) -> Path:
    """Save a flat dictionary of arrays/scalars as compressed NPZ.

    Complex numbers retain their phase and dtype. Use keys such as
    'pulse_I', 'spectrum_Q', or 'average_fidelity'; do not pass nested dicts,
    callbacks, Qobj, or Result objects. Existing files overwrite.
    """
    arrays = {name: np.asarray(value) for name, value in data.items()}
    if any(array.dtype.hasobject for array in arrays.values()):
        raise TypeError("Data must contain numeric/string arrays, not Python objects.")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    return path


def save_run(
    parameters: dict[str, Any],
    data: dict[str, ArrayLike],
    output_dir: str | Path = "output/final_project/runs",
    run_name: str | None = None,
) -> Path:
    """Create a new run folder with parameters.json and data.npz.

    Paths are relative to the current working directory. Explicit run names
    must be a single folder name. Existing run folders are never overwritten.
    Include units, input-state labels and scan-axis order in parameters.
    """
    name = run_name or datetime.now(timezone.utc).strftime("run_%Y%m%d_%H%M%S_%fZ")
    if name in (".", "..") or "/" in name or "\\" in name or ":" in name:
        raise ValueError("run_name must be a single folder name.")
    folder = Path(output_dir) / name
    folder.mkdir(parents=True, exist_ok=False)
    save_parameters(folder / "parameters.json", parameters)
    save_data(folder / "data.npz", data)
    return folder


def load_run(folder: str | Path) -> tuple[dict, dict[str, np.ndarray]]:
    """Return (parameters, data); no simulation or QuTiP import is needed."""
    folder = Path(folder)
    parameters = json.loads((folder / "parameters.json").read_text(encoding="utf-8"))
    with np.load(folder / "data.npz", allow_pickle=False) as archive:
        data = {name: archive[name] for name in archive.files}
    return parameters, data


def results_to_arrays(results: dict[str, Any], include_states: bool = False) -> dict:
    """Extract named QuTiP results into a flat dictionary for save_data.

    Keys: '<label>_time', '<label>_expect', '<label>_rho_final', and optionally
    '<label>_rho'. Kets are converted to density matrices. Full trajectories
    require store_states=True during simulation; final states must be stored.
    Outputs are arrays, not reconstructed QuTiP Result objects on loading.
    """
    data = {}
    for label, result in results.items():
        data[f"{label}_time"] = np.asarray(result.times)
        data[f"{label}_expect"] = np.asarray(result.expect)
        state = result.final_state
        data[f"{label}_rho_final"] = (state.proj() if state.isket else state).full()
        if include_states:
            if not result.states:
                raise ValueError("Re-run simulation with store_states=True first.")
            data[f"{label}_rho"] = np.asarray([
                (state.proj() if state.isket else state).full()
                for state in result.states
            ])
    return data

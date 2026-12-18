from dataclasses import dataclass

import numpy as np
import xarray as xr
from qualibrate import QualibrationNode
from calibration_utils.reference_iq import normalize_reference_iq, calibration_signal, references_valid


@dataclass
class FitParameters:
    amplitude_factor: float
    amplitude: float
    rms_error: float
    minimum_at_boundary: bool
    iq_reference_valid: bool
    success: bool


def process_raw_dataset(ds: xr.Dataset, node: QualibrationNode) -> xr.Dataset:
    """Prepare the measured dataset for calibration analysis."""
    return normalize_reference_iq(ds, node)


def fit_raw_data(ds: xr.Dataset, node: QualibrationNode) -> tuple[xr.Dataset, dict[str, FitParameters]]:
    """Select the measured sweep minimum; no parametric curve fit is imposed."""
    # Keep N=0 as a reference, but exclude it from the calibration objective.
    loss = ((calibration_signal(ds).sel(repetitions=slice(1, None)) - node.parameters.target_probability) ** 2).mean("repetitions", skipna=False)
    ds_fit = xr.Dataset({"loss": loss})
    fit_results = {}
    for qubit in node.namespace["qubits"]:
        curve = loss.sel(qubit=qubit.name)
        best = int(np.argmin(np.where(np.isfinite(curve.values), curve.values, np.inf)))
        optimum = float(curve.amp_factor[best])
        boundary = best in (0, curve.size - 1)
        success = bool(references_valid(ds, qubit.name) and np.isfinite(curve.values).all() and np.ptp(curve.values) > 0 and not boundary)
        fit_results[qubit.name] = {
            "amplitude_factor": optimum,
            "amplitude": float(qubit.xy.operations[node.parameters.operation].amplitude * optimum),
            "rms_error": float(np.sqrt(curve.values[best])),
            "minimum_at_boundary": boundary,
            "iq_reference_valid": references_valid(ds, qubit.name),
            "success": success,
        }
    return ds_fit, {name: FitParameters(**result) for name, result in fit_results.items()}


def log_fitted_results(fit_results: dict, log_callable=None):
    log = log_callable or print
    for name, result in fit_results.items():
        if not result["iq_reference_valid"]:
            log(f"{name}: INVALID IQ references; no calibration update will be applied.")
        log(f"{name}: amplitude_factor={result['amplitude_factor']:.6g}, boundary={result['minimum_at_boundary']}")

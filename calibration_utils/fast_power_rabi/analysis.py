"""FAST X90 calibration: use half the fitted pi amplitude for a single pulse."""
import numpy as np
from calibration_utils.power_rabi.analysis import (
    fit_raw_data as _fit_raw_data, log_fitted_results, process_raw_dataset,
)
from quam_config.instrument_limits import instrument_limits


def fit_raw_data(ds, node):
    fit, results = _fit_raw_data(ds, node)
    single = node.parameters.max_number_pulses_per_sweep == 1
    if single:
        fit["pi_amp_prefactor"] = fit.opt_amp_prefactor.copy()
        fit["pi_amp"] = fit.opt_amp.copy()
        fit["opt_amp_prefactor"] = fit.opt_amp_prefactor / 2
        fit["opt_amp"] = fit.opt_amp / 2
    fit.opt_amp.attrs = {"long_name": "FAST X90 amplitude", "units": "V"}
    fit.opt_amp_prefactor.attrs = {"long_name": "FAST X90 amplitude factor", "units": ""}
    lo, hi = float(ds.amp_prefactor.min()), float(ds.amp_prefactor.max())
    for q in node.namespace["qubits"]:
        row = fit.sel(qubit=q.name)
        factor, amplitude = float(row.opt_amp_prefactor), float(row.opt_amp)
        # Do not accept an extrapolated pi peak from a partial single-pulse sweep.
        measured_factor = float(row.pi_amp_prefactor) if single else factor
        pulse = q.xy.operations[node.parameters.operation]
        limit = instrument_limits(q.xy)
        peak = np.max(np.abs(pulse.waveform_function())) * abs(factor)
        valid = bool(np.isfinite([factor, amplitude, peak, measured_factor]).all()
                     and amplitude > 0 and lo <= measured_factor <= hi
                     and amplitude < limit.max_x180_wf_amplitude
                     and peak < limit.max_wf_amplitude)
        fit["success"].loc[{"qubit": q.name}] = valid
        results[q.name].opt_amp_prefactor = factor
        results[q.name].opt_amp = amplitude
        results[q.name].success = valid
    return fit, results

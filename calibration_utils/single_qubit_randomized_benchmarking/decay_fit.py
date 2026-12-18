"""RB-local exponential fit, including short logarithmic sweeps and safe failures."""
import logging
import warnings
import numpy as np
import xarray as xr
from scipy.optimize import curve_fit, OptimizeWarning

LABELS = ["a", "offset", "decay", "a_a", "a_offset", "a_decay",
          "offset_a", "offset_offset", "offset_decay", "decay_a", "decay_offset", "decay_decay"]


def _fit_curve(x, y):
    failed = np.full(12, np.nan)
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if len(x) < 4 or not np.isfinite(x).all() or not np.isfinite(y).all() or np.any(np.diff(x) <= 0):
        return failed
    scale = np.ptp(y)
    if scale <= 32*np.finfo(float).eps*max(1., np.max(np.abs(y))):
        return failed
    # Scale both axes: raw-I contrast can be tiny compared with its offset.
    baseline, span = np.mean(y), x[-1]-x[0]
    z, t = (y-baseline)/scale, (x-x[0])/span
    count = max(1, min(3, len(x)//4))
    amplitude = np.mean(z[:count])-np.mean(z[-count:])
    if abs(amplitude) < .01:
        amplitude = z[0]-z[-1]
    def model(t, a, offset, decay):
        return a*np.exp(decay*t)+offset
    candidates = []
    for rate in (-.2, -1., -5.):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", OptimizeWarning)
                fit, cov = curve_fit(model, t, z, p0=[amplitude,z[-1],rate],
                                     bounds=([-np.inf,-np.inf,-1000],[np.inf,np.inf,-1e-9]), maxfev=20000)
            if np.isfinite(fit).all() and np.isfinite(cov).all():
                candidates.append((np.sum((z-model(t,*fit))**2),fit,cov))
        except (RuntimeError, ValueError, FloatingPointError, OptimizeWarning):
            continue
    if not candidates:
        logging.getLogger(__name__).warning("RB exponential fit failed; retaining raw data without a fidelity update.")
        return failed
    _, fit, cov = min(candidates, key=lambda item:item[0])
    a, offset, decay = fit
    # Transform back to a*exp(decay*x)+offset and its covariance.
    e = np.exp(-decay*x[0]/span)
    jac = np.array([[scale*e,0,-scale*a*e*x[0]/span],[0,scale,0],[0,0,1/span]])
    result = np.array([scale*a*e, baseline+scale*offset, decay/span])
    covariance = jac@cov@jac.T
    # An unresolved rate is not a reliable calibration result.
    if abs(result[2]) <= np.sqrt(max(covariance[2,2],0)):
        return failed
    return np.concatenate([result,covariance.ravel()])


def fit_decay_exp(da, dim):
    result = xr.apply_ufunc(_fit_curve, da[dim], da,
        input_core_dims=[[dim],[dim]], output_core_dims=[["fit_vals"]],
        vectorize=True, output_dtypes=[float])
    return result.assign_coords(fit_vals=LABELS)

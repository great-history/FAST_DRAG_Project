"""Hardware samples with explicit QUAM sign/units conventions.

This module does not determine amplitude, DRAG coefficient, or virtual-Z correction.
The alpha parameter is QUAM's DRAG coefficient, NOT signed physical anharmonicity.
"""
import numpy as np
from .basis import envelope_and_derivative


def drag_fast_pulse_waveforms(*, amplitude, length, coefficients, alpha,
                             anharmonicity, detuning=0.0, sampling_rate=1e9):
    """length in ns, frequencies in Hz; coefficients must sum to one.

    I0=A*sum(c_n*g_n); Q0=alpha*dI0/dt / (2*pi*(anharmonicity-detuning)).
    This follows installed QUAM's convention, not an implicit paper-beta mapping.
    Pulse support is [0, length ns]; hardware samples exclude the right endpoint.
    Unlike QUAM cosine's length-dt convention, design and sampling both use length.
    """
    if not np.isfinite([amplitude, length, alpha, anharmonicity, detuning, sampling_rate]).all():
        raise ValueError("All scalar parameters must be finite")
    if length <= 0 or sampling_rate <= 0:
        raise ValueError("length and sampling_rate must be positive")
    count = length*1e-9*sampling_rate
    if not np.isclose(count, round(count), rtol=0, atol=1e-8):
        raise ValueError("Duration must contain an integer number of samples")
    if round(count) < 2:
        raise ValueError("At least two samples are required")
    c = np.asarray(coefficients, dtype=float)
    if c.ndim != 1 or not c.size or not np.isfinite(c).all() or not np.isclose(c.sum(), 1.0):
        raise ValueError("Use finite shape coefficients normalized to sum=1")
    t = np.arange(round(count))/sampling_rate
    shape, derivative = envelope_and_derivative(t, length*1e-9, c)
    denom = 2*np.pi*(anharmonicity-detuning)
    if denom == 0 and alpha != 0:
        raise ValueError("DRAG denominator is zero")
    quadrature = np.zeros_like(shape) if alpha == 0 else amplitude*alpha*derivative/denom
    z = (amplitude*shape + 1j*quadrature)*np.exp(2j*np.pi*detuning*t)
    return z.real.tolist(), z.imag.tolist()

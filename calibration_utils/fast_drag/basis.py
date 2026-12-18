"""Pure NumPy FAST basis. Time in seconds; frequency in Hz."""
import numpy as np


def cosine_basis(t_s, duration_s, n_terms=4, derivative=False):
    if not np.isfinite(duration_s) or duration_s <= 0:
        raise ValueError("duration_s must be positive")
    if not isinstance(n_terms, int) or n_terms < 1:
        raise ValueError("n_terms must be a positive integer")
    t = np.asarray(t_s, dtype=float)
    n = np.arange(1, n_terms + 1)
    phase = 2 * np.pi * t[..., None] * n / duration_s
    values = (2 * np.pi * n / duration_s) * np.sin(phase) if derivative else 1 - np.cos(phase)
    return np.where(((t >= 0) & (t <= duration_s))[..., None], values, 0.0)


def basis_fourier(f_hz, duration_s, n_terms=4):
    """Integral g_n(t) exp(-2 pi i f t) dt, shape (..., n_terms)."""
    if not np.isfinite(duration_s) or duration_s <= 0:
        raise ValueError("duration_s must be positive")
    x = np.asarray(f_hz, dtype=float)[..., None] * duration_s
    n = np.arange(1, n_terms + 1)
    def window(y):
        return np.exp(-1j * np.pi * y) * np.sinc(y)
    return duration_s * (window(x) - (window(x-n) + window(x+n))/2)


def envelope_and_derivative(t_s, duration_s, coefficients):
    c = np.asarray(coefficients, dtype=float)
    if c.ndim != 1 or not c.size or not np.isfinite(c).all():
        raise ValueError("coefficients must be a nonempty finite vector")
    return (cosine_basis(t_s, duration_s, len(c)) @ c,
            cosine_basis(t_s, duration_s, len(c), derivative=True) @ c)

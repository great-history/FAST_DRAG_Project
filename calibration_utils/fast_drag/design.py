"""FAST Eq. (5) with Appendix F heuristic; no experimental optimization.
Source: https://arxiv.org/html/2402.17757v2
All public frequencies are Hz, times seconds. Shape coefficients sum to one.
"""
from dataclasses import dataclass, asdict
import json
from pathlib import Path
import numpy as np
from scipy.integrate import quad_vec
from .basis import basis_fourier


@dataclass(frozen=True)
class FastHyperparameters:
    ef_low_hz: float
    ef_high_hz: float
    cutoff_hz: float
    weight_ratio: float
    n_terms: int = 4


def paper_hyperparameters(anharmonicity_hz, variant="L"):
    a = abs(float(anharmonicity_hz))
    if not np.isfinite(a) or a == 0:
        raise ValueError("anharmonicity_hz must be finite and nonzero")
    if variant not in ("L", "P"):
        raise ValueError("variant must be L or P")
    return FastHyperparameters(.95*a, 1.05*a, 2*a, 5.0 if variant == "L" else 100.0)


def hyperparameters_from_state(state_path, qubit="q2", variant="L"):
    """Read only the selected q1/q2 anharmonicity; no QUAM or hardware."""
    if qubit not in ("q1", "q2"):
        raise ValueError("Only q1 and q2 are supported")
    state = json.loads(Path(state_path).read_text(encoding="utf-8"))
    return paper_hyperparameters(state["qubits"][qubit]["anharmonicity"], variant)


def spectral_cost_matrix(duration_s, hyperparameters):
    """Return A/duration_s (dimensionless); common scaling preserves optimum.

    For g_n=1-cos(2*pi*n*u), Parseval gives the positive-frequency
    Gram matrix integral_0^inf G_n G_m* dx = 1/2 + delta_nm/4.
    Thus [fc, infinity) is the total minus [0, fc], not a truncated band.
    """
    h = hyperparameters
    if not np.isfinite(duration_s) or duration_s <= 0:
        raise ValueError("duration_s must be positive")
    if not (0 <= h.ef_low_hz < h.ef_high_hz < h.cutoff_hz):
        raise ValueError("Require 0 <= ef_low < ef_high < cutoff")
    if not np.isfinite([h.ef_low_hz, h.ef_high_hz, h.cutoff_hz, h.weight_ratio]).all() or h.weight_ratio <= 0:
        raise ValueError("Invalid frequencies or weight")
    if not isinstance(h.n_terms, int) or h.n_terms < 1:
        raise ValueError("n_terms must be a positive integer")
    def integrand(x):
        g = basis_fourier(x, 1.0, h.n_terms)
        return np.real(np.outer(g, g.conj()))
    def integral(lo, hi):
        return quad_vec(integrand, lo, hi, epsabs=1e-12, epsrel=1e-10)[0]
    ef = integral(h.ef_low_hz*duration_s, h.ef_high_hz*duration_s)
    total = .5*np.ones((h.n_terms, h.n_terms)) + .25*np.eye(h.n_terms)
    tail = total - integral(0, h.cutoff_hz*duration_s)
    cost = h.weight_ratio*ef + tail
    cost = (cost + cost.T)/2
    if np.linalg.eigvalsh(cost)[0] <= 0:
        raise ValueError("Spectral matrix lost positive definiteness; check numerical precision")
    return cost


def solve_fast_coefficients(duration_s, hyperparameters, *, theta=None):
    """Solve b.T @ c = theta/duration_s; physical coefficients are rad/s.

    theta=None retains the dimensionless sum(c)=1 API for existing callers.
    Hardware construction explicitly uses theta=pi/2, then converts to shape
    coefficients; its experimentally calibrated DAC scale remains separate.
    """
    if theta is not None and (not np.isfinite(theta) or theta <= 0):
        raise ValueError("theta must be finite and positive")
    cost = spectral_cost_matrix(duration_s, hyperparameters)
    n = len(cost)
    # Scale only the objective for a numerically well-scaled KKT system.
    scaled = cost / np.linalg.norm(cost, ord=2)
    b = np.ones((n, 1))
    kkt = np.block([[2*scaled, -b], [b.T, np.zeros((1, 1))]])
    target = 1.0 if theta is None else float(theta) / duration_s
    solution = np.linalg.solve(kkt, np.r_[np.zeros(n), target])[:n]
    if not np.isfinite(solution).all() or not np.isclose(solution.sum(), target):
        raise ValueError("Coefficient solve failed")
    return solution


def design_from_state(state_path, duration_ns, qubit, variant="L"):
    h = hyperparameters_from_state(state_path, qubit, variant)
    duration_s = float(duration_ns)*1e-9
    theta = np.pi / 2
    physical_c = solve_fast_coefficients(duration_s, h, theta=theta)
    # rad/s are not DAC units. Preserve the calibrated hardware scale explicitly.
    scale = theta / duration_s
    c = physical_c / scale
    return {"qubit": qubit, "variant": variant, "duration_ns": float(duration_ns),
            "hyperparameters": asdict(h), "coefficients": c.tolist(),
            "theta_rad": float(theta), "constraint_rhs_rad_per_s": float(scale),
            "physical_coefficients_rad_per_s": physical_c.tolist(),
            "normalization": "sum(coefficients)=1; amplitude is NOT peak amplitude",
            "source": "https://arxiv.org/html/2402.17757v2"}

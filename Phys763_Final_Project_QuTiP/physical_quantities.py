import qutip as qt
import numpy as np


def calculate_fidelity(rho, psi_initial, target_gate):
    target_state = target_gate * psi_initial
    return float(qt.expect(target_state.proj(), rho))


def calculate_leakage(rho, P01_comp):
    return float(1 - qt.expect(P01_comp, rho))


def calculate_expectation(rho, operator):
    return float(qt.expect(operator, rho))


def optimize_virtual_z(final_states: dict[str, qt.Qobj],
                       initial_states: dict[str, qt.Qobj],
                       target_gate: qt.Qobj, sigma_z: qt.Qobj) -> dict:
    """Optimize Rz(phi_z/2) before AND after the pulse channel.

    Requires outputs for cardinal inputs named 0, 1, +x, -x, +y, -y.
    Linearity reconstructs the channel for rotated computational inputs,
    including dissipation and leakage, without rerunning the ODE solver.
    phi_z is the TOTAL angle; virtual_z_half_gate is used on each side.
    """
    from scipy.optimize import minimize_scalar

    outputs = {k: (v.proj() if v.isket else v).full()
               for k, v in final_states.items()}
    e00, e11 = outputs["0"], outputs["1"]
    ex = outputs["+x"] - outputs["-x"]
    ey = outputs["+y"] - outputs["-y"]
    e01 = (ex + 1j * ey) / 2
    e10 = (ex - 1j * ey) / 2
    inputs = np.array([psi.proj().full() for psi in initial_states.values()])
    targets = np.array([(target_gate * psi).full().ravel()
                        for psi in initial_states.values()])
    z_diagonal = np.real(sigma_z.diag())

    def evaluate(phi_z):
        # Each half gate is exp(-i * phi_z * sigma_z / 4).
        phases = np.exp(-0.25j * phi_z * z_diagonal)
        rotated = phases[None, :, None] * inputs * phases.conj()[None, None, :]
        evolved = (rotated[:, 0, 0, None, None] * e00
                   + rotated[:, 1, 1, None, None] * e11
                   + rotated[:, 0, 1, None, None] * e01
                   + rotated[:, 1, 0, None, None] * e10)
        corrected = phases[None, :, None] * evolved * phases.conj()[None, None, :]
        fidelities = np.einsum("bi,bij,bj->b", targets.conj(), corrected, targets).real
        return fidelities, corrected

    # Symmetric correction can contain phi/2 AND phi harmonics (period 4*pi).
    # Refine every sampled local maximum rather than assuming one sinusoid.
    grid = np.linspace(-2 * np.pi, 2 * np.pi, 64, endpoint=False)
    scores = np.array([evaluate(phi)[0].mean() for phi in grid])
    candidates = [(0.0, evaluate(0.0)[0].mean())]
    step = grid[1] - grid[0]
    for j, phi in enumerate(grid):
        if scores[j] >= scores[j - 1] and scores[j] >= scores[(j + 1) % len(grid)]:
            fit = minimize_scalar(lambda angle: -evaluate(angle)[0].mean(),
                                  bounds=(phi - step, phi + step), method="bounded",
                                  options={"xatol": 1e-10})
            candidates.append((fit.x, -fit.fun))
    phi_z, _ = max(candidates, key=lambda item: item[1])
    phi_z = float((phi_z + 2 * np.pi) % (4 * np.pi) - 2 * np.pi)
    fidelities, corrected = evaluate(phi_z)
    half_gate = (-0.25j * phi_z * sigma_z).expm()
    return {
        "phi_z": phi_z,
        "virtual_z_half_gate": half_gate,
        "average_fidelity_before": float(evaluate(0.0)[0].mean()),
        "average_fidelity_after": float(fidelities.mean()),
        "fidelity_by_input": fidelities,
        "corrected_states": {name: qt.Qobj(rho, dims=target_gate.dims)
                             for name, rho in zip(initial_states, corrected)},
    }

# deprecated : this module is no longer used since this calibration method is not sophisticated enough
"""Single-point DRAG simulation; parallel scheduling lives in the notebook."""

import numpy as np
import qutip as qt
from hamiltonian_builder_DRAG import construct_single_qubit_hamiltonian
from physical_quantities import calculate_fidelity, calculate_leakage, optimize_virtual_z


def scan_s_beta(s: float, beta: float, base_pulse: dict,
                qubit_params: dict, simulation_params: dict,
                initial_states: dict, target_gate: qt.Qobj,
                P_comp: qt.Qobj, sigma_z: qt.Qobj | None = None) -> dict:
    """Calculate one (s, beta) point, averaged over the supplied input kets.

    base_pulse must be constructed at beta=1 with unit amplitude scale.
    I = s * I_base; Q = s * beta * Q_base. The target gate stays fixed.
    Pass sigma_z to optimize a common symmetric virtual-Z phase (half before and half after) per point.
    Without sigma_z, no correction is applied. Dictionaries are not mutated.
    Returns scalar averages and per-input arrays in initial_states order.
    """
    H0, HI, HQ, c_ops = construct_single_qubit_hamiltonian(qubit_params)
    if not simulation_params.get("include_dissipation", True):
        c_ops = []
    solver = {**simulation_params.get("solver_options", {}),
              "store_states": False, "store_final_state": True}
    H = qt.QobjEvo([H0, [HI, s * base_pulse["I"]],
                   [HQ, s * beta * base_pulse["Q"]]], tlist=base_pulse["time"])
    fidelity, leakage = [], []
    final_states = {}
    for name, psi in initial_states.items():
        # Only the final state is needed; H retains the full pulse interpolation grid.
        result = qt.mesolve(H, psi, [base_pulse["time"][0], base_pulse["time"][-1]],
                            c_ops=c_ops, options=solver)
        state = result.final_state
        rho = state.proj() if state.isket else state
        final_states[name] = rho
        fidelity.append(calculate_fidelity(rho, psi, target_gate))
        leakage.append(calculate_leakage(rho, P_comp))
    fidelity_before = np.asarray(fidelity)
    phi_z = 0.0
    if sigma_z is not None:
        correction = optimize_virtual_z(final_states, initial_states, target_gate, sigma_z)
        phi_z = correction["phi_z"]
        fidelity = correction["fidelity_by_input"]
        leakage = [calculate_leakage(rho, P_comp)
                   for rho in correction["corrected_states"].values()]
    return {
        "amplitude_scale": s, "beta": beta,
        "phi_z": phi_z,
        "fidelity_by_input_before_vz": fidelity_before,
        "average_fidelity_before_vz": float(np.mean(fidelity_before)),
        "fidelity_by_input": np.asarray(fidelity),
        "leakage_by_input": np.asarray(leakage),
        "average_fidelity": float(np.mean(fidelity)),
        "average_infidelity": float(1 - np.mean(fidelity)),
        "average_leakage": float(np.mean(leakage)),
    }


def optimize_duration(tg: float, pulse_type: str, qubit_params: dict,
                      simulation_params: dict, settings: dict) -> dict:
    """Optimize s/beta at one total gate time (us), with a fixed Rx(pi/2) target.

    Rebuild the pulse once at beta=1. Multi-start bounded Nelder-Mead minimizes
    six-input mean infidelity. Optional symmetric VZ follows scan_s_beta.
    Returns the best evaluated point (including baseline), not a global guarantee.
    """
    from scipy.optimize import minimize
    from pulse_functions_DRAG import build_drag_pulse

    tp = tg - settings["padding"]
    pulse_params = {"pulse_type": pulse_type, "tp": tp,
                    "padding": settings["padding"], "rot_angle": np.pi / 2,
                    "beta": 1.0}
    options = {"delta_t": settings["delta_t"]}
    if pulse_type == "fast":
        options.update(settings["fast_options"])
    pulse = build_drag_pulse(qubit_params, pulse_params, **options)
    k0, k1 = qt.basis(qubit_params["n_levels"], 0), qt.basis(qubit_params["n_levels"], 1)
    inputs = dict(zip(("0", "1", "+x", "-x", "+y", "-y"),
                      (k0, k1, (k0+k1).unit(), (k0-k1).unit(),
                       (k0+1j*k1).unit(), (k0-1j*k1).unit())))
    x = k0*k1.dag() + k1*k0.dag()
    z = k0.proj() - k1.proj()
    target = (-1j*np.pi/4*x).expm()
    simulation = {**simulation_params, "solver_options": {
        **simulation_params["solver_options"],
        "max_step": min(tp/100, simulation_params["solver_options"]["max_step"]),
        "nsteps": 100000}}
    cache = {}

    def evaluate(parameters):
        key = tuple(float(v) for v in parameters)
        if key not in cache:
            cache[key] = scan_s_beta(*key, pulse, qubit_params, simulation, inputs,
                                    target, k0.proj()+k1.proj(),
                                    z if settings["virtual_z"] else None)
        return cache[key]["average_infidelity"]

    baseline_error = evaluate((1.0, 1.0))
    fits = [minimize(evaluate, start, method="Nelder-Mead",
                     bounds=settings["bounds"], options=settings["optimizer_options"])
            for start in settings["starts"]]
    # Only feasible points are candidates; the baseline remains a comparison.
    feasible = [key for key in cache if all(lo <= v <= hi for v, (lo, hi)
                                          in zip(key, settings["bounds"]))]
    best_key = min(feasible, key=lambda key: cache[key]["average_infidelity"])
    best = cache[best_key]
    best_fit = min(fits, key=lambda fit: fit.fun)
    return {**best, "tg": tg, "tp": tp, "baseline_gate_error": baseline_error,
            "n_evaluations": len(cache), "optimizer_success": bool(best_fit.success),
            "optimizer_message": str(best_fit.message),
            "on_boundary": any(np.isclose(v, edge, atol=5e-4, rtol=0)
                               for v, limits in zip(best_key, settings["bounds"])
                               for edge in limits),
            "peak_I_rad_per_us": float(best_key[0]*np.max(np.abs(pulse["I"])))}

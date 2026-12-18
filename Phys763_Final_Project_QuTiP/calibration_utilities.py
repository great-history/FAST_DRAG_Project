import numpy as np
import qutip as qt

# ============================================================
# use Rabi-oscillation to calibrate amplitude scale to achieve rotation angle = pi/2
# but it cannot guarantee the rotation axis is the (+x) axis
# for more details, see the "FAST_QuTiP_Calibration.ipynb" notebook.
# ============================================================
def run_amplitude_rabi_scan(ampl_scale_scan, last_step_result, simulation_params):
    # set up for qutip simulation
    H0, HI, HQ, c_ops = simulation_params["Hamiltonians"]
    time_list = simulation_params["time_list"]
    solver_options = simulation_params["solver_options"]
    psi0 = simulation_params["initial_states"]["0"]
    n_levels = H0.shape[0]
    projectors = [qt.basis(n_levels, k).proj() for k in range(n_levels)]

    # store final populations for each amplitude scale
    populations = np.empty((len(ampl_scale_scan), n_levels))
    for j, scale in enumerate(ampl_scale_scan):
        H = qt.QobjEvo([H0, 
                       [HI, scale * last_step_result["I"]], 
                       [HQ, scale * last_step_result["Q"]]], 
                       tlist=time_list
                      )
        result = qt.mesolve(H, psi0, [time_list[0], time_list[-1]], 
                            c_ops=c_ops, e_ops=projectors, options=solver_options)
        populations[j] = np.asarray(result.expect)[:, -1]

        if (j + 1) % 40 == 0 or j + 1 == len(ampl_scale_scan):
            print(f"Rabi amplitude scan: {j + 1}/{len(ampl_scale_scan)}")

    # readout essential physical quantities from the final populations
    P0_list, P1_list = populations[:, 0], populations[:, 1]
    leakage_list = populations[:, 2:].sum(axis=1)
    assert np.allclose(populations.sum(axis=1), 1, atol=1e-8, rtol=0)

    # record data for later analysis
    Rabi_data = {
        "amplitude_scales": ampl_scale_scan.copy(), 
        "populations": populations.copy(), 
        "leakage": leakage_list.copy(),
        "P0": P0_list.copy(),
        "P1": P1_list.copy()
    }
    return Rabi_data


def calibrate_amplitude_rabi(Rabi_data, Rabi_settings, last_step_result):
    """find out the coarse amplitude scale, which is usually around 1.0
    """
    s_values = np.asarray(Rabi_data["amplitude_scales"])
    P1_list = np.asarray(Rabi_data["P1"])

    # find the first peak in the P1_list
    #            ***                     ***
    #          *     *                 *     *
    #         *       *               *       *
    #        *         *             *         *
    #       *           *           *           *
    #      *             *         *             *
    #     *               *       *               *
    #    *                 *     *                 * 
    #  *                     ***                     **
    turning_points = np.flatnonzero((np.diff(P1_list)[:-1] > 0) & (np.diff(P1_list)[1:] <= 0)) + 1
    first_peak_index = int(turning_points[0]) if len(turning_points) else len(P1_list) - 1
    # find the first crossing of the target population on the rising branch (before the first peak)
    target_population = Rabi_settings["target_P1"]
    crossings = np.flatnonzero(
        (P1_list[:first_peak_index] < target_population)
        & (P1_list[1:first_peak_index + 1] >= target_population)
    )

    if not len(crossings):
        raise ValueError(f"No P1={target_population} crossing on the first rising branch. Inspect the Rabi curve and detuning.")

    j = int(crossings[0])
    fraction = (target_population - P1_list[j]) / (P1_list[j + 1] - P1_list[j])
    scale_coarse = float(s_values[j] + fraction * (s_values[j + 1] - s_values[j]))

    # record the calibration result for the coarse amplitude estimate
    amplitude_rabi_calibration_result = {
        "name": "AMPLITUDE_RABI",
        "step": 1, # first step of calibration
        "settings": Rabi_settings,
        "status": "coarse_population_estimate",
        "data": Rabi_data,
        "amplitude_scale": scale_coarse * last_step_result["amplitude_scale"],
        "beta": last_step_result["beta"],
        "varphi_z": last_step_result["varphi_z"],
        "I": scale_coarse * last_step_result["I"],
        "Q": scale_coarse * last_step_result["Q"]
    }
    print(f"Coarse amplitude for X90: s = {scale_coarse:.6f}")
    if len(turning_points):
        print(f"First sampled P1 peak: s={s_values[first_peak_index]:.3f}, P1={P1_list[first_peak_index]:.6f}")

    return amplitude_rabi_calibration_result


# ============================================================
# scan and calibrate beta to minimize leakage effect
# for more details, see the "FAST_QuTiP_Calibration.ipynb" notebook.
# ============================================================
def run_beta_scan(beta_grid, last_step_result, simulation_params):
    """
    for more details, see the "FAST_QuTiP_Calibration.ipynb" notebook.
    """
    # set up for qutip simulation
    beta_grid = np.asarray(beta_grid, dtype=float)
    if beta_grid.ndim != 1 or not len(beta_grid) or not np.all(np.isfinite(beta_grid)):
        raise ValueError("beta_grid must be a nonempty finite one-dimensional array.")
    H0, HI, HQ, c_ops = simulation_params["Hamiltonians"]
    time_list = simulation_params["time_list"]
    solver_options = {**simulation_params["solver_options"], "store_final_state": True}
    initial_states = simulation_params["initial_states"]
    n_levels = H0.shape[0]
    
    projectors = [qt.basis(n_levels, k).proj() for k in range(n_levels)]
    P01_comp = projectors[0] + projectors[1]
    pop_beta = np.empty((len(beta_grid), len(initial_states), n_levels))
    leak_beta = np.empty((len(beta_grid), len(initial_states)))

    for j, beta_value in enumerate(beta_grid):
        H_beta = qt.QobjEvo([H0, 
                             [HI, last_step_result["I"]], 
                             [HQ, beta_value * last_step_result["Q"]]
                            ],
                            tlist=time_list,
                        )
        # Loop over initial states
        for k, (name, psi0) in enumerate(initial_states.items()):
            run_beta = qt.mesolve(H_beta, psi0, time_list, 
                                  c_ops=c_ops, e_ops=[], options=solver_options)
            rho_final = run_beta.final_state
            if rho_final.isket:
                rho_final = rho_final.proj()
        
            pop_beta[j, k] = qt.expect(projectors, rho_final)
            leak_beta[j, k] = 1 - qt.expect(P01_comp, rho_final)
        if (j + 1) % 20 == 0 or j + 1 == len(beta_grid):
            print(f"Beta scan: {j+1}/{len(beta_grid)}")

    # Raw scan data only; analyze and select beta separately.
    beta_data = {
        "beta": beta_grid.copy(),
        "populations": pop_beta.copy(),
        "leakage": leak_beta.copy(),
        "P0": pop_beta[:, :, 0].copy(),
        "P1": pop_beta[:, :, 1].copy(),
    }
    return beta_data


def calibrate_beta(beta_data, beta_calibrate_settings, last_step_result):
    """find out the optimal beta value from the scan results.
    """
    beta_grid = np.asarray(beta_data["beta"])
    leak_beta = np.asarray(beta_data["leakage"])

    # mean & min
    mean_leak_beta = leak_beta.mean(axis=1)
    best_index = int(np.argmin(mean_leak_beta))
    beta_best = float(beta_grid[best_index])
    print(f"Best beta: {beta_best} (index {best_index})")

    beta_calibration_result = {
        "name": "BETA_CALIBRATION",
        "step": last_step_result["step"] + 1,
        "settings": beta_calibrate_settings,
        "status": "beta_calibration",
        "amplitude_scale": last_step_result["amplitude_scale"],
        "beta": beta_best * last_step_result["beta"],
        "varphi_z": last_step_result["varphi_z"],
        "I": last_step_result["I"],
        "Q": beta_best * last_step_result["Q"],
        "raw_data": beta_data,
        "data": {
            "mean_leakage": mean_leak_beta.copy(),
            "best_index": best_index,
            "beta_best": beta_best,
        },
    }
    return beta_calibration_result


# ============================================================
# error amplification calibration includes phase-error-amplification & bangbang
# for more details, see the "FAST_QuTiP_Calibration.ipynb" notebook.
# ============================================================
def physical_gate_map(PI, PQ, simulation_params):
    """Integrate the physical pulse to obtain the corresponding gate map"""
    H0, HI, HQ, c_ops = simulation_params["Hamiltonians"]
    time_list = simulation_params["time_list"]
    solver_options = simulation_params["solver_options"]
    H = qt.QobjEvo([H0, [HI, PI], [HQ, PQ]], tlist=time_list)
    return qt.propagator(qt.liouvillian(H, c_ops), 
                         # propagate from start to end of the time list
                         [time_list[0], time_list[-1]],
                         options={**solver_options, "store_states": True})[-1]


def corrected_gate_maps_by_phiz(physical_map, phiz):
    """Return corrected +X90, -X90 and +Y90 channels as NumPy arrays."""
    n_levels = physical_map.dims[0][0][0]
    number_op = qt.num(n_levels)
    half_z = (1j * phiz / 2 * number_op).expm()
    half_z_map = qt.sprepost(half_z, half_z.dag())
    # Apply half the total Z correction before and after the physical pulse.
    x_map = half_z_map * physical_map * half_z_map

    # Rotate the entire DRAG envelope via phase covariance of this model.
    z_pi = (1j * np.pi * number_op).expm()
    z_halfpi = (1j * np.pi / 2 * number_op).expm()
    phase_pi = qt.sprepost(z_pi, z_pi.dag())
    phase_halfpi = qt.sprepost(z_halfpi, z_halfpi.dag())

    # calibrated gate maps
    corrected_x_map = x_map.full()
    corrected_minus_x_map = (phase_pi * x_map * phase_pi.dag()).full()
    corrected_y_map = (phase_halfpi * x_map * phase_halfpi.dag()).full()
    return (corrected_x_map, corrected_minus_x_map, corrected_y_map)


def error_amplification_populations(gates, max_repetitions, kind):
    """Evaluate phase or BangBang populations, including zero repetitions."""
    x_gate, minus_x_gate, y_gate = gates
    n_levels = int(np.sqrt(x_gate.shape[0]))

    # initial state for amplified populations calculation is the ground state |0>
    rho0_amp = qt.operator_to_vector(qt.basis(n_levels, 0).proj()).full().ravel()

    # determine the block and initial state based on the kind of sequence
    # act from rightmost to leftmost
    if kind == "phase":
        block = minus_x_gate @ minus_x_gate @ x_gate @ x_gate
        state = rho0_amp.copy()
    elif kind == "bangbang":
        block = x_gate @ x_gate @ x_gate @ x_gate
        state = x_gate @ rho0_amp
    else:
        raise ValueError(f"Unknown sequence kind: {kind}")
    
    # the populations for each repetition
    populations_amp = np.empty((max_repetitions + 1, n_levels))
    for repeat in range(max_repetitions + 1):
        measured = y_gate @ state if kind == "phase" else state
        populations_amp[repeat] = measured.reshape((n_levels, n_levels), order="F").diagonal().real
        state = block @ state
    
    # check : the populations are properly normalized and non-negative
    assert np.allclose(populations_amp.sum(axis=1), 1, atol=2e-6, rtol=0)
    assert populations_amp.min() > -2e-6
    assert populations_amp.max() <= 1 + 2e-6
    # return
    return populations_amp


def run_phase_error_amplification_scan(phi_grid, max_repetitions, 
                                       last_step_result, simulation_params):
    """Scan the total Z correction (radians) at fixed physical pulse amplitude."""
    if max_repetitions < 1:
        raise ValueError("max_repetitions must be at least 1 for calibration.")
    phi_grid = np.asarray(phi_grid, dtype=float)
    x_physical = physical_gate_map(last_step_result["I"], last_step_result["Q"], simulation_params)
    phase_pop = np.array([
        error_amplification_populations(
            corrected_gate_maps_by_phiz(x_physical, phi), max_repetitions, "phase")
        for phi in phi_grid
    ])
    phase_data = {
        "phi_grid": phi_grid.copy(),
        "repetitions": np.arange(max_repetitions + 1),
        "populations": phase_pop.copy(),
        "leakage": phase_pop[:, :, 2:].sum(axis=2),
        "P0": phase_pop[:, :, 0].copy(),
        "P1": phase_pop[:, :, 1].copy(),
    }
    return phase_data


def calibrate_phase_error_amplification(phase_data, phase_settings, last_step_result):
    """Select the total Z correction minimizing phase-sequence loss in one scan."""
    phi_grid = np.asarray(phase_data["phi_grid"])
    phase_pop = np.asarray(phase_data["populations"])
    phase_loss = np.mean((phase_pop[:, 1:, 1] - 0.5)**2, axis=1)
    phase_best = int(np.argmin(phase_loss))
    phi_best = float(phi_grid[phase_best])
    minimum_at_boundary = bool(phi_best == phi_grid.min() or phi_best == phi_grid.max())
    print(f"Best phi_Z: {phi_best:+.6f} rad, phase RMS: {np.sqrt(phase_loss[phase_best]):.3e}")
    if minimum_at_boundary:
        print("Minimum loss is at the scan boundary; consider expanding the phase scan range.")

    phase_calibration_result = {
        "name": "PHASE_ERROR_AMPLIFICATION",
        "step": last_step_result["step"]+1,
        "settings": phase_settings,
        "status": "phase_error_amplification_calibration",
        "amplitude_scale": last_step_result["amplitude_scale"],
        "beta": last_step_result["beta"],
        "varphi_z": phi_best,
        "I": last_step_result["I"],
        "Q": last_step_result["Q"],
        "raw_data": phase_data,
        "data": {
            "loss": phase_loss.copy(),
            "best_index": phase_best,
            "phi_best": phi_best,
            "minimum_at_boundary": minimum_at_boundary,
        },
    }
    return phase_calibration_result


def run_bangbang_scan(ampl_scale_scan, max_repetitions, last_step_result, simulation_params):
    """Scan amplitude multipliers relative to the previous I/Q, keeping phi_Z fixed."""
    if max_repetitions < 1:
        raise ValueError("max_repetitions must be at least 1 for calibration.")
    ampl_scale_scan = np.asarray(ampl_scale_scan, dtype=float)
    bang_pop = []
    for scale in ampl_scale_scan:
        x_map_new = physical_gate_map(
            scale * last_step_result["I"], scale * last_step_result["Q"], simulation_params)
        maps = corrected_gate_maps_by_phiz(x_map_new, last_step_result["varphi_z"])
        bang_pop.append(error_amplification_populations(maps, max_repetitions, "bangbang"))
    bang_pop = np.asarray(bang_pop)
    bangbang_data = {
        "amplitude_scales": ampl_scale_scan.copy(),
        "repetitions": np.arange(max_repetitions + 1),
        "populations": bang_pop.copy(),
        "leakage": bang_pop[:, :, 2:].sum(axis=2),
        "P0": bang_pop[:, :, 0].copy(),
        "P1": bang_pop[:, :, 1].copy(),
    }
    return bangbang_data


def calibrate_bangbang(bangbang_data, bangbang_settings, last_step_result):
    """Select an amplitude multiplier and return the cumulative calibrated amplitude."""
    s_grid = np.asarray(bangbang_data["amplitude_scales"])
    bang_pop = np.asarray(bangbang_data["populations"])
    bang_loss = np.mean((bang_pop[:, 1:, 1] - 0.5)**2, axis=1)
    bang_best = int(np.argmin(bang_loss))
    scale_best = float(s_grid[bang_best])
    amplitude_scale = scale_best * last_step_result["amplitude_scale"]
    minimum_at_boundary = bool(scale_best == s_grid.min() or scale_best == s_grid.max())
    print(f"Best amplitude scale: {amplitude_scale:.6f} (relative: {scale_best:.6f}), "
          f"BangBang RMS: {np.sqrt(bang_loss[bang_best]):.3e}")
    if minimum_at_boundary:
        print("Minimum loss is at the scan boundary; consider expanding the amplitude scan range.")

    bangbang_calibration_result = {
        "name": "BANGBANG",
        "step": last_step_result["step"]+1,
        "settings": bangbang_settings,
        "status": "bangbang_calibration",
        "amplitude_scale": amplitude_scale,
        "beta": last_step_result["beta"],
        "varphi_z": last_step_result["varphi_z"],
        "I": scale_best * last_step_result["I"],
        "Q": scale_best * last_step_result["Q"],
        "raw_data": bangbang_data,
        "data": {
            "loss": bang_loss.copy(),
            "best_index": bang_best,
            "scale_best": scale_best,
            "minimum_at_boundary": minimum_at_boundary,
        },
    }
    return bangbang_calibration_result

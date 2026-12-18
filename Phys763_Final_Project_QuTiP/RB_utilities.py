"""
functions for randomized benchmarking (RB) with DRAG-calibrated gates. 

For more details, refer to the associated notebooks :
"Phys763_FAST_QuTiP_Calibration.ipynb"(multi-step calibration) & "RB_for_DRAG_Calibration.ipynb"(RB for each step)

Example (using a calibration_results dictionary and benchmark_settings):
    words, compose, inverse = build_clifford_library()
    channels = build_rb_channels(calibration_results, words)
    results = run_rb(channels, benchmark_settings, compose, inverse)
    fig, axes, rb_fits, leakage_fits = fit_and_plot_rb(
        results, benchmark_settings["depths"], words)
"""

import numpy as np
import qutip as qt
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from calibration_utilities import *


def build_clifford_library():
    """Return XY words, composition table and inverse indices (time order)."""
    # Reference table: time order, copied from the RB notebook.
    rb_words_original = [
      ['I'], ['x180'], ['y180'], 
      ['y180', 'x180'], ['x90', 'y90'], ['x90', 'ym90'], ['xm90', 'y90'], 
      ['xm90', 'ym90'], ['y90', 'x90'], ['y90', 'xm90'], ['ym90', 'x90'], ['ym90', 'xm90'], 
      ['x90'], ['xm90'], ['y90'], ['ym90'], 
      ['xm90', 'y90', 'x90'], ['xm90', 'ym90', 'x90'], 
      ['x180', 'y90'], ['x180', 'ym90'], ['y180', 'x90'], ['y180', 'xm90'], 
      ['x90', 'y90', 'x90'], ['xm90', 'y90', 'xm90']
    ]

    # Expand pi pulses to two independently corrected pi/2 pulses.
    rb_words = []
    for word in rb_words_original:
        expanded = []
        for gate in word:
            expanded.extend({"x180": ["x90", "x90"], "y180": ["y90", "y90"]}.get(gate, [gate]))
        rb_words.append(expanded)
    rb_ideal_primitives = {"I": qt.qeye(2)}
    for name, axis, angle in [("x90", qt.sigmax(), np.pi/2), 
                              ("xm90", qt.sigmax(), -np.pi/2),
                              ("y90", qt.sigmay(), np.pi/2), 
                              ("ym90", qt.sigmay(), -np.pi/2)
                             ]:
        rb_ideal_primitives[name] = (-1j * angle * axis / 2).expm()

    rb_ideal_cliffords = []
    for word in rb_words:
        U = qt.qeye(2)
        for gate in word:
            U = rb_ideal_primitives[gate] * U
    
        rb_ideal_cliffords.append(U)
    def rb_clifford_index(U):
        overlaps = np.array([abs((C.dag() * U).tr())/2 for C in rb_ideal_cliffords])
        index = int(overlaps.argmax())
        assert np.isclose(overlaps[index], 1, atol=1e-10, rtol=0)
        return index

    # check
    assert all(rb_clifford_index(C) == j for j, C in enumerate(rb_ideal_cliffords))

    # Compose Table and Inverse Table for the Clifford group
    rb_compose = np.array([[rb_clifford_index(D*C) 
                            for D in rb_ideal_cliffords]
                           for C in rb_ideal_cliffords])
    rb_inverse = np.array([rb_clifford_index(C.dag()) for C in rb_ideal_cliffords])
    assert all(rb_compose[j, rb_inverse[j]] == 0 for j in range(24))
    return rb_words, rb_compose, rb_inverse


def build_rb_channels_by_sequences(result, rb_words, preset_params:dict):
    n_levels = preset_params["qubit_params"]["n_levels"]
    simulation_params = preset_params["simulation_params"]
    H0, HI, HQ, c_ops = simulation_params["Hamiltonians"]
    rb_gate_time = preset_params["pulse_analytical_params"]["tp"] \
                 + preset_params["pulse_analytical_params"]["padding"]
    
    # maps for idle (identity)
    rb_idle = (qt.liouvillian(H0, c_ops) * rb_gate_time).expm().full()

    # maps for virtual Z pi gate for phase correction (virtual Z gate itself is perfect)
    rb_zpi = (1j * np.pi * qt.num(n_levels)).expm()
    rb_phasepi = qt.sprepost(rb_zpi, rb_zpi.dag()).full() # superoperator for virtual Z pi gate
    
    # print the calibrated parameters for this RB
    scale, beta, phi = (float(result[key]) for key in ("amplitude_scale", "beta", "varphi_z"))
    print(f"{result['name']}: amplitude_scale={scale:.6f}, beta={beta:.6f}, varphi_z={phi:.6f} rad")

    # our X_90 pulse (without phase error correction) : here we only calibrate the X90 gate
    pulse_I = result["I"]
    pulse_Q = result["Q"]
    physical_X90_map = physical_gate_map(pulse_I, pulse_Q, simulation_params)
    
    # get the primitive gate maps with the calibration
    x90, xm90, y90 = corrected_gate_maps_by_phiz(physical_X90_map, phi)
    ym90 = rb_phasepi @ y90 @ rb_phasepi.conj().T
    primitive = {"I": rb_idle, "x90": x90, "xm90": xm90, "y90": y90, "ym90": ym90} # all Clifford gates are constructed from these primitive gates

    # build the rb channels for each sequence
    quantum_channels = []
    for word in rb_words:
        channel = np.eye(n_levels * n_levels, dtype=complex)
        # each word is decoded as a sequence of primitive gates
        for gate in word:
            channel = primitive[gate] @ channel
        quantum_channels.append(channel)
    
    # print the mean cost and duration of the RB sequences
    rb_mean_slots = np.mean([len(word) for word in rb_words])
    rb_mean_pulses = np.mean([sum(g != "I" for g in word) for word in rb_words])
    print(f"Mean cost: {rb_mean_pulses:.4f} physical pi/2 pulses, {rb_mean_slots:.4f} slots per Clifford")
    print(f"Mean duration: {rb_mean_slots*rb_gate_time*1000:.4f} ns per Clifford")

    return quantum_channels


# def build_rb_channels(calibration_results, rb_words):
#     """Build 24 noisy Clifford channels per step from saved I/Q and total varphi_z."""
#     step0 = calibration_results["step0"]
#     n_levels = step0["qubit_params"]["n_levels"]
#     simulation_params = step0["simulation_params"]
#     H0, HI, HQ, c_ops = simulation_params["Hamiltonians"]
#     rb_gate_time = step0["pulse_analytical_params"]["tp"] + step0["pulse_analytical_params"]["padding"]
#     rb_idle = (qt.liouvillian(H0, c_ops) * rb_gate_time).expm().full()
#     # virtual Z pi gate for phase correction
#     rb_zpi = (1j * np.pi * qt.num(n_levels)).expm()
#     rb_phasepi = qt.sprepost(rb_zpi, rb_zpi.dag()).full()
#     rb_channels = {}

#     for label, result in calibration_results.items():
#         scale, beta, phi = (float(result[key]) for key in ("amplitude_scale", "beta", "varphi_z"))
#         print(f"{label}: amplitude_scale={scale:.6f}, beta={beta:.6f}, varphi_z={phi:.6f} rad")
    
#         # our X_90 pulse (without phase error correction) : here we only calibrate the X90 gate
#         pulse_I = result["I"]
#         pulse_Q = result["Q"]
#         physical_X90_map = physical_gate_map(pulse_I, pulse_Q, simulation_params)

#         # get the primitive gate maps with the calibration
#         x90, xm90, y90 = corrected_gate_maps_by_phiz(physical_X90_map, phi)
#         ym90 = rb_phasepi @ y90 @ rb_phasepi.conj().T
#         primitive = {"I": rb_idle, "x90": x90, "xm90": xm90, "y90": y90, "ym90": ym90}
#         channels = []
#         for word in rb_words:
#             channel = np.eye(n_levels * n_levels, dtype=complex)
#             for gate in word:
#                 channel = primitive[gate] @ channel
#             channels.append(channel)
#         rb_channels[label] = channels

#     rb_mean_slots = np.mean([len(word) for word in rb_words])
#     rb_mean_pulses = np.mean([sum(g != "I" for g in word) for word in rb_words])
#     print(f"Mean cost: {rb_mean_pulses:.4f} physical pi/2 pulses, {rb_mean_slots:.4f} slots per Clifford")
#     print(f"Mean duration: {rb_mean_slots*rb_gate_time*1000:.4f} ns per Clifford")
#     return rb_channels


def run_rb(rb_channels, benchmark_settings, rb_compose, rb_inverse):
    """Run shared random prefixes with noisy recovery; return populations per sequence."""
    n_levels = int(np.sqrt(next(iter(rb_channels.values()))[0].shape[0]))
    assert n_levels >= 3, "P2 leakage requires at least three levels."
    
    # perpare benchmarking parameters and initial states
    rb_depths = np.asarray(benchmark_settings["depths"], dtype=int)
    rb_nseq = benchmark_settings["num_sequences"]
    assert rb_nseq >= 2 and rb_depths[0] == 0 and np.all(np.diff(rb_depths)>0)
    rb_random_ids = np.random.default_rng(benchmark_settings["seed"]).integers(
        0, 24, size=(rb_nseq, int(rb_depths.max()))
    )
    rb_columns = {int(depth): k for k, depth in enumerate(rb_depths)}
    rb_initial = qt.operator_to_vector(qt.basis(n_levels, 0).proj()).full().ravel()

    # run benchmarking sequences for each channel
    benchmark_results = {}
    for label, channels in rb_channels.items():
        pop = np.empty((rb_nseq, len(rb_depths), n_levels))
        for repetition, sequence in enumerate(rb_random_ids):
            state = rb_initial.copy()
            accumulated = 0
            pop[repetition, 0] = np.r_[1.0, np.zeros(n_levels-1)]
            for depth, index in enumerate(sequence, start=1):
                state = channels[index] @ state
                accumulated = rb_compose[accumulated, index]
                if depth in rb_columns:
                    # Recovery is applied only to the sampled copy, not the longer prefix.
                    recovered = channels[rb_inverse[accumulated]] @ state
                    rho = recovered.reshape((n_levels, n_levels), order="F")
                    # check whether rho is a valid density matrix (here rho is 4 x 4 for n_levels=4)
                    # trace(rho) should be 1
                    assert abs(np.trace(rho)-1) < 2e-6
                    pop[repetition, rb_columns[depth]] = rho.diagonal().real
        assert pop.min() > -2e-6

        benchmark_results[label] = {
            "populations": pop, "survival": pop[:, :, 0],
            "P2": pop[:, :, 2], "leakage": pop[:, :, 2:].sum(axis=2),
        }

        # print
        print(f"{label}: {rb_nseq} sequences, depth {rb_depths[-1]}, "
              f"mean P0={pop[:, -1, 0].mean():.6f}, "
              f"leakage={pop[:, -1, 2:].sum(axis=1).mean():.6f}", flush=True)
    return benchmark_results


# single-exponential decay model for randomized benchmarking
def benchmark_decay(m, a, p, b):
    return a * p**m + b


# single-exponential growth model for leakage population for randomized benchmarking
def leakage_growth(m, A, B, lam):
    return A + B * lam**m


def analyze_rb(benchmark_results, rb_depths, rb_mean_slots):
    """Compute means/SEM and fit survival, P2 and total leakage as in Cell 20.

    rb_mean_slots includes identity slots. Fits use positive depths only.
    Return benchmark_fits, leakage_fits, rb_plot_data, rb_depths,
    positive_depths, fit_depths and rb_mean_slots in one dictionary.
    Failed fits retain raw statistics and are absent from the fit dictionaries.
    """
    rb_depths = np.asarray(rb_depths)
    if rb_depths.ndim != 1 or np.count_nonzero(rb_depths > 0) < 3:
        raise ValueError("At least three positive Clifford depths are required for fitting.")
    if not np.isfinite(rb_mean_slots) or rb_mean_slots <= 0:
        raise ValueError("rb_mean_slots must be positive and finite.")
    positive_depths = rb_depths > 0
    fit_depths = np.linspace(rb_depths[positive_depths].min(), rb_depths[-1], 1000)
    benchmark_fits, leakage_fits = {}, {}
    rb_plot_data = {key: {} for key in ("survival", "P2", "residual", "leakage")}

    for label, data in benchmark_results.items():
        leakage_fits[label] = {}
        for key in ("survival", "P2", "leakage"):
            samples = data[key]
            mean = samples.mean(axis=0)
            summary = {"mean": mean, "sem": samples.std(axis=0, ddof=1) / np.sqrt(samples.shape[0])}
            if key == "survival":
                model, names = benchmark_decay, ("a", "p", "b")
                guesses = [[0.5, p, 0.5] for p in (0.99, 0.9995)]
                bounds = ([0, 0, 0], [1, 1, 1])
            else:
                model, names = leakage_growth, ("A", "B", "lambda")
                guesses = [[A, -A, lam] for A in (max(0.1, float(mean.max())), 0.5, 0.9)
                           for lam in (0.999, 0.9999)]
                bounds = ([0, -1, 0], [1, 0, 1])

            candidates = []
            for guess in guesses:
                try:
                    params, _ = curve_fit(model, rb_depths[positive_depths], mean[positive_depths],
                                          p0=guess, bounds=bounds, maxfev=20000)
                    residual = mean[positive_depths] - model(rb_depths[positive_depths], *params)
                    candidates.append((float(np.mean(residual**2)), params, residual))
                except RuntimeError:
                    pass
            if candidates:
                mse, params, residual = min(candidates, key=lambda item: item[0])
                fit = dict(zip(names, map(float, params)))
                fit["residual_rms"] = float(np.sqrt(mse))
                summary["fit"] = model(fit_depths, *params)
                if key == "survival":
                    fit["effective_error_per_Clifford"] = (1 - fit["p"]) / 2
                    fit["effective_error_per_gate"] = fit["effective_error_per_Clifford"] / rb_mean_slots
                    benchmark_fits[label] = fit
                    rb_plot_data["residual"][label] = {"mean": residual}
                else:
                    fit["effective_leakage_per_gate"] = fit["A"] * (1 - fit["lambda"]) / rb_mean_slots
                    leakage_fits[label][key] = fit
            else:
                print(f"{label}: {key} fit failed; raw points are retained.")
            rb_plot_data[key][label] = summary

    return {
        "benchmark_fits": benchmark_fits, "leakage_fits": leakage_fits,
        "rb_plot_data": rb_plot_data, "rb_depths": rb_depths,
        "positive_depths": positive_depths, "fit_depths": fit_depths,
        "rb_mean_slots": rb_mean_slots,
    }


def print_rb_summary(analysis):
    """Print per-gate errors, leakage rates and RMS residuals from analyze_rb."""
    benchmark_fits = analysis["benchmark_fits"]
    leakage_fits = analysis["leakage_fits"]
    rb_mean_slots = analysis["rb_mean_slots"]
    print(f"Mean native gates per Clifford (including identity): {rb_mean_slots:.6f}")
    print(f"{'Step':<8}{'Error/Clifford':>18}{'Error/gate':>16}{'L_g (P2)':>16}{'L_g (total)*':>16}")
    print("-" * 74)
    for label in leakage_fits:
        rb_fit = benchmark_fits.get(label, {})
        step_leakage_fits = leakage_fits.get(label, {})
        p2_fit = step_leakage_fits.get("P2", {})
        total_fit = step_leakage_fits.get("leakage", {})
        print(f"{label:<8}{rb_fit.get('effective_error_per_Clifford', np.nan):>18.6e}"
              f"{rb_fit.get('effective_error_per_gate', np.nan):>16.6e}"
              f"{p2_fit.get('effective_leakage_per_gate', np.nan):>16.6e}"
              f"{total_fit.get('effective_leakage_per_gate', np.nan):>16.6e}")
    print("* Total leakage uses an effective single-exponential model for all higher levels.")

    print("\nFit RMS residuals:")
    print(f"{'Step':<8}{'P0':>16}{'P2':>16}{'Total leakage':>18}")
    print("-" * 58)
    for label in leakage_fits:
        rb_fit = benchmark_fits.get(label, {})
        step_leakage_fits = leakage_fits.get(label, {})
        print(f"{label:<8}{rb_fit.get('residual_rms', np.nan):>16.3e}"
              f"{step_leakage_fits.get('P2', {}).get('residual_rms', np.nan):>16.3e}"
              f"{step_leakage_fits.get('leakage', {}).get('residual_rms', np.nan):>18.3e}")
    print("NaN indicates a missing or unsuccessful fit.")

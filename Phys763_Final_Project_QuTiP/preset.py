"""Default settings for FAST_QuTiP_Calibration.ipynb.

Import as `import preset as ps`, then call `ps.initialize_calibration(...)`
to build fresh waveforms, states and simulation settings for each pulse duration.
"""

import numpy as np
from copy import deepcopy
import qutip as qt

from hamiltonian_builder_DRAG import construct_single_qubit_hamiltonian
from pulse_functions_DRAG import build_drag_pulse

# time unit: we take microsecond (us) as the base unit for time;
# frequency unit: we take megahertz (MHz) as the base unit for frequency;

RAD2DEG = 180 / np.pi
DEG2RAD = np.pi / 180
MICROSECOND = 1.0 # us
NANOSECOND = 1.0e-3 # 1 ns = 0.001 us
MICRO2NANO = 1.0e3 # 1 us = 1000 ns
MEGAHERTZ = 1.0 # MHz
GIGAHERTZ = 1.0e3 # 1 GHz = 1000 MHz

# Q1 parameters copied from the current QUAM state.
# Frequencies are represented in MHz/rad-us here.  The QUAM state stores the
# anharmonicity as a positive magnitude; the Duffing Hamiltonian uses the
# signed transition anharmonicity, hence the minus sign below.
qubit_params = {
    "n_levels": 6, # can take 4,5,6
    "omega_01": 2 * np.pi * 4652.335219008163 * MEGAHERTZ,  # Q1 f01, rad/us
    "detuning": -0.020 * MEGAHERTZ,  # Q1 drive detuning: -20 kHz
    "alpha": -2 * np.pi * 183.85 * MEGAHERTZ,  # Q1 f12-f01, rad/us
    "drive_phase": 0.0,
    "T1": 56.840007607 * MICROSECOND,  # Q1, converted from state seconds
    # Tphi inferred from Q1 T2ramsey: 1/T2 = 1/(2*T1) + 1/Tphi.
    "Tphi": 15.735006834 * MICROSECOND,
    "T2echo": 65.839371433 * MICROSECOND,  # Q1 T2echo, reference only
    "n_photon": 0.02,
}

# parameters that define the analytical form of the pulse
sampling_rate = 1.0  # GSa/s; one sample lasts 1 / sampling_rate ns
pulse_analytical_params = {
    "pulse_type": "raised_cosine",  # fast, raised_cosine, gaussian
    # Default total gate duration is 32 ns; notebooks override tp for scans.
    "tp": (32.0 - 1.0 / sampling_rate) * NANOSECOND,
    "padding": (1.0 / sampling_rate) * NANOSECOND,
    "rot_angle": np.pi / 2,
    "drive_phase": 0.0,
    "drag_type": "L",  # L(beta≈1.0), P(beta≈0.5)
    # Q1's current QUAM DragCosine alpha; duration scans recalibrate beta.
    "beta": 0.10000000000000187,
}

# parameters that used to build the pulse waveforms numerically
delta_t = 0.005 * NANOSECOND  # Numerical waveform grid, not the hardware sample period.
pulse_build_options = {"delta_t": delta_t}
if pulse_analytical_params["pulse_type"] == "fast":
    pulse_build_options.update({
        "Nbasis": 4,
        "sideband_intervals": [  # MHz
            [0.95 * abs(qubit_params["alpha"]) / (2 * np.pi),
             1.05 * abs(qubit_params["alpha"]) / (2 * np.pi)],
            [2 * abs(qubit_params["alpha"]) / (2 * np.pi), 1000],
        ],
        "sideband_weights": [1.0, 0.2],
    })
elif pulse_analytical_params["pulse_type"] == "gaussian":
    pulse_build_options["sigma"] = pulse_analytical_params["tp"] / 4

freq_list = np.linspace(-1000, 1000, 2001) * MEGAHERTZ  # MHz

solver_options = {
    "atol": 1e-10, 
    "rtol": 1e-9, 
    "max_step": pulse_analytical_params["tp"] / 100,
    "store_states": False, 
    "store_final_state": True, 
    "nsteps": 100000,
}

simulation_params = {
    "include_dissipation": True,
    "solver_options": {
        "atol": 1e-10,
        "rtol": 1e-9,
        "max_step": pulse_analytical_params["tp"] / 100,
        "store_states": True,
        "store_final_state": True,
    },
}


def initialize_calibration(qubit_params, pulse_analytical_params, pulse_build_options):
    """Build a fresh step0 result, including simulation_params, for one pulse.

    Inputs are copied. Rebuild for each tp (pulse duration, excluding padding).
    max_step follows tp / 100. For Gaussian pulses, omit sigma from build options
    to use the current tp / 4; an explicitly supplied sigma is preserved.
    """
    qubit_params = deepcopy(qubit_params)
    pulse_analytical_params = deepcopy(pulse_analytical_params)
    pulse_build_options = deepcopy(pulse_build_options)
    n_levels = qubit_params["n_levels"]
    if n_levels < 2:
        raise ValueError("Calibration requires at least two levels.")

    H0, HI, HQ, c_ops = construct_single_qubit_hamiltonian(qubit_params)
    current_simulation_params = deepcopy(simulation_params)
    if not current_simulation_params["include_dissipation"]:
        c_ops = []
    current_solver_options = deepcopy(solver_options)
    current_solver_options["max_step"] = pulse_analytical_params["tp"] / 100
    if pulse_analytical_params["pulse_type"] == "gaussian":
        pulse_build_options.setdefault("sigma", pulse_analytical_params["tp"] / 4)
    drag_pulses_digital = build_drag_pulse(
        qubit_params, pulse_analytical_params, **pulse_build_options)

    basis = [qt.basis(n_levels, k) for k in range(n_levels)]
    state0, state1 = basis[:2]
    projectors = [state.proj() for state in basis]
    operators = {
        "sigma_0": projectors[0] + projectors[1],
        "sigma_x": state0 * state1.dag() + state1 * state0.dag(),
        "sigma_y": -1j * state0 * state1.dag() + 1j * state1 * state0.dag(),
        "sigma_z": projectors[0] - projectors[1],
        **{f"P{k}": projector for k, projector in enumerate(projectors)},
        "P01_comp": projectors[0] + projectors[1],
    }
    target_gate = (
        -1j * pulse_analytical_params["rot_angle"] / 2 * operators["sigma_x"]
    ).expm()
    gate_params = {
        "axis": "x",
        "angle": pulse_analytical_params["rot_angle"],
        "target_gate": target_gate,
    }
    initial_states = {
        "0": state0,
        "1": state1,
        "+x": (state0 + state1).unit(),
        "-x": (state0 - state1).unit(),
        "+y": (state0 + 1j * state1).unit(),
        "-y": (state0 - 1j * state1).unit(),
    }
    expect_list = projectors + [operators[key] for key in ("sigma_x", "sigma_y", "sigma_z")]
    current_simulation_params.update({
        "solver_options": current_solver_options,
        "Hamiltonians": [H0, HI, HQ, c_ops],
        "initial_states": initial_states,
        "time_list": drag_pulses_digital["time"],
        "basis": basis,
        "projectors": projectors,
        "operators": operators,
        "expectation_operators": expect_list,
    })
    return {
        "name": "INITIAL_SETTINGS",
        "step": 0,
        "settings": None,
        "status": "initialization of parameters",
        "data": None,
        "qubit_params": qubit_params,
        "pulse_analytical_params": pulse_analytical_params,
        "pulse_build_options": pulse_build_options,
        "simulation_params": current_simulation_params,
        "gate_params": gate_params,
        "initial_states": initial_states,
        "amplitude_scale": 1.0,
        "beta": pulse_analytical_params["beta"],
        "varphi_z": 0.0,
        "I": drag_pulses_digital["I"],
        "Q": drag_pulses_digital["Q"],
    }

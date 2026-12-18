# %% {Imports}
from dataclasses import asdict

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from qm.qua import *
from iqcc_cloud_client.qmm_cloud import CloudQuantumMachine
from qualang_tools.loops import from_array
from qualang_tools.multi_user import qm_session
from qualang_tools.results import progress_counter
from qualibrate import QualibrationNode
from quam_config import Quam
from calibration_utils.bangbang import (
    Parameters,
    process_raw_dataset,
    fit_raw_data,
    log_fitted_results,
    plot_raw_data_with_fit,
)
from calibration_utils.bangbang.acquisition import validate_result_handles
from calibration_utils.reference_iq import ReferenceIQAcquisition, IQ_NAMES, MOMENT_NAMES
from qualibration_libs.parameters import get_qubits
from qualibration_libs.runtime import simulate_and_plot
from qualibration_libs.data import XarrayDataFetcher


# %% {Node initialisation}
description = """
BANGBANG AMPLITUDE ERROR AMPLIFICATION
Scan a common I/Q amplitude multiplier, keeping DRAG alpha and phase correction fixed.
Chronological sequence: X90, [X90, X90, X90, X90]^N (4*N + 1 pulses).
Minimize mean((s - target_probability)**2) over N >= 1. By default s is the
unclipped IQ projection onto same-point reset/X180 references. Binary state
discrimination remains available as a legacy mode. References triple the
number of preparations/readouts; they do not measure leakage.

Prerequisites: calibrated X90, drive frequency, reference X180, IQ readout and reset.
Phase values are QUA oscillator-frame increments, not automatically the same sign
as a QuTiP virtual-Z angle. Half the correction is applied before and half after
each pulse. Frames are reset for every shot. The phase correction comes from
qubit.extras["phase_correction_rad"][operation], unless explicitly overridden.
Only the selected operation amplitude is updated; other named pulses are not retuned.
Ordinary xy.play() does not apply the stored phase correction.

Node entry point in 1Q_calibrations; parameters, analysis and plotting live in
calibration_utils.bangbang.
Reference: https://arxiv.org/html/2402.17757v2#A7
"""
node = QualibrationNode[Parameters, Quam](
    name="10d_bangbang", 
    description=description,
    parameters=Parameters(), 
    machine=Quam.load(),
)

# Any parameters that should change for debugging purposes only should go in here
# These parameters are ignored when run through the GUI or as part of a graph
@node.run_action(skip_if=node.modes.external)
def custom_param(node: QualibrationNode[Parameters, Quam]):
    # You can get type hinting in your IDE by typing node.parameters.
    # node.parameters.qubits = ["q1", "q2"]
    pass


# %% {Create_QUA_program}
@node.run_action(skip_if=node.parameters.load_data_id is not None)
def create_qua_program(node: QualibrationNode[Parameters, Quam]):
    node.namespace["qubits"] = qubits = get_qubits(node)
    p = node.parameters
    values = np.arange(p.min_amp_factor, p.max_amp_factor, p.amp_factor_step)
    if len(values) < 3:
        raise ValueError("The sweep must contain at least three points (maximum is exclusive).")
    repetitions = np.arange(p.max_repetitions + 1)
    node.namespace["sweep_axes"] = {
        "qubit": xr.DataArray(qubits.get_names()),
        "repetitions": xr.DataArray(repetitions, attrs={"long_name": "Number of four-pulse blocks"}),
        "amp_factor": xr.DataArray(values, attrs={"long_name": "X90 amplitude multiplier", "units": ""}),
    }

    def play_x90(qubit, phase_turns, amplitude=1.0, axis_turns=0.0):
        # Axis rotations do not remove the accumulated phase correction.
        frame_rotation_2pi(phase_turns * 0.5 + axis_turns, qubit.xy.name)
        play(p.operation * amp(amplitude), qubit.xy.name)
        frame_rotation_2pi(phase_turns * 0.5 - axis_turns, qubit.xy.name)

    with program() as node.namespace["qua_program"]:
        if p.use_state_discrimination:
            state = [declare(int) for _ in qubits]
            state_st = [declare_stream() for _ in qubits]
        else:
            iq = ReferenceIQAcquisition(len(qubits))
        n, repeat, count = declare(int), declare(int), declare(int)
        value = declare(fixed)
        n_st = declare_stream()

        for multiplexed_qubits in qubits.batch():
            for qubit in multiplexed_qubits.values():
                node.machine.initialize_qpu(target=qubit)
            align()
            with for_(n, 0, n < p.num_shots, n + 1):
                save(n, n_st)
                with for_(*from_array(repeat, repetitions)):
                    with for_(*from_array(value, values)):
                        if not p.use_state_discrimination:
                            iq.references(multiplexed_qubits, p)
                        for qubit in multiplexed_qubits.values():
                            reset_frame(qubit.xy.name)
                            qubit.reset(p.reset_type, p.simulate)
                        align()
                        for qubit in multiplexed_qubits.values():
                            phase_rad = p.phase_correction_rad
                            if phase_rad is None:
                                phase_rad = qubit.extras.get("phase_correction_rad", {}).get(p.operation, 0.0)
                            phase_turns = phase_rad / (2 * np.pi)

                            def play_blocks():
                                play_x90(qubit, phase_turns, amplitude=value)
                                with for_(count, 0, count < repeat, count + 1):
                                    for _ in range(4):
                                        play_x90(qubit, phase_turns, amplitude=value)

                            if p.use_strict_timing:
                                with strict_timing_():
                                    play_blocks()
                            else:
                                play_blocks()
                            reset_frame(qubit.xy.name)
                        align()
                        for i, qubit in multiplexed_qubits.items():
                            if p.use_state_discrimination:
                                qubit.readout_state(state[i])
                                save(state[i], state_st[i])
                            else:
                                iq.measure(qubit, i)

        with stream_processing():
            n_st.save("n")
            if p.use_state_discrimination:
                for i in range(len(qubits)):
                    state_st[i].buffer(len(values)).buffer(len(repetitions)).average().save(f"state{i + 1}")
            else:
                iq.process_streams(len(values), len(repetitions))


# %% {Simulate}
@node.run_action(skip_if=node.parameters.load_data_id is not None or not node.parameters.simulate)
def simulate_qua_program(node: QualibrationNode[Parameters, Quam]):
    qmm = node.machine.connect()
    config = node.machine.generate_config()
    samples, fig, wf_report = simulate_and_plot(qmm, config, node.namespace["qua_program"], node.parameters)
    node.results["simulation"] = {"figure": fig, "wf_report": wf_report, "samples": samples}


# %% {Execute}
@node.run_action(skip_if=node.parameters.load_data_id is not None or node.parameters.simulate)
def execute_qua_program(node: QualibrationNode[Parameters, Quam]):
    qmm = node.machine.connect()
    config = node.machine.generate_config()
    with qm_session(qmm, config, timeout=node.parameters.timeout) as qm:
        if isinstance(qm, CloudQuantumMachine):
            job = qm.execute(node.namespace["qua_program"], options={"timeout": node.parameters.timeout})
        else:
            job = qm.execute(node.namespace["qua_program"])
        node.namespace["job"] = job
        node.results["execution_diagnostics"] = validate_result_handles(
            job, len(node.namespace["qubits"]),
            ("state",) if node.parameters.use_state_discrimination else IQ_NAMES + MOMENT_NAMES,
        )
        data_fetcher = XarrayDataFetcher(job, node.namespace["sweep_axes"])
        for dataset in data_fetcher:
            progress_counter(data_fetcher.get("n", 0), node.parameters.num_shots, start_time=data_fetcher.t_start)
        node.log(job.execution_report())
    node.results["ds_raw"] = dataset


# %% {Load_historical_data}
@node.run_action(skip_if=node.parameters.load_data_id is None)
def load_data(node: QualibrationNode[Parameters, Quam]):
    load_data_id = node.parameters.load_data_id
    node.load_from_id(load_data_id)
    node.parameters.load_data_id = load_data_id
    node.namespace["qubits"] = get_qubits(node)


# %% {Analyse_data}
@node.run_action(skip_if=node.parameters.simulate)
def analyse_data(node: QualibrationNode[Parameters, Quam]):
    node.results["ds_raw"] = process_raw_dataset(node.results["ds_raw"], node)
    node.results["ds_fit"], fit_results = fit_raw_data(node.results["ds_raw"], node)
    node.results["fit_results"] = {name: asdict(result) for name, result in fit_results.items()}
    log_fitted_results(node.results["fit_results"], log_callable=node.log)
    node.outcomes = {
        name: "successful" if result["success"] else "failed"
        for name, result in node.results["fit_results"].items()
    }


# %% {Plot_data}
@node.run_action(skip_if=node.parameters.simulate)
def plot_data(node: QualibrationNode[Parameters, Quam]):
    node.results["figures"] = plot_raw_data_with_fit(
        node.results["ds_raw"], node.namespace["qubits"],
        node.results["ds_fit"], node.results["fit_results"],
        target_probability=node.parameters.target_probability,
    )
    plt.show()


# %% {Update_state}
@node.run_action(skip_if=node.parameters.simulate or node.parameters.load_data_id is not None or not node.parameters.update_state)
def update_state(node: QualibrationNode[Parameters, Quam]):
    with node.record_state_updates():
        for qubit in node.namespace["qubits"]:
            if node.outcomes[qubit.name] == "failed":
                continue
            result = node.results["fit_results"][qubit.name]
            qubit.xy.operations[node.parameters.operation].amplitude = None
            qubit.xy.operations[node.parameters.operation].amplitude = result["amplitude"]


# %% {Save_results}
@node.run_action()
def save_results(node: QualibrationNode[Parameters, Quam]):
    node.save()

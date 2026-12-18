# %% {Imports}
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from qm.qua import *
from qualang_tools.multi_user import qm_session
from qualang_tools.results import progress_counter
from qualibrate import QualibrationNode
from iqcc_cloud_client.qmm_cloud import CloudQuantumMachine
from quam_config import Quam
from qualibration_libs.parameters import get_qubits
from qualibration_libs.runtime import simulate_and_plot
from qualibration_libs.data import XarrayDataFetcher
from calibration_utils.phase_frame_diagnostic import (
    Parameters, CASES, process_raw_dataset, fit_raw_data, plot_raw_data,
)
from calibration_utils.bangbang.acquisition import validate_result_handles

# %% {Node initialisation}
node = QualibrationNode[Parameters, Quam](
    name="10c_phase_frame_diagnostic",
    description="Compare reset, native X/Y gates and static/dynamic frame rotation. No calibration updates.",
    parameters=Parameters(), machine=Quam.load(),
)

# %% {Create_QUA_program}
@node.run_action(skip_if=node.parameters.load_data_id is not None)
def create_qua_program(node: QualibrationNode[Parameters, Quam]):
    if not node.parameters.qubits:
        raise ValueError("No qubit selected. Select q1 or q2 explicitly before running the diagnostic.")
    node.namespace["qubits"] = qubits = get_qubits(node)
    p = node.parameters
    for q in qubits:
        if q.name not in ("q1", "q2"):
            raise ValueError("Select q1 or q2 only")
        for op in (p.operation, p.y_operation, p.pi_operation):
            if op not in q.xy.operations:
                raise ValueError(f"{q.name}: missing operation {op}")
    node.namespace["sweep_axes"] = {
        "qubit": xr.DataArray(qubits.get_names()),
        "case_index": xr.DataArray(np.arange(len(CASES))),
    }
    with program() as node.namespace["qua_program"]:
        state = [declare(int) for _ in qubits]
        streams = [declare_stream() for _ in qubits]
        I = [declare(fixed) for _ in qubits]
        Q = [declare(fixed) for _ in qubits]
        I_st = [declare_stream() for _ in qubits]
        Q_st = [declare_stream() for _ in qubits]
        n = declare(int)
        case = declare(int)
        phase = declare(fixed)
        n_st = declare_stream()
        for batch in qubits.batch():
            for q in batch.values():
                node.machine.initialize_qpu(target=q)
            align()
            with for_(n, 0, n < p.num_shots, n + 1):
                save(n, n_st)
                with for_(case, 0, case < len(CASES), case + 1):
                    for q in batch.values():
                        reset_frame(q.xy.name)
                        q.reset(p.reset_type, p.simulate)
                    align()
                    assign(phase, 0.0)
                    for q in batch.values():
                        with switch_(case):
                            with case_(0):
                                q.xy.wait(q.xy.operations[p.operation].length // 4)
                            with case_(1):
                                play(p.operation, q.xy.name)
                            with case_(2):
                                play(p.y_operation, q.xy.name)
                            with case_(3):
                                play(p.pi_operation, q.xy.name)
                            with case_(4):
                                play(p.operation * amp(1.0), q.xy.name)
                            with case_(5):
                                frame_rotation_2pi(.25, q.xy.name)
                                play(p.operation * amp(1.0), q.xy.name)
                                frame_rotation_2pi(-.25, q.xy.name)
                            with case_(6):
                                frame_rotation_2pi(phase * (1 / (2*np.pi)) * .5, q.xy.name)
                                play(p.operation * amp(1.0), q.xy.name)
                                frame_rotation_2pi(phase * (1 / (2*np.pi)) * .5, q.xy.name)
                            with case_(7):
                                frame_rotation_2pi(phase * (1 / (2*np.pi)) * .5 + .25, q.xy.name)
                                play(p.operation * amp(1.0), q.xy.name)
                                frame_rotation_2pi(phase * (1 / (2*np.pi)) * .5 - .25, q.xy.name)
                        reset_frame(q.xy.name)
                    align()
                    for i, q in batch.items():
                        # Same measurement and threshold as readout_state, retaining IQ.
                        q.resonator.measure("readout", qua_vars=(I[i], Q[i]))
                        assign(state[i], Cast.to_int(I[i] > q.resonator.operations["readout"].threshold))
                        wait(q.resonator.depletion_time // 4, q.resonator.name)
                        save(state[i], streams[i])
                        save(I[i], I_st[i])
                        save(Q[i], Q_st[i])
        with stream_processing():
            n_st.save("n")
            for i in range(len(qubits)):
                streams[i].buffer(len(CASES)).average().save(f"state{i+1}")
                I_st[i].buffer(len(CASES)).average().save(f"I{i+1}")
                Q_st[i].buffer(len(CASES)).average().save(f"Q{i+1}")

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
        # qm_session timeout only controls waiting for machine availability.
        # IQCC execution has a separate timeout (otherwise defaults to 60 s).
        if isinstance(qm, CloudQuantumMachine):
            job = qm.execute(
                node.namespace["qua_program"],
                options={"timeout": node.parameters.timeout},
            )
        else:
            job = qm.execute(node.namespace["qua_program"])
        node.namespace["job"] = job
        validate_result_handles(job, len(node.namespace["qubits"]))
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
    node.results["diagnostic_results"] = fit_raw_data(node.results["ds_raw"], node)
    for q, results in node.results["diagnostic_results"].items():
        node.log(f"{q}: {results}")

# %% {Plot_data}
@node.run_action(skip_if=node.parameters.simulate)
def plot_data(node: QualibrationNode[Parameters, Quam]):
    node.results["figures"] = plot_raw_data(node.results["ds_raw"], node.namespace["qubits"])
    plt.show()

# %% {Save_results}
@node.run_action()
def save_results(node: QualibrationNode[Parameters, Quam]):
    node.save()

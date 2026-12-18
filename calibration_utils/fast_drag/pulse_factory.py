"""Construct FAST-DRAG QUAM pulses from an existing machine state.

This module keeps FAST-DRAG pulse construction in one place so the calibration
nodes can reuse the existing power-Rabi, phase-error, bang-bang and RB logic
without copying cosine-pulse parameter handling into every node.
"""

from pathlib import Path

from .design import design_from_state
from .quam_pulses import DragFastPulse


def build_fast_pulse(
    machine,
    state_path: str | Path,
    qubit: str,
    duration_ns: int | None = None,
    *,
    variant: str = "L",
    reference_operation: str = "x90",
    amplitude: float | None = None,
    alpha: float | None = None,
    detuning: float | None = None,
    axis_angle: float | None = None,
):
    """Return ``(pulse, design_plan)`` for a FAST-DRAG candidate.

    The reference operation supplies the current calibrated scale and QUAM
    metadata by default.  Only the FAST shape coefficients are calculated
    offline here; amplitude, alpha and phase still require experimental
    calibration for the requested duration.
    """
    qubit_obj = machine.qubits[qubit]
    reference = qubit_obj.xy.operations[reference_operation]
    if duration_ns is None:
        duration_ns = int(reference.length)
    if int(duration_ns) != duration_ns or duration_ns <= 0:
        raise ValueError("duration_ns must be a positive integer number of ns")
    state_path = Path(state_path)
    plan = design_from_state(state_path, int(duration_ns), qubit=qubit, variant=variant)

    pulse = DragFastPulse(
        length=int(duration_ns),
        amplitude=float(reference.amplitude if amplitude is None else amplitude),
        coefficients=plan["coefficients"],
        alpha=float(reference.alpha if alpha is None else alpha),
        anharmonicity=float(reference.anharmonicity),
        detuning=float(reference.detuning if detuning is None else detuning),
        axis_angle=float(reference.axis_angle if axis_angle is None else axis_angle),
        digital_marker=reference.digital_marker,
    )
    return pulse, plan


def install_fast_pulse(
    machine,
    state_path: str | Path,
    qubit: str,
    duration_ns: int | None = None,
    *,
    operation_name: str = "x90_DragFast",
    **kwargs,
):
    """Install a candidate operation in an in-memory QUAM machine only.

    The machine is not connected and the state file is not modified.  This is
    intended for node setup before generating a configuration or QUA program.
    """
    pulse, plan = build_fast_pulse(machine, state_path, qubit, duration_ns, **kwargs)
    machine.qubits[qubit].xy.operations[operation_name] = pulse
    return pulse, plan

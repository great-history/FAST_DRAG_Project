"""Cliffords synthesized only from the calibrated X90 envelope.

Phase convention matches phase_error_amplification: half the correction before
and after each physical pulse; frame accumulates until the end of a shot.
"""
import numpy as np
from qm.qua import frame_rotation_2pi, play, amp

CLIFFORDS = ((), ('x180',), ('y180',), ('y180', 'x180'), ('x90', 'y90'), ('x90', '-y90'), ('-x90', 'y90'), ('-x90', '-y90'), ('y90', 'x90'), ('y90', '-x90'), ('-y90', 'x90'), ('-y90', '-x90'), ('x90',), ('-x90',), ('y90',), ('-y90',), ('-x90', 'y90', 'x90'), ('-x90', '-y90', 'x90'), ('x180', 'y90'), ('x180', '-y90'), ('y180', 'x90'), ('y180', '-x90'), ('x90', 'y90', 'x90'), ('-x90', 'y90', '-x90'))
AXES = {"x90": 0.0, "-x90": 0.5, "y90": 0.25, "-y90": -0.25}

def expanded_clifford(index):
    return tuple(half for op in CLIFFORDS[index]
                 for half in (("x90", "x90") if op == "x180" else
                              ("y90", "y90") if op == "y180" else (op,)))

MEAN_PULSES_PER_CLIFFORD = sum(len(expanded_clifford(i)) for i in range(24)) / 24

def resolve_phase(qubit, parameters):
    if not parameters.apply_phase_correction:
        return 0.0
    value = parameters.phase_correction_rad
    if value is None:
        value = qubit.extras.get("phase_correction_rad", {}).get(parameters.operation)
    if value is None or not np.isfinite(value):
        raise ValueError(f"{qubit.name}: supply a finite phase correction or calibrate it first")
    return float(value)

def play_half_turn(qubit, operation, axis, correction_rad):
    half_turns = correction_rad / (4 * np.pi)
    frame_rotation_2pi(half_turns + AXES[axis], qubit.xy.name)
    play(operation * amp(1.0), qubit.xy.name)
    frame_rotation_2pi(half_turns - AXES[axis], qubit.xy.name)

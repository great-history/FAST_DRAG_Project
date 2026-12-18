from typing import Literal, Optional

import numpy as np
from qualibrate import NodeParameters
from qualibrate.core.parameters import RunnableParameters
from qualibration_libs.parameters import CommonNodeParameters, QubitsExperimentNodeParameters


class NodeSpecificParameters(RunnableParameters):
    """Parameters for Power Rabi of an in-memory FAST-DRAG X90 operation."""

    num_shots: int = 50
    min_amp_factor: float = 0.0
    max_amp_factor: float = 2.0
    amp_factor_step: float = 0.05
    operation: Literal["x90_DragFast"] = "x90_DragFast"
    max_number_pulses_per_sweep: int = 1
    update_x90: bool = False
    duration_ns: Optional[int] = None
    """FAST duration in ns; None uses the selected qubit's state length."""
    variant: Literal["L", "P"] = "L"
    reference_operation: Literal["x90", "x180"] = "x90"


class Parameters(
    NodeParameters,
    CommonNodeParameters,
    NodeSpecificParameters,
    QubitsExperimentNodeParameters,
):
    """Parameter set for ``fast_power_rabi``."""


def get_number_of_pulses(parameters: NodeSpecificParameters):
    """Return pulse counts while treating FAST X90 as an X90-like operation."""
    if parameters.max_number_pulses_per_sweep <= 1:
        return np.array([1], dtype=int)
    if parameters.operation == "x180":
        return np.arange(1, parameters.max_number_pulses_per_sweep, 2, dtype=int)
    if parameters.operation in {"x90", "-x90", "y90", "-y90", "x90_DragFast"}:
        return np.arange(2, parameters.max_number_pulses_per_sweep, 4, dtype=int)
    raise ValueError(f"Unrecognized operation {parameters.operation}.")

from typing import Literal, Optional

from pydantic import Field
from qualibrate import NodeParameters
from qualibrate.core.parameters import RunnableParameters
from qualibration_libs.parameters import CommonNodeParameters, QubitsExperimentNodeParameters


class NodeSpecificParameters(RunnableParameters):
    num_shots: int = Field(default=1000, ge=1)
    operation: str = "x90"
    """Base calibrated +X90 operation; all axes use this same envelope."""
    max_repetitions: int = Field(default=20, ge=1)
    min_phase_rad: float = -0.3
    max_phase_rad: float = 0.3
    phase_step_rad: float = Field(default=0.01, gt=0)
    """Total per-pulse correction in radians; upper sweep bound is excluded."""
    use_strict_timing: bool = False
    target_probability: float = Field(default=0.5, ge=0, le=1)
    """Target reference-normalized IQ projection (or binary probability in legacy mode)."""
    max_reference_deviation: float = Field(default=0.1, gt=0, lt=0.5)
    """Maximum mean N=0 deviation from target; rejects failed single-Y90 references."""
    reference_operation: str = "x180"
    """Calibrated pi pulse used only to prepare the excited IQ reference."""
    min_reference_snr: float = Field(default=5.0, gt=0)
    """Minimum reference separation divided by uncertainty of the reference mean difference."""
    update_state: bool = False


class Parameters(NodeParameters, CommonNodeParameters, NodeSpecificParameters, QubitsExperimentNodeParameters):
    use_state_discrimination: bool = False
    """False acquires same-point g/e IQ references; True uses legacy binary state loss."""
    reset_type: Literal["thermal", "active", "active_gef"] = "thermal"

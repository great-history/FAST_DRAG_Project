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
    min_amp_factor: float = Field(default=0.95, ge=-2, lt=2)
    max_amp_factor: float = Field(default=1.05, gt=-2, le=2)
    amp_factor_step: float = Field(default=0.002, gt=0)
    phase_correction_rad: Optional[float] = None
    """None uses the saved per-operation phase correction, or zero if absent."""
    use_strict_timing: bool = False
    target_probability: float = Field(default=0.5, ge=0, le=1)
    """Target reference-normalized IQ projection (or binary probability in legacy mode)."""
    reference_operation: str = "x180"
    """Calibrated pi pulse used only to prepare the excited IQ reference."""
    min_reference_snr: float = Field(default=5.0, gt=0)
    """Minimum reference separation divided by uncertainty of the reference mean difference."""
    update_state: bool = False


class Parameters(NodeParameters, CommonNodeParameters, NodeSpecificParameters, QubitsExperimentNodeParameters):
    use_state_discrimination: bool = False
    """False acquires same-point g/e IQ references; True uses legacy binary state loss."""
    reset_type: Literal["thermal", "active", "active_gef"] = "thermal"

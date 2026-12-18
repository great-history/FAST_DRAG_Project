from typing import Optional, Literal
import numpy as np
from pydantic import Field
from calibration_utils.single_qubit_randomized_benchmarking.parameters import Parameters as BaseParameters

class Parameters(BaseParameters):
    qubits: list[str] = Field(default_factory=list)
    operation: str = "x90"
    apply_phase_correction: bool = True
    phase_correction_rad: Optional[float] = None
    """Total correction per physical X90 in radians; None reads qubit.extras."""
    update_state: bool = False
    reset_type: Literal["thermal", "active", "active_gef"] = "thermal"
    use_state_discrimination: bool = False
    multiplexed: bool = False
    num_random_sequences: int = Field(default=30, ge=2)
    num_shots: int = Field(default=20, ge=1)
    max_circuit_depth: int = Field(default=512, ge=4)
    delta_clifford: int = Field(default=32, ge=1)
    seed: Optional[int] = 12345
    timeout: int = 600

    def get_depths(self):
        if self.log_scale:
            depths = super().get_depths()
        else:
            depths = np.unique(np.r_[1, np.arange(self.delta_clifford, self.max_circuit_depth + 1, self.delta_clifford)])
        if len(depths) < 4:
            raise ValueError("RB fit requires at least four distinct positive depths")
        return depths

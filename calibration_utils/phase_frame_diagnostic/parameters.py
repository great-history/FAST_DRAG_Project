from typing import Literal
from pydantic import Field
from qualibrate import NodeParameters
from qualibrate.core.parameters import RunnableParameters
from qualibration_libs.parameters import CommonNodeParameters, QubitsExperimentNodeParameters


class NodeSpecificParameters(RunnableParameters):
    num_shots: int = Field(default=200, ge=1)
    operation: str = "x90"
    y_operation: str = "y90"
    pi_operation: str = "x180"


class Parameters(NodeParameters, CommonNodeParameters, NodeSpecificParameters, QubitsExperimentNodeParameters):
    qubits: list[str] = Field(default_factory=list)
    """Select q1 or q2 explicitly before running; an empty list does not select all qubits."""
    use_state_discrimination: Literal[True] = True
    reset_type: Literal["thermal"] = "thermal"

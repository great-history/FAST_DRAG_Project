"""New QUAM adapter; the original pulses.py remains untouched."""
import numpy as np
from quam.core import quam_dataclass
from quam.components.pulses import Pulse
from .sampled_waveforms import drag_fast_pulse_waveforms


@quam_dataclass
class DragFastPulse(Pulse):
    amplitude: float
    coefficients: list[float]
    alpha: float
    anharmonicity: float
    detuning: float = 0.0
    axis_angle: float = 0.0

    def waveform_function(self):
        I, Q = drag_fast_pulse_waveforms(
            amplitude=self.amplitude, length=self.length,
            coefficients=list(self.coefficients), alpha=self.alpha,
            anharmonicity=self.anharmonicity, detuning=self.detuning,
            sampling_rate=self._get_sampling_rate())
        if not np.isfinite(self.axis_angle):
            raise ValueError("axis_angle must be finite")
        return (np.asarray(I) + 1j*np.asarray(Q))*np.exp(1j*self.axis_angle)

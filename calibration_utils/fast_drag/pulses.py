# calibration_utils/fast_drag/pulses.py

import numpy as np

from quam.core import quam_dataclass
from quam.components.pulses import Pulse

from .waveforms import drag_fast_pulse_waveforms


@quam_dataclass
class DragFastPulse(Pulse):
    amplitude: float
    coefficients: list[float]
    alpha: float
    anharmonicity: float

    detuning: float = 0.0
    axis_angle: float = 0.0

    def waveform_function(self):
        sampling_rate = self._get_sampling_rate()

        I, Q = drag_fast_pulse_waveforms(
            amplitude=self.amplitude,
            length=self.length,
            coefficients=list(self.coefficients),
            alpha=self.alpha,
            anharmonicity=self.anharmonicity,
            detuning=self.detuning,
            sampling_rate=sampling_rate,
        )

        I = np.asarray(I, dtype=float)
        Q = np.asarray(Q, dtype=float)

        if I.ndim != 1 or Q.ndim != 1 or I.shape != Q.shape:
            raise ValueError("I 和 Q 必須是等長的一維陣列")

        expected_points = len(
            np.arange(self.length, step=1e9 / sampling_rate)
        )
        if I.size != expected_points:
            raise ValueError("取樣點數與 pulse 長度、取樣率不符")

        if not (np.isfinite(I).all() and np.isfinite(Q).all()):
            raise ValueError("波形包含 NaN 或無限值")

        # 與現有 DragCosinePulse 相同的旋轉慣例：
        # axis_angle = 0 對應 X 軸。
        return (I + 1j * Q) * np.exp(1j * self.axis_angle)
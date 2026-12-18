# calibration_utils/fast_drag/waveforms.py

def drag_fast_pulse_waveforms(
    *,
    amplitude: float,
    length: int,
    coefficients: list[float],
    alpha: float,
    anharmonicity: float,
    detuning: float = 0.0,
    sampling_rate: float = 1e9,
):
    """
    Parameters
    ----------
    amplitude:
        波形振幅尺度。
    length:
        pulse 時長，單位 ns。
    coefficients:
        FAST 包絡的係數；其基底與正規化方式需明確定義。
    alpha:
        DRAG 係數，沿用目前 QUAM 的參數命名。
    anharmonicity:
        非諧性，單位 Hz，需明確統一正負號慣例。
    detuning:
        包絡的頻率偏移，單位 Hz。
    sampling_rate:
        取樣率，單位 samples/s。

    Returns
    -------
    I, Q:
        兩個等長的一維實數陣列。
    """
    raise NotImplementedError(
        "在此實作經確認的 FAST-DRAG 包絡與導數公式"
    )
"""Same-point g/e IQ references for amplitude and phase calibration.

All IQ values remain in demodulation units. Normalized signal is not clipped
and is not a leakage measurement. Reference preparation errors remain.
"""
import numpy as np

IQ_NAMES = ("I", "Q", "Ig", "Qg", "Ie", "Qe")
MOMENT_NAMES = ("Ig_sq", "Qg_sq", "Ie_sq", "Qe_sq")


class ReferenceIQAcquisition:
    """Instantiate inside a QUA program; all streams share the sweep shape."""
    def __init__(self, num_qubits):
        from qm.qua import declare, declare_stream, fixed
        self.variables = {k: [declare(fixed) for _ in range(num_qubits)] for k in IQ_NAMES}
        self.streams = {k: [declare_stream() for _ in range(num_qubits)] for k in IQ_NAMES}

    def measure(self, qubit, index, suffix=""):
        from qm.qua import save, wait
        keys = ("I" + suffix, "Q" + suffix)
        qubit.resonator.measure("readout", qua_vars=tuple(self.variables[k][index] for k in keys))
        wait(qubit.resonator.depletion_time // 4, qubit.resonator.name)
        for key in keys:
            save(self.variables[key][index], self.streams[key][index])

    def references(self, batch, parameters):
        from qm.qua import reset_frame, align, play
        for suffix in ("g", "e"):
            for qubit in batch.values():
                reset_frame(qubit.xy.name)
                qubit.reset(parameters.reset_type, parameters.simulate)
            align()
            if suffix == "e":
                for qubit in batch.values():
                    play(parameters.reference_operation, qubit.xy.name)
            align()
            for i, qubit in batch.items():
                self.measure(qubit, i, suffix)
            align()

    def process_streams(self, num_values, num_repetitions):
        for key, streams in self.streams.items():
            for i, stream in enumerate(streams):
                stream.buffer(num_values).buffer(num_repetitions).average().save(f"{key}{i+1}")
                if key not in ("I", "Q"):
                    # Server-side stream arithmetic avoids fixed-point QUA squaring.
                    (stream * stream).buffer(num_values).buffer(num_repetitions).average().save(f"{key}_sq{i+1}")


def normalize_reference_iq(ds, node):
    if node.parameters.use_state_discrimination:
        return ds  # Historical binary datasets retain their original semantics.
    missing = set(IQ_NAMES + MOMENT_NAMES) - set(ds.data_vars)
    if missing:
        raise ValueError(f"Missing reference IQ streams: {sorted(missing)}. Acquire new data; old state-only runs cannot be normalized.")
    ds = ds.copy()
    di, dq = ds.Ie - ds.Ig, ds.Qe - ds.Qg
    distance_sq = di**2 + dq**2
    variance = sum((ds[k + "_sq"] - ds[k]**2).clip(min=0) for k in ("Ig", "Qg", "Ie", "Qe"))
    # Trace covariance of the difference of the two sample means.
    mean_variance = variance / max(node.parameters.num_shots - 1, 1)
    valid = (np.isfinite(distance_sq) & np.isfinite(mean_variance)
             & (distance_sq > 0) & (node.parameters.num_shots > 1)
             & (distance_sq > node.parameters.min_reference_snr**2 * mean_variance))
    ds["reference_distance"] = np.sqrt(distance_sq)
    ds["reference_mean_uncertainty"] = np.sqrt(mean_variance)
    ds["reference_valid"] = valid
    ds["normalized_signal"] = ((ds.I-ds.Ig)*di + (ds.Q-ds.Qg)*dq) / distance_sq.where(valid)
    ds.normalized_signal.attrs = {"long_name": "Reference-normalized IQ projection (unclipped)", "units": ""}
    ds.attrs["readout_analysis"] = "same-point g/e reference IQ projection"
    return ds


def calibration_signal(ds):
    return ds["normalized_signal"] if "normalized_signal" in ds else ds["state"]


def references_valid(ds, name):
    return bool(ds.reference_valid.sel(qubit=name).all()) if "reference_valid" in ds else True


def plot_reference_iq(ds, qubits, figures):
    if "normalized_signal" not in ds:
        return
    import matplotlib.pyplot as plt
    for qubit in qubits:
        d = ds.sel(qubit=qubit.name)
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        for suffix, label in (("g", "reset reference"), ("e", "X180 reference")):
            axes[0].scatter(d["I"+suffix].values.ravel(), d["Q"+suffix].values.ravel(), s=8, alpha=.4, label=label)
        axes[0].set(xlabel="Mean I (demod units)", ylabel="Mean Q (demod units)")
        axes[0].legend()
        axes[1].plot(d.reference_distance.values.ravel(), label="Reference separation")
        axes[1].plot(d.reference_mean_uncertainty.values.ravel(), label="Reference mean uncertainty")
        axes[1].set(xlabel="Flattened sweep point", ylabel="Demod units")
        axes[1].legend()
        fig.suptitle(f"{qubit.name}: IQ references; valid={bool(d.reference_valid.all())}")
        fig.tight_layout()
        figures[qubit.name + "_iq_references"] = fig

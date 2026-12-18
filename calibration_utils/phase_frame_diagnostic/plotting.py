import matplotlib.pyplot as plt
from .analysis import CASES


def plot_raw_data(ds, qubits):
    figures = {}
    for q in qubits:
        has_iq = "I" in ds and "Q" in ds
        fig, axes = plt.subplots(3 if has_iq else 1, 1, figsize=(10, 9 if has_iq else 4),
                                 sharex=True, squeeze=False)
        ax = axes[0, 0]
        ax.bar(range(len(CASES)), ds.state.sel(qubit=q.name).values)
        ax.axhline(.5, color="gray", linestyle="--", label="Ideal X90/Y90 reference")
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("Fraction classified excited")
        ax.set_title(q.name + ": pulse/frame diagnostic (no calibration update)")
        ax.legend()
        if has_iq:
            for row, key in enumerate(("I", "Q"), start=1):
                axes[row, 0].plot(range(len(CASES)), ds[key].sel(qubit=q.name).values, "o-")
                axes[row, 0].set_ylabel(f"Mean {key} (demod units)")
                axes[row, 0].ticklabel_format(axis="y", style="sci", scilimits=(0, 0), useOffset=False)
            axes[1, 0].axhline(q.resonator.operations["readout"].threshold,
                              color="red", linestyle="--", label="Current discrimination threshold")
            axes[1, 0].legend()
        axes[-1, 0].set_xticks(range(len(CASES)), CASES, rotation=30, ha="right")
        fig.tight_layout()
        figures[q.name] = fig
    return figures

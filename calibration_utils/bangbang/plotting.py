import matplotlib.pyplot as plt
from calibration_utils.reference_iq import calibration_signal, plot_reference_iq


def plot_raw_data_with_fit(ds_raw, qubits, ds_fit, fit_results, target_probability=0.5):
    """Plot pointwise squared deviation and its N >= 1 mean calibration loss."""
    figures = {}
    for qubit in qubits:
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        pointwise_loss = (calibration_signal(ds_raw).sel(qubit=qubit.name) - target_probability) ** 2
        pointwise_loss.plot(
            ax=axes[0], x="amp_factor", y="repetitions", vmin=0,
            cmap="viridis", cbar_kwargs={"label": r"$L_N(a) = [s(N,a)-s_\mathrm{target}]^2$"},
        )
        axes[0].set_title("Squared deviation (N=0 shown for reference)")
        ds_fit.loss.sel(qubit=qubit.name).plot(ax=axes[1])
        axes[1].set_title("Mean loss over N >= 1")
        axes[1].set_ylabel(r"$L(a)$")
        optimum = fit_results[qubit.name]["amplitude_factor"]
        if fit_results[qubit.name]["success"]:
            for ax in axes:
                ax.axvline(optimum, color="red", linestyle="--")
        else:
            axes[1].set_title("INVALID calibration - do not apply correction")
        mode = "reference-normalized IQ" if "normalized_signal" in ds_raw else "binary state"
        fig.suptitle(f"{qubit.name}: {mode}")
        fig.tight_layout()
        figures[qubit.name] = fig
    plot_reference_iq(ds_raw, qubits, figures)
    return figures


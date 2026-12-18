"""General curve plots for the DRAG notebooks.

Create figures outside this module. Apply defaults before creating axes with
plt.rcParams.update(plt_config). Convert units and take spectral magnitudes
before passing data to plot_our_curves.
"""

from typing import Any
from pathlib import Path
from matplotlib.axes import Axes
from mpl_toolkits.mplot3d import Axes3D
import numpy as np
from numpy.typing import ArrayLike


plt_config = {
    "figure.dpi": 140,
    "savefig.dpi": 300,
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 13,
    "axes.linewidth": 1.2,
    "legend.fontsize": 10,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "mathtext.fontset": "dejavusans",
}

# Fixed colors, independent of curve order or which levels are displayed.
plotting_styles = {
    "default": {"linewidth": 1.8},
    "P0": {"color": "#1f77b4"},
    "P1": {"color": "#ff7f0e"},
    "P2": {"color": "#2ca02c"},
    "P3": {"color": "#d62728"},
    "I": {"color": "#4033ff"},
    "Q": {"color": "#e60046"},
    "IQ": {"color": "#7b2cbf"},
    "leakage": {"color": "black", "linestyle": "--"},
    "FAST": {"color": "#4033ff"},
    "cosine": {"color": "#e60046"},
}

legend_styles = {
    "default": {"loc": "best", "framealpha": 0.9},
    "compact": {"loc": "best", "frameon": False, "fontsize": 9},
    "horizontal": {"loc": "upper center", "ncol": 4, "frameon": False},
}


def _set_axis(ax: Axes, axis: str, config: dict[str, Any]) -> None:
    """Apply labels, scale, ticks and limits to either x or y."""
    set_scale = getattr(ax, f"set_{axis}scale")
    if config.get("log", False):
        set_scale("log", nonpositive="clip")
    else:
        set_scale("linear")
    getattr(ax, f"set_{axis}label")(config.get(f"{axis}label", ""))
    if config.get(f"{axis}ticks") is not None:
        getattr(ax, f"set_{axis}ticks")(config[f"{axis}ticks"])
    # Set limits after ticks, since setting ticks can expand the axis limits.
    if config.get(f"{axis}lim") is not None:
        getattr(ax, f"set_{axis}lim")(config[f"{axis}lim"])


def _plot_curves(ax: Axes, xvalues, curves: dict[str, dict]) -> None:
    """Use the curve key as its default label and style name."""
    for name, curve in curves.items():
        style_name = curve.get("style_name", name)
        style = {**plotting_styles["default"],
                 **plotting_styles.get(style_name, {}),
                 **curve.get("style", {})}
        ax.plot(xvalues, curve["data"], label=curve.get("label", name), **style)


def plot_our_curves(
    ax: Axes,
    x_config: dict[str, Any],
    y_config: dict[str, dict[str, Any]],
    options: dict[str, Any] | None = None,
) -> tuple[Axes, Axes | None]:
    """Plot curves on one axes, optionally with a second y-axis.

    x_config: xvalues (required), xlabel, xticks, log, xlim.
    y_config: {"left": {...}, "right": {...}}; right is optional.
        Each side contains yvalues_dict, ylabel, yticks, log, ylim.
        yvalues_dict = {"P0": {"data": p0, "label": "P0",
                              "style": {"linestyle": "--"}}}.
        Use style_name="P0" to retain the level color under a different key.
        Arrays must match xvalues; data are plotted without transformations.
    options: title, grid_alpha, show_legend, legend_style, legend_config,
        axvlines: [{"x": 6, "label": "Pulse end", "style": {...}}],
        axvspans: [{"range": (4, 6), "label": "Band", "style": {...}}].
        Lines and spans use xvalues units and cover the axes height.
        save_path: optional image path, e.g. "output/pulse.png" or ".pdf".
        savefig_kwargs: optional Matplotlib savefig settings (dpi, etc.).
        Saves the entire figure at the end of this call. For multiple panels,
        set save_path only on the last call, after other panels are complete.

    Returns (ax_left, ax_right), with ax_right=None for a single y-axis.
    Call once per panel; the caller creates the figure and calls plt.show().
    """
    options = options or {}
    ax_right = ax.twinx() if "right" in y_config else None
    for side, current_ax in [("left", ax), ("right", ax_right)]:
        if current_ax is None:
            continue
        config = y_config[side]
        _plot_curves(current_ax, x_config["xvalues"], config["yvalues_dict"])
        _set_axis(current_ax, "y", config)
    _set_axis(ax, "x", x_config)

    for line in options.get("axvlines", []):
        style = {"color": "gray", "linestyle": "--", "linewidth": 1.2,
                 **line.get("style", {})}
        ax.axvline(line["x"], label=line.get("label", "_nolegend_"), **style)
    for span in options.get("axvspans", []):
        style = {"color": "#4740ff", "alpha": 0.12, "zorder": 0,
                 **span.get("style", {})}
        ax.axvspan(*span["range"], label=span.get("label", "_nolegend_"), **style)

    ax.set_title(options.get("title", ""))
    ax.grid(False)
    if ax_right is not None:
        ax_right.grid(False)

    
    if options.get("grid_alpha", 0) > 0:
        ax.grid(True, alpha=options["grid_alpha"])
    if options.get("show_legend", True):
        handles, labels = ax.get_legend_handles_labels()
        if ax_right is not None:
            right_handles, right_labels = ax_right.get_legend_handles_labels()
            handles += right_handles
            labels += right_labels
        legend = {**legend_styles[options.get("legend_style", "default")],
                  **options.get("legend_config", {})}
        ax.legend(handles, labels, **legend)
    if options.get("save_path") is not None:
        path = Path(options["save_path"])
        path.parent.mkdir(parents=True, exist_ok=True)
        settings = {"bbox_inches": "tight", **options.get("savefig_kwargs", {})}
        ax.figure.savefig(path, **settings)
    return ax, ax_right


def plot_bloch_sphere(
    ax: Axes3D,
    state_vectors: ArrayLike,
    options: dict[str, Any] | None = None,
):
    """Plot one Bloch trajectory on an existing 3D axes; return qt.Bloch.

    state_vectors: Bloch coordinates with shape (3, N), rows x, y, z.
        Pass coordinates, not state kets. No normalization is applied.
    options: title, style_name, style (color, linewidth, alpha, etc.),
        show_endpoints, start_color, end_color, elev, azim,
        sphere_config (qt.Bloch attributes), save_path, savefig_kwargs.
    The caller creates the axes with projection="3d" and calls plt.show().
    """
    import qutip as qt

    options = options or {}
    vectors = np.asarray(state_vectors)
    style = {"color": "#4033ff", "linewidth": 4, "alpha": 1.0,
             **plotting_styles.get(options.get("style_name", ""), {}),
             **options.get("style", {})}
    sphere = qt.Bloch(fig=ax.figure, axes=ax)
    sphere_config = {"point_marker": ["o"], "sphere_alpha": 0.15,
                     "frame_alpha": 0.15, "frame_width": 0.6,
                     **options.get("sphere_config", {})}
    for name, value in sphere_config.items():
        setattr(sphere, name, value)

    sphere.add_points(vectors, meth="l", colors=[style.pop("color")], **style)
    if options.get("show_endpoints", True):
        sphere.add_points(vectors[:, 0], colors=[options.get("start_color", "green")])
        sphere.add_points(vectors[:, -1], colors=[options.get("end_color", "red")])
    sphere.render()
    ax.view_init(elev=options.get("elev", 30), azim=options.get("azim", -150))
    ax.set_title(options.get("title", ""))

    if options.get("save_path") is not None:
        path = Path(options["save_path"])
        path.parent.mkdir(parents=True, exist_ok=True)
        settings = {"bbox_inches": "tight", **options.get("savefig_kwargs", {})}
        ax.figure.savefig(path, **settings)
    return sphere

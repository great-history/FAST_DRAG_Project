"""Editable TOML inputs and explicit creation of independent runs.

initialize_run() reuses the active folder; new_run() starts another run.
Neither operation updates notebook variables or recomputes existing results.
"""
from datetime import datetime, timezone
from pathlib import Path
import tomllib
import numpy as np

# Preserve the session directory even when IPython autoreloads this module.
if "_session_dir" not in globals():
    _session_dir = None


def initialize_run() -> Path:
    """Return the active folder, creating it only on the first call."""
    if _session_dir is None:
        return new_run()
    return _session_dir


def new_run(parameter_source: str | Path | None = None,
            output_dir: str | Path | None = None) -> Path:
    """Create and activate a new run without restarting the kernel.

    Default: copy parameters_template.toml into project/output/run_.../.
    Pass an earlier run's parameters.toml to start from those settings instead.
    Existing runs stay untouched; initialize_run() now reuses the new folder.
    Edit the copy, reload parameters, and rerun dependent calculations before
    saving results. Old notebook variables are not automatically updated.
    """
    global _session_dir
    project = Path(__file__).resolve().parent
    source = (Path(parameter_source) if parameter_source is not None
              else project / "parameters_template.toml")
    # Read first: a missing source should not leave an empty run directory.
    contents = source.read_bytes()
    parent = Path(output_dir) if output_dir is not None else project / "output"
    name = datetime.now(timezone.utc).strftime("run_%Y%m%d_%H%M%S_%fZ")
    folder = (parent / name).resolve()
    folder.mkdir(parents=True, exist_ok=False)
    (folder / "parameters.toml").write_bytes(contents)
    _session_dir = folder
    return folder


def load_parameters(path: str | Path) -> dict:
    """Read fresh inputs, convert MHz to rad/us, and select pulse options."""
    config = tomllib.loads(Path(path).read_text(encoding="utf-8-sig"))
    qubit = config["qubit"].copy()
    for source, target in [("frequency_01", "omega_01"),
                           ("anharmonicity", "alpha"), ("detuning", "detuning")]:
        qubit[target] = 2 * np.pi * qubit.pop(source)
    pulse = config["pulse"].copy()
    pulse["drive_phase"] = qubit["drive_phase"]
    options = config["pulse_options"][pulse["pulse_type"]].copy()
    if pulse["pulse_type"] == "gaussian":
        options["sigma"] = options.pop("sigma_over_tp") * pulse["tp"]
    options["delta_t"] = config["grid"]["delta_t"]
    def values(axis):
        return np.linspace(axis["minimum"], axis["maximum"], axis["points"])
    return {
        "qubit_params": qubit,
        "pulse_analytical_params": pulse,
        "pulse_build_options": options,
        "simulation_params": config["simulation"],
        "analysis_params": config["analysis"],
        "freq_list": values(config["spectrum"]),
        "scan_params": [{"name": name, "values": values(config["scan"][name])}
                        for name in ("amplitude_scale", "beta")],
        "max_workers": config["scan"]["max_workers"],
        "input_config": config,
    }

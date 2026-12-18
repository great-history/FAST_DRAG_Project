# FAST-DRAG additions (offline design)

Source: [Hyyppa et al., PRX Quantum 5, 030353, Eqs. 2-5 and Appendix F](https://arxiv.org/html/2402.17757v2).

No original file was changed. In particular, the old `pulses.py` still calls the
unimplemented old `waveforms.py`. Import the NEW adapter explicitly:

```python
from calibration_utils.fast_drag.design import design_from_state
from calibration_utils.fast_drag.quam_pulses import DragFastPulse

# STATE_PATH is the existing notebook's state.json path.
# machine is a fresh Quam.load(STATE_PATH.parent), used only in memory.
q = machine.qubits["q2"]
reference = q.xy.operations["x90"]
plan = design_from_state(STATE_PATH, reference.length, "q2", "L")
print(plan)

# Construction example only: inherited cosine settings are NOT FAST calibrated.
q.xy.operations["x90_DragFast"] = DragFastPulse(
    length=int(reference.length),
    coefficients=plan["coefficients"],
    amplitude=float(reference.amplitude),
    alpha=float(reference.alpha),
    anharmonicity=float(reference.anharmonicity),
    detuning=float(reference.detuning),
    axis_angle=float(reference.axis_angle),
    digital_marker=reference.digital_marker,
)
# This only generates a configuration, not a hardware experiment.
config = machine.generate_config()
pulse_name = config["elements"][q.xy.name]["operations"]["x90_DragFast"]
for component, name in config["pulses"][pulse_name]["waveforms"].items():
    print(component, max(abs(v) for v in config["waveforms"][name]["samples"]))
```

## Modules

- `basis.py`: pure NumPy basis, derivative, Fourier transform (seconds/Hz).
- `design.py`: NumPy/SciPy heuristic and constrained spectral minimization.
- `sampled_waveforms.py`: I/Q generation, with installed QUAM sign convention.
- `quam_pulses.py`: QUAM adapter; no solver invocation during config generation.
- `example_design.py`: read-only q2 coefficient design example.
- `check_design.py`: offline numerical checks.

Existing `__init__.py`, `parameters.py`, `analysis.py`, `plotting.py` are preserved.
They are NOT new FAST-specific calibration/analysis implementations. The existing
package initializer imports QUAlibrate-related modules, so normal package imports
still need those dependencies even though the mathematical modules themselves do
not import QuTiP or QUAM. Removing that legacy dependency needs a future authorized
change to `__init__.py`. No original simulation code or notebook has been migrated.

## Hyperparameters

For a=abs(state qubit anharmonicity in Hz), use [0.95a,1.05a] and [2a,infinity),
weights [5,1] for L ([100,1] for P), N=4. There is no experimental hyperparameter
calibration. Positive/negative stored anharmonicity gives the same design bands.
For q2 a=182 MHz: [172.9,191.1] MHz, cutoff 364 MHz.
The high-frequency band is genuinely infinite: the dimensionless full positive
frequency Gram matrix is 0.5*ones+0.25*identity by Parseval, and the finite low-band
integral is subtracted. No arbitrary 1 GHz truncation is used. Very large duration
can cause cancellation; invalid positive definiteness raises an error.

## Normalization, simulation, and sign conventions

Shape coefficients satisfy sum(c)=1. Hardware I=A*sum(c*g); A is a scale, NOT the
peak value. No automatic clipping or separate Q normalization occurs. Check actual
I/Q peaks against the configured output limits before any hardware execution.
For a QuTiP pulse area theta, use coefficients c*theta/T_s in rad/s, or
c*theta/T_us in rad/us. This area is an ideal model starting point, not a calibrated
gate amplitude. The old simulation solver uses the latter dimensional coefficients;
raw numerical coefficients must not be compared without this scale conversion.

Waveforms use Q=alpha_QUAM*dI/dt/[2*pi*(anharmonicity_Hz-detuning_Hz)], then multiply
I+iQ by exp(+2*pi*i*detuning*t). The adapter applies exp(i*axis_angle).
The paper's beta and signed physical alpha are different variables; no automatic
claim of beta=1 or hardware IQ sign equivalence is made. L selects the heuristic
weight ratio, not a completed leakage/phase calibration. Phase correction and
amplitude calibration still need experiments; three-state leakage is not implemented.

Design duration T is the full pulse length in seconds. Samples t=k/fs exclude T;
the analytic waveform reaches zero at T (the last stored sample need not be zero).
This deliberately differs from installed cosine's T-dt endpoint. Do not change the
design duration during sampling. Hardware granularity/bandwidth validation is a
separate step. Test both continuous envelopes and hardware-sampled/reconstructed
waveforms in QuTiP; increasing solver resolution does not increase DAC bandwidth.

## Offline checks

From repository root in PowerShell:

```powershell
$env:PYTHONPATH = "$PWD/qualibration_graphs/superconducting"
.\.venv\Scripts\python.exe -m calibration_utils.fast_drag.check_design
.\.venv\Scripts\python.exe -m calibration_utils.fast_drag.example_design
```

No connection, execution, or state saving occurs in either command.

## Result of the local q2 32 ns check

Using the saved cosine amplitude 0.3984209909311629 unchanged gives an I peak
about 1.282585 config units (Q peak 0.079368). This is only an offline construction
check and is not a hardware-ready amplitude. Rescale using the FAST envelope peak
and the actual output limits, then calibrate X90 amplitude. Generating config does
not certify hardware voltage limits. No pulse was submitted to hardware.

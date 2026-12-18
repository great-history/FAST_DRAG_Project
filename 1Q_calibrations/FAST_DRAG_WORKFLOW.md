# FAST-DRAG 1Q workflow

The existing calibration utilities are mostly pulse-name agnostic.  FAST-DRAG
therefore uses the same acquisition and analysis code where possible and only
replaces the pulse-construction layer.

## Current reusable pieces

- `calibration_utils.fast_drag.design`: duration-dependent FAST shape solver.
- `calibration_utils.fast_drag.sampled_waveforms`: sampled I/Q generation.
- `calibration_utils.fast_drag.quam_pulses`: QUAM `DragFastPulse` adapter.
- `calibration_utils.fast_drag.pulse_factory`: installs an in-memory candidate
  operation without changing `state.json`.

## Calibration order for one duration

1. Build `x90_DragFast` with `install_fast_pulse`.
2. Run power Rabi to calibrate the I amplitude.
3. Run phase-error amplification to calibrate virtual-Z/phase correction.
4. Run bang-bang to refine amplitude.
5. Run ordinary RB with the FAST operation and record EPC.

The existing cosine nodes should not be copied wholesale: their analysis and
readout paths can be reused, while the QUA pulse operation and duration-specific
FAST design must be changed.  A FAST result is only comparable with cosine DRAG
when duration, readout, shot count, RB sequences and fitting procedure are held
fixed.

## Example setup

```python
from calibration_utils.fast_drag.pulse_factory import install_fast_pulse

pulse, plan = install_fast_pulse(
    node.machine,
    STATE_PATH,
    "q1",
    duration_ns=None,  # use q1's x90.length from state.json
    variant="L",
    operation_name="x90_DragFast",
)
```

This creates only an in-memory operation.  It does not connect, execute, or
save state.  The inherited amplitude and alpha are initial values and must be
calibrated before hardware comparison.

Set `duration_ns` to an integer such as `10` only when intentionally testing a
different duration than the selected qubit's `x90.length` in `state.json`.

## FAST Power Rabi results and storage

The node supports `operation=x90_DragFast`. Single-pulse fitting estimates the
pi amplitude, saves it as `pi_amp`, and proposes half that value for X90.
A pi peak outside the sampled factors is rejected. Multi-pulse X90 refinement
already targets X90 and is not halved. All sweep waveforms are checked against
the channel output limit before execution.

`fast_design` in the saved results contains duration-dependent design metadata
and coefficients. The saved machine snapshot includes the candidate FAST pulse.
Successful calibration records the complete `xy.operations.x90_DragFast` object
(class, coefficients, length, amplitude and DRAG parameters) for state review,
not just an amplitude change to an operation missing from the original state.
A failed run snapshot is not an accepted calibration. Historical reanalysis does
not propose state changes. The original cosine operations remain intact.

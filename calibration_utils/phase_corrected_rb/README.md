# Phase-corrected X90-envelope RB

Node: `11c_phase_corrected_randomized_benchmarking`.

Select q1/q2 explicitly. Default: 30 random sequences, 20 shots, logarithmic
positive depths through 512, seed 12345, thermal reset, raw I/Q, timeout 600 s.
`apply_phase_correction=True`; `phase_correction_rad=None` reads the saved
`qubit.extras["phase_correction_rad"][operation]`. Missing/nonfinite corrections
raise an error instead of silently using zero. Disable the correction to obtain
a matched control with the SAME decomposition and seed.

All rotations use the selected +X90 envelope. Y and negative axes use temporary
frame offsets, with half the total phase correction before/after each pulse,
exactly as in phase-error amplification. Every 180-degree operation is expanded
into two pi/2 pulses. The same playback is used for recovery. Frames reset at
shot boundaries, never between gates. Identity is one base-pulse-length idle.
This differs from original RB, which uses independent native 180-degree pulses.

The primary metric is error per Clifford (EPC). `error_per_gate` is only the
approximate EPC / mean physical pi/2 pulse count, not an isolated X90 fidelity.
The count excludes identity idles and the terminal recovery Clifford. Compare
correction on/off within this node; do not interpret a change from original RB
as solely caused by phase correction. Readout fits averaged I in raw mode;
this node does not implement bangbang's reference-normalized IQ readout.

`update_state=False` by default. Results/figures and exact applied phase and
pulse metadata are saved in each run. If enabled, only a separate summary in
`qubit.extras.phase_corrected_rb` is proposed for update; existing gate_fidelity
and pulse calibrations are untouched. Historical-data analysis never updates
state. Fit covariance does not establish full experimental confidence; repeat
with independent random seeds and inspect the decay and residuals.

Offline tests verify Clifford algebra/recovery, phase conventions, pulse count,
positive depths and QUA program construction. Hardware timing/fidelity must be
validated by the experiment. No hardware job is launched by these tests.

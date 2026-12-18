"""Validate result streams before the fetcher can mask a backend failure."""


def validate_result_handles(job, num_qubits, stream_names=("state",)):
    """Raise with backend diagnostics when an execution returned no usable data.

    IQCC CloudJob.execution_report() is currently a placeholder; the actual
    server stdout/stderr are carried in its run payload. Never include the
    whole payload, which may contain unrelated configuration information.
    """
    report = job.execution_report()
    payload = getattr(job, "_run_data", {})
    diagnostics = {"execution_report": str(report) if report is not None else ""}
    if isinstance(payload, dict):
        for key in ("stdout", "stderr"):
            diagnostics[key] = str(payload.get(key) or "")
    handles = list(job.result_handles.keys())
    expected = ["n"] + [f"{key}{i + 1}" for key in stream_names for i in range(num_qubits)]
    missing = [name for name in expected if name not in handles]
    if missing:
        detail = "\n".join(f"{key}:\n{value[-12000:]}" for key, value in diagnostics.items() if value)
        raise RuntimeError(
            f"Calibration returned no complete result streams. Missing: {missing}; "
            f"available: {handles}. No calibration result can be inferred.\n"
            + (detail or "The backend supplied no execution diagnostics. Check the QUAlibrate terminal / LOGS for the remote execution error.")
        )
    return diagnostics

import numpy as np

CASES = ["reset only", "native X90", "native Y90", "native X180",
         "X90 amp(1)", "static frame Y90", "dynamic frame X90", "dynamic frame Y90"]


def process_raw_dataset(ds, node):
    return ds.assign_coords(case_label=("case_index", CASES))


def fit_raw_data(ds, node):
    # Report observations, not fitted phases or calibration success.
    return {str(q): {label: float(ds.state.sel(qubit=q, case_index=i))
                    for i, label in enumerate(CASES)} for q in ds.qubit.values}

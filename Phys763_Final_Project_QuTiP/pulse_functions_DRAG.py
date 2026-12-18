import numpy as np
from scipy.integrate import quad
from scipy.special import erf


# ============================================================================
# Gaussian Pulse Function
# ============================================================================
def gaussian_pulse(t, sigma, *, tp=0.0, amp=1.0, flag_offset:bool=True):
    """ 
        Returns a Gaussian pulse shape, centered at tp/2 and zero outside [0, tp].
    """
    t = np.asarray(t)
    if flag_offset:
        gpulse = np.exp(-((t - tp/2) ** 2) / (2 * (sigma ** 2))) - np.exp(-(tp ** 2) / (8 * (sigma ** 2)))
        for idx, time in enumerate(t):
            if time < 0:
                gpulse[idx] = 0.0
            elif time > tp:
                gpulse[idx] = 0.0
    else:
        gpulse = np.exp(-((t - tp/2) ** 2) / (2 * (sigma ** 2)))
        for idx, time in enumerate(t):
            if time < 0:
                gpulse[idx] = 0.0
            elif time > tp:
                gpulse[idx] = 0.0
        
    return amp * gpulse

def dgaussian_pulse_dt(t, sigma, *, tp=0.0, amp=1.0):
    t = np.asarray(t)
    dgpulse = - (t - tp/2) / (sigma ** 2) * np.exp(-((t - tp/2) ** 2) / (2 * (sigma ** 2)))
    for idx, time in enumerate(t):
        if time < 0:
            dgpulse[idx] = 0.0
        elif time > tp:
            dgpulse[idx] = 0.0

    return amp * dgpulse


# ============================================================================
# Fourier Transform of the Guassian ()
# ============================================================================

# ============================================================================
# Raised Cosine Pulse Function
# ============================================================================s
def raised_cosine_pulse(t, tp, *, amp=1.0):
    t = np.asarray(t)
    rc_pulse = np.zeros_like(t)
    for idx, time in enumerate(t):
        if time < 0:
            rc_pulse[idx] = 0.0
        elif time > tp:
            rc_pulse[idx] = 0.0
        else:
            rc_pulse[idx] = 0.5 * (1 - np.cos(2 * np.pi * time / tp))
    return amp * rc_pulse

def draised_cosine_pulse_dt(t, tp, *, amp=1.0):
    t = np.asarray(t)
    drc_pulse = np.zeros_like(t)
    for idx, time in enumerate(t):
        if time < 0:
            drc_pulse[idx] = 0.0
        elif time > tp:
            drc_pulse[idx] = 0.0
        else:
            drc_pulse[idx] = (np.pi / tp) * np.sin(2 * np.pi * time / tp)
    return amp * drc_pulse


# ============================================================================
# Fourier Transform of the Raised Cosine
# ============================================================================
def raised_cosine_fourier(f, tp:float, amp=1.0):
    if not np.isfinite(tp) or tp <= 0:
        raise ValueError("tp must be positive and finite.")

    n = 1  # for the first harmonic of the raised cosine pulse
    x = np.asarray(f) * tp
    # numpy.sinc(x) = sin(pi*x)/(pi*x), including its limit at x = 0.
    result = tp * (
        np.exp(-1j * np.pi * x) * np.sinc(x)
        - 0.5 * np.exp(-1j * np.pi * (x - n)) * np.sinc(x - n)
        - 0.5 * np.exp(-1j * np.pi * (x + n)) * np.sinc(x + n)
    )
    
    return result * 0.5 * amp # don't forget the 0.5 factor for the raised cosine

def drag_raised_cosine_fourier(f, tp:float, amp:float, beta:float, alpha:float):
    pulse_fft = raised_cosine_fourier(f, tp=tp, amp=amp)
    factor = (-1j) * (2 * np.pi) * beta / alpha
    pulse_fft = factor * f * pulse_fft
    return pulse_fft


# ============================================================================
# Window Pulse Function
# ============================================================================
def rectangular_window(t, left_lim, right_lim):
    """
        Return 1 inside [left_lim, right_lim], otherwise 0, for scalar or array input.
    """
    t = np.asarray(t)
    window = ((t >= left_lim) & (t <= right_lim)).astype(int)
    return window.item() if window.ndim == 0 else window


# ============================================================================
# FAST Cosine Basis
# ============================================================================
def g_n(t, n, tp):
    time_list = np.asarray(t)
    g_n_pulse = np.zeros_like(time_list)
    for idx, time in enumerate(time_list):
        if time < 0:
            g_n_pulse[idx] = 0.0
        elif time > tp:
            g_n_pulse[idx] = 0.0
        else:
            g_n_pulse[idx] = 1 - np.cos(2*np.pi*n*time/tp)
    return g_n_pulse

def dgdt_n(t, n, tp):
    time_list = np.asarray(t)
    g_n_pulse = np.zeros_like(time_list)
    for idx, time in enumerate(time_list):
        if time < 0:
            g_n_pulse[idx] = 0.0
        elif time > tp:
            g_n_pulse[idx] = 0.0
        else:
            g_n_pulse[idx] = np.sin(2*np.pi*n*time/tp) * (2 * np.pi * n / tp)
    return g_n_pulse

def fast_pulse_cosine_basis(t, Nbasis:int, tp, coeffs):
    time_list = np.asarray(t)
    fast_pulse = np.zeros_like(time_list)
    for n in range(1,Nbasis+1):
        fast_pulse += g_n(time_list, n, tp) * coeffs[n-1]
    return fast_pulse

def drag_fast_pulse_cosine_basis(t, Nbasis:int, tp, coeffs):
    time_list = np.asarray(t)
    drag_fast_pulse = np.zeros_like(time_list)
    for n in range(1,Nbasis+1):
        drag_fast_pulse += dgdt_n(time_list, n, tp) * coeffs[n-1]
    return drag_fast_pulse


# ============================================================================
# optimize FAST in Cosine Basis
# ============================================================================
def calculate_A_matrix(Nbasis, tp, freq_intervals, weights):
    """
      Return the real symmetric FAST spectral-cost matrix A (units: us).
      A[n-1, m-1] = sum_j w_j * integral g_n(f) * conj(g_m(f)) df.
      Basis indices n, m run from 1 to N. Frequencies are in MHz; tp is in us.
      freq_intervals contains finite [f_low, f_high] pairs, one per weight.
      Weights are nonnegative and do not need to sum to one.
    """
    A = np.zeros((Nbasis, Nbasis))
    for n in range(1, Nbasis + 1):
        for m in range(n, Nbasis + 1):
            # These basis transforms share a common phase, so the product
            # is real. Discard only numerical imaginary roundoff.
            def integrand(f):
                return np.real(g_n_fourier(f, n, tp) 
                               * np.conj(g_n_fourier(f, m, tp)))

            for (f_low, f_high), w in zip(freq_intervals, weights):
                integral, _ = quad(integrand, f_low, f_high,
                                   epsabs=1e-12, epsrel=1e-8, limit=2000)
                A[n - 1, m - 1] += w * integral
            A[m - 1, n - 1] = np.conj(A[n - 1, m - 1])
    return A

def solve_fast_coefficients(pulse_params):
    """
      Return c_1, ..., c_N in rad/us, with tp * sum(c_n) = rot_angle.

      Required keys: Nbasis, tp (us), rot_angle (rad), sideband_intervals (MHz), sideband_weights.
      The coefficients include the initial amplitude; gate calibration is separate.
      the unit of the coefficients is rad/us (2 * pi * MHz).
    """
    Nb = pulse_params["Nbasis"]
    A = calculate_A_matrix(Nb, pulse_params["tp"],
                           pulse_params["sideband_intervals"], pulse_params["sideband_weights"])
    b = np.ones((Nb, 1))

    # Stationarity: (A + A.T)c - mu*b = 0; area: b.T*c = theta/tp.
    matrix = np.block([[A + A.T, -b], [b.T, np.zeros((1, 1))]])
    rhs = np.zeros(Nb + 1)
    rhs[-1] = pulse_params["rot_angle"] / pulse_params["tp"]
    return np.linalg.solve(matrix, rhs)[:Nb]


# ============================================================================
# DRAG (Derivative Removal by Adiabatic Gate) : real time
# ============================================================================
def get_drag_pulse(t, *, pulse_type, inphase_params, beta, alpha):
    factor = - beta / alpha

    tp = inphase_params["tp"]
    amp = inphase_params.get("amp", 1.0)

    if pulse_type == "gaussian":
        sigma = inphase_params["sigma"]
        drag_pulse = factor * dgaussian_pulse_dt(t, sigma, tp=tp, amp=amp)
    elif pulse_type == "raised_cosine":
        drag_pulse = factor * draised_cosine_pulse_dt(t, tp, amp=amp)
    elif pulse_type == "fast":
        Nbasis = inphase_params["Nbasis"]
        tp = inphase_params["tp"]
        coeffs = inphase_params["coeffs"]
        drag_pulse = factor * drag_fast_pulse_cosine_basis(t, Nbasis, tp, coeffs)
    else:
        raise ValueError(f"Unsupported pulse type: {pulse_type}")
    
    return drag_pulse
    

# ============================================================================
# Fourier Transform of the FAST Cosine Basis
# ============================================================================
def g_n_fourier(f, n:int, tp:float):
    """
      Return the complex Fourier transform of the n-th FAST basis function.
      g_n(t) = 1 - cos(2*pi*n*t/tp) on [0, tp], and zero elsewhere.
      Fourier convention: integral g_n(t) * exp(-2j*pi*f*t) dt.
      f: scalar or array of ordinary frequencies in MHz (cycles/us).
      n: positive integer basis index; tp: positive pulse duration in us.
      The returned transform has units of us and retains its complex phase.
    """
    if not np.isfinite(tp) or tp <= 0:
        raise ValueError("tp must be positive and finite.")

    x = np.asarray(f) * tp
    # numpy.sinc(x) = sin(pi*x)/(pi*x), including its limit at x = 0.
    result = tp * (
        np.exp(-1j * np.pi * x) * np.sinc(x)
        - 0.5 * np.exp(-1j * np.pi * (x - n)) * np.sinc(x - n)
        - 0.5 * np.exp(-1j * np.pi * (x + n)) * np.sinc(x + n)
    )
    
    return result

def dgdt_n_fourier(f, n:int, tp:float):
    x = np.asarray(f) * tp
    result = 0.5 * np.exp(-1j * np.pi * (x + n)) * np.sinc(x + n) \
            - 0.5 * np.exp(-1j * np.pi * (x - n)) * np.sinc(x - n)
    return result

def fast_pulse_fft_cosine_basis(f:np.ndarray, Nbasis:int, tp, coeffs):
    fast_pulse = np.zeros_like(f, dtype=complex)
    for n in range(1,Nbasis+1):
        fast_pulse += g_n_fourier(f, n, tp) * coeffs[n-1]
    return fast_pulse

def drag_fast_pulse_fft_cosine_basis(f:np.ndarray, *, Nbasis:int, tp, coeffs, beta:float, alpha:float):
    pulse_fft = fast_pulse_fft_cosine_basis(f, Nbasis, tp, coeffs)
    factor = (-1j) * (2 * np.pi) * beta / alpha
    pulse_fft = factor * f * pulse_fft
    return pulse_fft


# ============================================================================
# DRAG Pulse : both in-phase and quadrature components
# ============================================================================
def build_drag_pulse(qubit_params: dict, pulse_params: dict, **options):
    """Build I/Q arrays on the returned time grid; tp excludes padding.

    tp and padding use the same time unit. The total duration is tp + padding.
    """
    pulse_type = pulse_params["pulse_type"]
    
    # parameters for DRAG pulse
    beta = pulse_params["beta"]
    alpha = qubit_params["alpha"]
    drag_factor = - beta / alpha

    # get times
    tp = pulse_params["tp"]
    padding = pulse_params.get("padding", 0.0)
    tg = tp + padding
    if "delta_t" in options:
        # 用時間間隔 delta_t 來生成時間列表
        delta_t = options["delta_t"]
        if delta_t <= 0 or tp <= 0 or padding < 0:
            raise ValueError("Require delta_t > 0, tp > 0 and padding >= 0.")
        counts = np.asarray([tp, padding]) / delta_t
        if not np.allclose(counts, np.rint(counts), rtol=0, atol=1e-8):
            raise ValueError("tp and padding must be integer multiples of delta_t.")
        n_pulse, n_idle = np.rint(counts).astype(int)
        time_list = np.arange(n_pulse + n_idle + 1) * delta_t
        tp_list = time_list[:n_pulse + 1].copy()
        tp_list[-1] = tp
        padding_steps = n_idle + 1
    else:
        # 用 tp_steps 和 padding_steps 生成時間列表
        tp_list = np.linspace(0, tp, options["tp_steps"])
        padding_steps = options["padding_steps"] if padding else 1
        time_idle_list = np.linspace(tp, tg, padding_steps)
        time_list = np.concatenate([tp_list, time_idle_list[1:]])

    # build pulses (in-phase & quadrature)
    if pulse_type =="fast":
        # build fast pulse
        ## sideband frequency intervals / weights for each frequency interval / Nbasis (not n_levels !)
        if "sideband_intervals" not in options:
            raise ValueError("Sideband intervals must be provided in options for fast pulse")
        if "sideband_weights" not in options:
            raise ValueError("Sideband weights must be provided in options for fast pulse")
        if "Nbasis" not in options:
            raise ValueError("Nbasis must be provided in options for fast pulse")
        pulse_params["sideband_intervals"] = options["sideband_intervals"]
        pulse_params["sideband_weights"] = options["sideband_weights"]
        pulse_params["Nweights"] = len(pulse_params["sideband_weights"])
        Nbasis = options["Nbasis"]
        pulse_params["Nbasis"] = Nbasis
        
        ## optimize the fast pulse using sideband intervals and weights
        coeffs = solve_fast_coefficients(pulse_params)
        pulse_params["coeffs"] = coeffs

        ## build inphase & quadrature pulses for the fast pulse
        pulse_inphase_list = fast_pulse_cosine_basis(tp_list, Nbasis=Nbasis, tp=tp, coeffs=coeffs)
        pulse_quad_list = drag_factor * drag_fast_pulse_cosine_basis(tp_list, Nbasis=Nbasis, 
                                                                     tp=tp, coeffs=coeffs)
    elif pulse_type == "raised_cosine":
        # build Raised Cosine pulse
        ## analytical amplitude for the Raised Cosine pulse
        pulse_area = tp / 2
        amp_analytical = pulse_params.get("rot_angle") / pulse_area
        pulse_params["amplitude"] = amp_analytical

        ## build inphase & quadrature pulses
        pulse_inphase_list = raised_cosine_pulse(tp_list, tp=tp, amp=amp_analytical)
        pulse_quad_list = drag_factor * draised_cosine_pulse_dt(tp_list, tp=tp, amp=amp_analytical)
    elif pulse_type == "gaussian":
        # build Gaussian pulse
        ## check if sigma is provided in option
        if "sigma" not in options:
            raise ValueError("Sigma must be provided in options for Gaussian pulse")
        sigma = options["sigma"]
        pulse_params["sigma"] = sigma

        ## analytical amplitude for the Gaussian pulse
        pulse_area = - tp * np.exp(-(tp ** 2) / (8 * (sigma ** 2))) + np.sqrt(2 * np.pi) * sigma * erf(tp / (2 * np.sqrt(2) * sigma))
        amp_analytical = pulse_params.get("rot_angle") / pulse_area
        pulse_params["amplitude"] = amp_analytical
    
        ## build inphase & quadrature pulses
        pulse_inphase_list = gaussian_pulse(tp_list, sigma, tp=tp, amp=amp_analytical, flag_offset=True)
        pulse_quad_list = drag_factor * dgaussian_pulse_dt(tp_list, sigma, tp=tp, amp=amp_analytical)
    else:
        raise ValueError(f"Unknown pulse type: {pulse_params['pulse_type']}")
    
    # Match the full time grid, including the idle interval after tp.
    pulse_inphase_list = np.concatenate([pulse_inphase_list, np.zeros(padding_steps - 1)])
    pulse_quad_list = np.concatenate([pulse_quad_list, np.zeros(padding_steps - 1)])
    drag_pulses = {
        "time": time_list,
        "I": pulse_inphase_list,
        "Q": pulse_quad_list
    }
    return drag_pulses


# ============================================================================
# DRAG Pulse Spectrum : both in-phase and quadrature components
# ============================================================================
def calculate_drag_pulse_spectra(freq_list, pulse_params, qubit_params):
    """Return complex I/Q spectra (f in MHz, tp in us).

    Call build_drag_pulse first to populate amplitude or FAST coefficients.
    Supports raised_cosine and fast; take np.abs outside for plotting.
    """
    freq_list = np.asarray(freq_list)
    tp = pulse_params["tp"]
    if pulse_params["pulse_type"] == "raised_cosine":
        spectrum_I = raised_cosine_fourier(
            freq_list, tp, amp=pulse_params["amplitude"])
    elif pulse_params["pulse_type"] == "fast":
        spectrum_I = fast_pulse_fft_cosine_basis(
            freq_list, pulse_params["Nbasis"], tp, pulse_params["coeffs"])
    else:
        raise ValueError("Spectrum is implemented for raised_cosine and fast only.")

    # Fourier convention: integral Omega(t) * exp(-2j*pi*f*t) dt.
    spectrum_Q = -1j * 2 * np.pi * freq_list * pulse_params["beta"] / qubit_params["alpha"] * spectrum_I
    drag_pulse_spectrum = {"freq_list": freq_list, "I": spectrum_I, "Q": spectrum_Q, "IQ": spectrum_I - 1j * spectrum_Q}
    return drag_pulse_spectrum

"""
waveform_filters.py

Digital shaping filters for timing / spectroscopy.

Design
------
- Units handling is separated via UnitsAdapter.
- Core filter implementations work only with floats (Hz, s).
- Filters can be called in two ways:

    1) Immediate filtering:
        result = crrc2_filter(x, samp_freq="2 kHz", rise_time="10 ms")

    2) As a preconfigured filter factory:
        filt = crrc2_filter(samp_freq=2000, rise_time=0.01)
        result = filt(x)

- Result objects:
    result["params"]                -> dict of parameters (floats, SI units)
    result["stages"][i]             -> i-th stage waveform (np.ndarray)
    result["stages"][-1]            -> final stage
    result.get_filtered_waveform()  -> final stage (convenience)

Dependencies
------------
    numpy
    (optional) pint
    (optional) numba
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Protocol, Union

import numpy as np

# ----------------------------------------------------------------------
# Optional Numba
# ----------------------------------------------------------------------

HAVE_NUMBA = False
try:
    from numba import njit  # type: ignore
    print("Numba found; JIT acceleration enabled.")

    HAVE_NUMBA = True
except ImportError:  # pragma: no cover - optional dependency
    print("Numba not found; proceeding without JIT acceleration.")
    def njit(*args, **kwargs):  # type: ignore
        # Dummy decorator if numba is not installed
        def deco(f):
            return f

        return deco


# ----------------------------------------------------------------------
# Units handling (dependency-injected, completely separated)
# ----------------------------------------------------------------------

try:
    import pint  # type: ignore

    _HAVE_PINT = True
except ImportError:  # pragma: no cover - optional dependency
    pint = None  # type: ignore
    _HAVE_PINT = False


NumberLike = Union[int, float]
TimeLike = Union[int, float, str, Any]
FreqLike = Union[int, float, str, Any]


class UnitsAdapter(Protocol):
    """
    Abstract interface for unit handling.

    Implementations must convert arbitrary user inputs to *floats*:
      - Frequencies in Hz
      - Times in seconds

    The rest of the library only sees plain floats.
    """

    def to_frequency_hz(self, value: FreqLike) -> float:
        ...

    def to_time_s(self, value: TimeLike) -> float:
        ...


class SIUnitsAdapter:
    """
    Minimal adapter assuming SI floats.

    - float/int => used as-is (Hz or s)
    - str       => parsed via float(value); no units allowed.

    This is the fallback if pint is not available.
    """

    def to_frequency_hz(self, value: FreqLike) -> float:
        if isinstance(value, str):
            return float(value)
        return float(value)

    def to_time_s(self, value: TimeLike) -> float:
        if isinstance(value, str):
            return float(value)
        return float(value)


if _HAVE_PINT:

    class PintUnitsAdapter:
        """
        Units adapter using pint.

        Allows:
            - "2 kHz"
            - "10 ms"
            - pint.Quantity
            - floats (SI)
        """

        def __init__(self, ureg: Optional["pint.UnitRegistry"] = None) -> None:  # type: ignore[name-defined]
            self.ureg = ureg or pint.UnitRegistry()  # type: ignore[arg-type]

        def to_frequency_hz(self, value: FreqLike) -> float:
            if isinstance(value, str):
                q = self.ureg.Quantity(value)
                return q.to(self.ureg.hertz).magnitude
            if isinstance(value, self.ureg.Quantity):
                return value.to(self.ureg.hertz).magnitude
            return float(value)

        def to_time_s(self, value: TimeLike) -> float:
            if isinstance(value, str):
                q = self.ureg.Quantity(value)
                return q.to(self.ureg.second).magnitude
            if isinstance(value, self.ureg.Quantity):
                return value.to(self.ureg.second).magnitude
            return float(value)


def get_default_units_adapter() -> UnitsAdapter:
    """
    Default units adapter:
        - PintUnitsAdapter if pint is installed
        - SIUnitsAdapter otherwise
    """
    if _HAVE_PINT:
        return PintUnitsAdapter()  # type: ignore[return-value]
    return SIUnitsAdapter()


# ----------------------------------------------------------------------
# Result object (dict-like, with convenience methods)
# ----------------------------------------------------------------------

@dataclass
class FilterResult:
    stages: List[np.ndarray]
    params: Dict[str, Any]

    def __getitem__(self, key: str) -> Any:
        if key == "stages":
            return self.stages
        if key == "params":
            return self.params
        raise KeyError(f"Unknown key {key!r}; valid keys are 'stages' and 'params'")

    def get_filtered_waveform(self) -> np.ndarray:
        """Return the last stage (final shaped waveform)."""
        return self.stages[-1]


# Type alias for a filter implementation taking x and returning FilterResult
FilterImpl = Callable[[np.ndarray], FilterResult]


# ----------------------------------------------------------------------
# 1) CR–RC² Filter (single-τ, core implementation with Numba loop)
# from https://inspirehep.net/files/b3953dda9b8dff1e5fa260e274279ec1
# ----------------------------------------------------------------------

@njit(cache=True, fastmath=True)
def _crrc2_inner_loop(x: np.ndarray, alpha: float, beta_RC: float, beta_CR: float):
    """
    Numba-accelerated inner loop for CR–RC².

    Parameters
    ----------
    x : 1D float64 array
    alpha, beta_RC, beta_CR : floats

    Returns
    -------
    (y1, y2, y3) : three 1D float64 arrays
    """
    N = x.shape[0]
    y1 = np.empty(N, dtype=np.float64)
    y2 = np.empty(N, dtype=np.float64)
    y3 = np.empty(N, dtype=np.float64)

    a = alpha
    b_rc = beta_RC
    b_cr = beta_CR

    x0 = x[0]
    y1[0] = x0
    y2[0] = 0.0
    y3[0] = 0.0
    

    a = alpha
    b_rc = beta_RC
    b_cr = beta_CR

    for n in range(1, N):
        y1m1 = y1[n - 1]
        xn = x[n]
        y1n = a * y1m1 + b_rc * xn
        y1[n] = y1n

        dy1 = y1n - y1m1
        y2m1 = y2[n - 1]
        y2n = a * y2m1 + b_cr * dy1
        y2[n] = y2n

        dy2 = y2n - y2m1
        y3[n] = a * y3[n - 1] + b_cr * dy2

    return y1, y2, y3


def _crrc2_core(
    x: np.ndarray,
    fs_hz: float,
    rise_time_s: float,
    m: float = 1.0,
) -> FilterResult:
    """
    Core CR–RC² implementation (no units, floats only).
    Uses Numba-accelerated inner loop if numba is available.
    """
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 1:
        raise ValueError("x must be a 1D array")

    Ts = 1.0 / fs_hz  # [s]
    tau = m * rise_time_s  # [s]

    Ts_over_tau = Ts / tau
    tau_over_Ts = tau / Ts

    alpha = float(np.exp(-Ts_over_tau))
    beta_RC = 1.0 - alpha
    beta_CR = (1.0 - alpha) * tau_over_Ts

    y1, y2, y3 = _crrc2_inner_loop(x, alpha, beta_RC, beta_CR)

    params = {
        "samp_freq_hz": fs_hz,
        "Ts_s": Ts,
        "rise_time_s": rise_time_s,
        "tau_s": tau,
        "m": m,
        "alpha": alpha,
        "beta_RC": beta_RC,
        "beta_CR": beta_CR,
        "tau_over_Ts": tau_over_Ts,
    }
    stages = [y1, y2, y3]
    return FilterResult(stages=stages, params=params)


def crrc2_filter(
    x: Optional[np.ndarray] = None,
    *,
    samp_freq: FreqLike,
    rise_time: TimeLike,
    m: float = 1.0,
    units: Optional[UnitsAdapter] = None,
) -> Union[FilterResult, FilterImpl]:
    """
    User-facing CR–RC² filter.

    Usage
    -----
    1) Immediate filtering:
        result = crrc2_filter(x, samp_freq="2 kHz", rise_time="10 ms")

    2) Preconfigured filter (for later use / triggering):
        filt = crrc2_filter(samp_freq=2000, rise_time=0.01)
        result = filt(x)

    Returns
    -------
    - If x is not None: FilterResult
    - If x is None:     Callable[[np.ndarray], FilterResult]
    """
    units = units or get_default_units_adapter()
    fs_hz = units.to_frequency_hz(samp_freq)
    rt_s = units.to_time_s(rise_time)

    def impl(data: np.ndarray) -> FilterResult:
        return _crrc2_core(data, fs_hz=fs_hz, rise_time_s=rt_s, m=m)

    if x is None:
        return impl
    return impl(np.asarray(x, dtype=np.float64))


# ----------------------------------------------------------------------
# 2) Triangular filter
# implemented by chatGPT given input from CAEN manual explaining triangular shaping
# ----------------------------------------------------------------------

def _triangular_core(
    x: np.ndarray,
    fs_hz: float,
    rise_time_s: float,
    normalize: bool = True,
) -> FilterResult:
    """
    Symmetric triangular shaping using cumulative sums, float-only core.
    (Already highly optimized via NumPy; loops are minimal.)
    """
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 1:
        raise ValueError("x must be a 1D array")

    Ts = 1.0 / fs_hz
    L = max(1, int(round(rise_time_s / Ts)))

    N = x.size
    # cumulative sum with S[0] = 0
    S = np.empty(N + 1, dtype=np.float64)
    S[0] = 0.0
    np.cumsum(x, out=S[1:])

    y = np.zeros(N, dtype=np.float64)
    if 2 * L <= N:
        # corresponds to n indices from 2L-1 to N-1
        part = S[2 * L:] - 2.0 * S[L:-L] + S[:-2 * L]
        if normalize:
            part /= float(L)
        y[2 * L - 1 :] = part

    params = {
        "samp_freq_hz": fs_hz,
        "Ts_s": Ts,
        "rise_time_s": rise_time_s,
        "L": L,
        "normalized": normalize,
    }
    stages = [y]
    return FilterResult(stages=stages, params=params)


def triangular_filter(
    x: Optional[np.ndarray] = None,
    *,
    samp_freq: FreqLike,
    rise_time: TimeLike,
    normalize: bool = True,
    units: Optional[UnitsAdapter] = None,
) -> Union[FilterResult, FilterImpl]:
    """
    Triangular shaper (moving-slope) using cumulative sums.

    Same calling convention as crrc2_filter.
    """
    units = units or get_default_units_adapter()
    fs_hz = units.to_frequency_hz(samp_freq)
    rt_s = units.to_time_s(rise_time)

    def impl(data: np.ndarray) -> FilterResult:
        return _triangular_core(data, fs_hz=fs_hz, rise_time_s=rt_s, normalize=normalize)

    if x is None:
        return impl
    return impl(np.asarray(x, dtype=np.float64))


# ----------------------------------------------------------------------
# 3) Trapezoidal filter (Jordanov–Knoll)
# from https://s3.us-west-1.amazonaws.com/download.xia.com/documents/publications/2004-tan-fast-filter-gamma-spec-scintillators.pdf
# and references therein
# ----------------------------------------------------------------------


@njit(cache=True, fastmath=True)
def _trapezoid_knoll_inner(
    x: np.ndarray,
    k: int,
    l: int,
    M: float,
):
    """
    Numba-accelerated inner loop for trapezoidal shaper.
    """
    N = x.shape[0]
    d = np.zeros(N, dtype=np.float64)
    p = np.zeros(N, dtype=np.float64)
    r = np.zeros(N, dtype=np.float64)
    s = np.zeros(N, dtype=np.float64)

    k_local = k
    l_local = l
    M_local = M

    for n in range(N):
        x0 = x[0]
        xn = x[n]
        xk = x[n - k_local] if n >= k_local else x0
        xl = x[n - l_local] if n >= l_local else x0
        xkl = x[n - k_local - l_local] if n >= k_local + l_local else x0

        dn = xn - xk - xl + xkl
        d[n] = dn

        if n > 0:
            pn = p[n - 1] + dn
        else:
            pn = dn
        p[n] = pn

        rn = pn + M_local * dn
        r[n] = rn

        if n > 0:
            sn = s[n - 1] + rn
        else:
            sn = rn
        s[n] = sn

    return d, p, r, s


def _trapezoid_knoll_core(
    x: np.ndarray,
    fs_hz: float,
    rise_time_s: float,
    flat_top_s: float = 0.0,
    tau_s: Optional[float] = None,
) -> FilterResult:
    """
    Jordanov–Knoll trapezoidal shaper core (float-only).
    """
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 1:
        raise ValueError("x must be a 1D array")

    Ts = 1.0 / fs_hz

    total_s = rise_time_s + flat_top_s
    k = int(round(rise_time_s / Ts))
    l = int(round(total_s / Ts))

    if k <= 0:
        k = 1
    if l <= 0:
        l = k

    if tau_s is None:
        M = 0.0
    else:
        ratio = tau_s / Ts
        M = ratio - 0.5

    d, p, r, s = _trapezoid_knoll_inner(x, k, l, M)

    params = {
        "samp_freq_hz": fs_hz,
        "Ts_s": Ts,
        "rise_time_s": rise_time_s,
        "flat_top_s": flat_top_s,
        "tau_s": tau_s,
        "k": k,
        "l": l,
        "M": M,
    }
    stages = [d, p, r, s]
    return FilterResult(stages=stages, params=params)


def trapezoid_knoll_filter(
    x: Optional[np.ndarray] = None,
    *,
    samp_freq: FreqLike,
    rise_time: TimeLike,
    flat_top: TimeLike = 0.0,
    tau: Optional[TimeLike] = None,
    units: Optional[UnitsAdapter] = None,
) -> Union[FilterResult, FilterImpl]:
    """
    Jordanov–Knoll trapezoidal shaper.

    Same dual interface as other filters.
    """
    units = units or get_default_units_adapter()
    fs_hz = units.to_frequency_hz(samp_freq)
    rise_s = units.to_time_s(rise_time)
    flat_s = units.to_time_s(flat_top) if flat_top is not None else 0.0
    tau_s: Optional[float] = None
    if tau is not None:
        tau_s = units.to_time_s(tau)

    def impl(data: np.ndarray) -> FilterResult:
        return _trapezoid_knoll_core(
            data,
            fs_hz=fs_hz,
            rise_time_s=rise_s,
            flat_top_s=flat_s,
            tau_s=tau_s,
        )

    if x is None:
        return impl
    return impl(np.asarray(x, dtype=np.float64))



__all__: List[str] = [
    "UnitsAdapter",
    "SIUnitsAdapter",
    "get_default_units_adapter",
    "FilterResult",
    "crrc2_filter",
    "triangular_filter",
    "trapezoid_knoll_filter",
]

if _HAVE_PINT:
    __all__.append("PintUnitsAdapter")



# ----------------------------------------------------------------------
# 4) Baseline RMS estimators (MAD and P²)
# ----------------------------------------------------------------------

@njit(cache=True, fastmath=True)
def _mad_first_diff_segment(dseg: np.ndarray) -> float:
    """
    Numba-accelerated MAD estimator on a first-difference segment.
    Returns sigma_d (the std of the first difference).
    """
    N = dseg.shape[0]
    if N <= 2:
        return 0.0

    # compute |d|
    absd = np.empty(N, dtype=np.float64)
    for i in range(N):
        v = dseg[i]
        if v < 0.0:
            v = -v
        absd[i] = v

    # median(|d|)
    absd_sorted = np.sort(absd)
    if N % 2 == 1:
        m = absd_sorted[N // 2]
    else:
        m = 0.5 * (absd_sorted[N // 2 - 1] + absd_sorted[N // 2])

    return 1.4826 * m  # MAD → sigma_d


# ----------------------------------------------------------------------
# P² median core (Numba-compatible) and RMS computation
# ----------------------------------------------------------------------

@njit(cache=True, fastmath=True)
def _p2_update(q: np.ndarray, n: np.ndarray, np_des: np.ndarray,
               dn: np.ndarray, x: float):
    """
    Single P² median update step for new sample x = |d[n]|.
    """
    # Step 1: classification
    if x < q[0]:
        q[0] = x
        k = 0
    elif x < q[1]:
        k = 0
    elif x < q[2]:
        k = 1
    elif x < q[3]:
        k = 2
    elif x <= q[4]:
        k = 3
    else:
        q[4] = x
        k = 3

    # Step 2: increment positions
    for i in range(k + 1, 5):
        n[i] += 1
    for i in range(5):
        np_des[i] += dn[i]

    # Step 3: adjust internal markers 1..3
    for i in range(1, 4):
        d = np_des[i] - n[i]
        if (d >= 1.0 and (n[i + 1] - n[i]) > 1) or \
           (d <= -1.0 and (n[i] - n[i - 1]) > 1):

            ds = 1 if d > 0.0 else -1

            # Parabolic estimate
            n_im1 = n[i - 1]
            n_i = n[i]
            n_ip1 = n[i + 1]

            denom = float(n_ip1 - n_im1)
            if denom == 0.0:
                continue

            q_im1 = q[i - 1]
            q_i = q[i]
            q_ip1 = q[i + 1]

            term1_d = float(n_ip1 - n_i)
            term2_d = float(n_i - n_im1)
            if term1_d == 0.0 or term2_d == 0.0:
                continue

            qip = q_i + ds / denom * (
                (n_i - n_im1 + ds) * (q_ip1 - q_i) / term1_d +
                (n_ip1 - n_i - ds) * (q_i - q_im1) / term2_d
            )

            # guardrails: fallback to linear
            if qip <= q_im1 or qip >= q_ip1:
                idx = i + ds
                num = q[idx] - q_i
                den = float(n[idx] - n_i)
                if den != 0.0:
                    qip = q_i + ds * (num / den)
                else:
                    qip = q_i

            q[i] = qip
            n[i] += ds


@njit(cache=True, fastmath=True)
def _baseline_rms_p2_core(y: np.ndarray) -> np.ndarray:
    """
    Numba-accelerated streaming P² median–MAD RMS estimator.

    sigma_x = 1.4826 * median(|d|) / sqrt(2)
    """
    N = y.size
    rms = np.zeros(N, dtype=np.float64)
    if N == 0:
        return rms

    rms[0] = 0.0
    prev = y[0]

    # P² data
    q = np.zeros(5, dtype=np.float64)
    n = np.zeros(5, dtype=np.int64)
    np_des = np.zeros(5, dtype=np.float64)
    dn = np.array([0.0, 0.5, 1.0, 0.5, 0.0], dtype=np.float64)

    buf = np.zeros(5, dtype=np.float64)
    count = 0
    initialized = False

    sqrt2 = np.sqrt(2.0)

    for i in range(1, N):
        # |d|
        dval = y[i] - prev
        if dval < 0.0:
            dval = -dval
        prev = y[i]

        # Not enough samples yet → fill buffer and compute median directly
        if not initialized:
            buf[count] = dval
            count += 1

            if count < 5:
                # direct median over 1,2,3,4 samples
                tmp = np.empty(count, dtype=np.float64)
                for k in range(count):
                    tmp[k] = buf[k]
                tmp_sorted = np.sort(tmp)
                if count % 2 == 1:
                    m = tmp_sorted[count // 2]
                else:
                    m = 0.5 * (tmp_sorted[count // 2 - 1] + tmp_sorted[count // 2])
                sigma_d = 1.4826 * m
                rms[i] = sigma_d / sqrt2
                continue

            # count == 5 → initialize P² markers
            tmp = np.empty(5, dtype=np.float64)
            for k in range(5):
                tmp[k] = buf[k]
            tmp_sorted = np.sort(tmp)

            for k in range(5):
                q[k] = tmp_sorted[k]
                n[k] = k + 1
                np_des[k] = k + 1

            m = q[2]
            sigma_d = 1.4826 * m
            rms[i] = sigma_d / sqrt2
            initialized = True
            continue

        # Fully initialized → apply P² update
        _p2_update(q, n, np_des, dn, dval)
        m = q[2]
        sigma_d = 1.4826 * m
        rms[i] = sigma_d / sqrt2

    return rms


# ----------------------------------------------------------------------
# 4a) RMS Estimator – Solid MAD sliding-window (sparse sampling)
# ----------------------------------------------------------------------

def baseline_rms_mad(
    x: Union[np.ndarray, FilterResult, None] = None,
    *,
    time: TimeLike,
    samp_freq: Optional[FreqLike] = None,
    units: Optional[UnitsAdapter] = None,
    step: Optional[TimeLike] = "200 ms",
) -> Union[Dict[str, np.ndarray],
           Callable[[Union[np.ndarray, FilterResult]], Dict[str, np.ndarray]]]:
    """
    Running baseline RMS estimator using sparse-window MAD.

    Returns
    -------
    dict with one key:
        "rms" : array of same length as waveform
    """
    units = units or get_default_units_adapter()

    def impl(data: Union[np.ndarray, FilterResult]) -> Dict[str, np.ndarray]:
        # extract waveform and sampling freq
        if isinstance(data, FilterResult):
            y = data.get_filtered_waveform()
            fs_hz = data["params"]["samp_freq_hz"]
        else:
            y = np.asarray(data, dtype=np.float64)
            if samp_freq is None:
                raise ValueError("samp_freq must be provided for ndarray input")
            fs_hz = units.to_frequency_hz(samp_freq)

        N = y.size
        if N == 0:
            return {"rms": np.zeros_like(y)}

        # window & step sizes
        win_s = units.to_time_s(time)
        win_n = max(4, int(round(fs_hz * win_s)))

        step_s = units.to_time_s(step)
        step_n = max(1, int(round(fs_hz * step_s)))

        half = win_n // 2

        d = np.diff(y)
        Nd = d.size

        # anchor points
        anchor_idx = np.arange(0, N, step_n)
        anchor_val = np.zeros(anchor_idx.size, dtype=np.float64)

        for j in range(anchor_idx.size):
            i = anchor_idx[j]
            start = i - half
            if start < 0:
                start = 0
            stop = i + half
            if stop > Nd:
                stop = Nd

            sigma_d = _mad_first_diff_segment(d[start:stop])
            anchor_val[j] = sigma_d / np.sqrt(2.0)

        # interpolate to all samples
        rms = np.interp(
            np.arange(N, dtype=np.float64),
            anchor_idx.astype(np.float64),
            anchor_val,
            left=anchor_val[0],
            right=anchor_val[-1],
        )

        return {"rms": rms}

    if x is None:
        return impl
    return impl(x)


# ----------------------------------------------------------------------
# 4b) RMS Estimator – Streaming P² (fully online)
# ----------------------------------------------------------------------

def baseline_rms_p2(
    x: Union[np.ndarray, FilterResult, None] = None,
    *,
    samp_freq: Optional[FreqLike] = None,
    units: Optional[UnitsAdapter] = None,
) -> Union[Dict[str, np.ndarray],
           Callable[[Union[np.ndarray, FilterResult]], Dict[str, np.ndarray]]]:
    """
    Streaming baseline RMS estimator using P² median–MAD.

    Returns
    -------
    dict with one key:
        "rms" : array of same length as waveform
    """
    units = units or get_default_units_adapter()

    def impl(data: Union[np.ndarray, FilterResult]) -> Dict[str, np.ndarray]:
        if isinstance(data, FilterResult):
            y = data.get_filtered_waveform()
        else:
            y = np.asarray(data, dtype=np.float64)
            if samp_freq is None:
                raise ValueError("samp_freq must be provided for ndarray input")
            # fs_hz unused but kept for API symmetry

        y = np.asarray(y, dtype=np.float64)
        rms = _baseline_rms_p2_core(y)

        return {"rms": rms}

    if x is None:
        return impl
    return impl(x)


__all__.extend([
    "baseline_rms_mad",
    "baseline_rms_p2",
])

# ----------------------------------------------------------------------
# 4c) RMS Estimator – Streaming t-Digest median–MAD
# ----------------------------------------------------------------------

try:
    from tdigest import TDigest  # type: ignore
    _HAVE_TDIGEST = True
except ImportError:  # pragma: no cover - optional dependency
    TDigest = None  # type: ignore
    _HAVE_TDIGEST = False


def baseline_rms_tdigest(
    x: Union[np.ndarray, FilterResult, None] = None,
    *,
    samp_freq: Optional[FreqLike] = None,
    units: Optional[UnitsAdapter] = None,
) -> Union[Dict[str, np.ndarray],
           Callable[[Union[np.ndarray, FilterResult]], Dict[str, np.ndarray]]]:
    """
    Streaming baseline RMS estimator using a t-Digest quantile tracker.

    Converts median(|d|) into RMS via:
        sigma_x = 1.4826 * median(|d|) / sqrt(2)

    Notes
    -----
    - Requires `tdigest` package.
    - Fully streaming, no finite window required.
    - More accurate than P² for non-Gaussian / long-tail noise.
    """
    if not _HAVE_TDIGEST:
        raise ImportError(
            "t-Digest not available. Install it via `pip install tdigest`."
        )

    units = units or get_default_units_adapter()

    def impl(data: Union[np.ndarray, FilterResult]) -> Dict[str, np.ndarray]:
        # Extract waveform
        if isinstance(data, FilterResult):
            y = data.get_filtered_waveform()
        else:
            y = np.asarray(data, dtype=np.float64)
            if samp_freq is None:
                raise ValueError("samp_freq must be provided for ndarray input")
            # fs unused for t-digest (kept for API symmetry)

        y = np.asarray(y, dtype=np.float64)
        N = y.size

        if N == 0:
            return {"rms": np.zeros_like(y)}

        # t-Digest instance
        td = TDigest()

        rms = np.zeros(N, dtype=np.float64)
        prev = y[0]
        rms[0] = 0.0

        sqrt2 = np.sqrt(2.0)

        for i in range(1, N):
            # |d| = |y[n] - y[n-1]|
            dval = y[i] - prev
            prev = y[i]
            if dval < 0.0:
                dval = -dval

            td.update(float(dval))

            # median(|d|)
            m = td.percentile(50)
            # MAD→RMS
            sigma_d = 1.4826 * m
            rms[i] = sigma_d / sqrt2

        return {"rms": rms}

    if x is None:
        return impl
    return impl(x)

__all__.append("baseline_rms_tdigest")


# ----------------------------------------------------------------------
# 5) Triggering on filtered waveforms using a running RMS
# ----------------------------------------------------------------------

from dataclasses import dataclass

@dataclass
class TriggerResult:
    positions: np.ndarray           # trigger sample index
    thr_to_zc_time: np.ndarray      # time difference [s]
    params: Dict[str, Any]          # everything else (thresholds, etc.)


def trigger(
    x: Union[np.ndarray, FilterResult],
    *,
    threshold_rms: float,
    filter: FilterImpl,
    running_rms_estimate: Callable[[Union[np.ndarray, FilterResult]], Dict[str, np.ndarray]],
    direction: str = "pos2neg",    # "pos2neg" or "neg2pos"
    arm_counts: int = 1,           # must exceed threshold for this many samples
    hold_off: TimeLike = "0 ms",
    units: Optional[UnitsAdapter] = None,
) -> TriggerResult:
    """
    Trigger on filtered waveform w/ running RMS.

    Parameters
    ----------
    x : ndarray or FilterResult
        Raw waveform OR already-filtered result.
    threshold_rms : float
        Multiplier N ⇒ trigger if filtered > N * running RMS.
    filter : FilterImpl
        Preconfigured filter, e.g., crrc2_filter(...).
    running_rms_estimate : Callable
        RMS estimator, e.g., baseline_rms_p2() or baseline_rms_mad(...).
    direction : {"pos2neg", "neg2pos"}
        Sign of zero crossing to mark trigger time.
    arm_counts : int
        Require this many consecutive over-threshold samples before arming trigger.
    hold_off : time interval w/ units
        Disabled region after a trigger.
    """

    # --- resolve units
    units = units or get_default_units_adapter()

    # --- ensure waveform + filter result objects
    if isinstance(x, FilterResult):
        filt_res = x
    else:
        filt_res = filter(np.asarray(x, dtype=np.float64))

    y = filt_res.get_filtered_waveform()
    fs = float(filt_res["params"]["samp_freq_hz"])
    Ts = 1.0 / fs
    N = y.size

    # --- running RMS
    rms_dict = running_rms_estimate(filt_res)
    rms = np.asarray(rms_dict["rms"], dtype=np.float64)
    thr = threshold_rms * rms

    # --- direction selector
    # detect sign change on y: positive->negative or negative->positive
    if direction == "pos2neg":
        def zero_cross(i):
            return y[i - 1] > 0.0 and y[i] <= 0.0
    elif direction == "neg2pos":
        def zero_cross(i):
            return y[i - 1] < 0.0 and y[i] >= 0.0
    else:
        raise ValueError("direction must be 'pos2neg' or 'neg2pos'")

    # --- hold-off in samples
    hold_s = units.to_time_s(hold_off)
    hold_n = max(0, int(round(fs * hold_s)))

    trig_positions = []
    thr_to_zc = []

    # --- state machine
    armed = False
    over_count = 0
    idx = 1  # start from 1 to allow zero-cross check
    last_trigger_idx = -np.inf

    while idx < N:
        # --- if in hold-off
        if idx < last_trigger_idx + hold_n:
            idx += 1
            continue

        # --- if not armed: watch threshold
        if not armed:
            if y[idx] > thr[idx]:
                over_count += 1
                if over_count >= arm_counts:
                    armed = True
                    arm_idx = idx
            else:
                over_count = 0

        else:
            # --- armed -> wait for zero crossing
            if zero_cross(idx):
                trig_positions.append(idx)
                # time from threshold cross (arm) to zero crossing
                thr_to_zc.append((idx - arm_idx) * Ts)
                last_trigger_idx = idx
                armed = False
                over_count = 0

        idx += 1

    return TriggerResult(
        positions=np.asarray(trig_positions, dtype=np.int64),
        thr_to_zc_time=np.asarray(thr_to_zc, dtype=np.float64),
        params={
            "threshold_rms": threshold_rms,
            "direction": direction,
            "arm_counts": arm_counts,
            "hold_off_s": hold_s,
            "fs_hz": fs,
        },
    )
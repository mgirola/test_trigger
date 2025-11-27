# analysis_tools.py
# ================================================================
# Event-level analysis utilities for triggered CUPID waveforms
# with Numba-accelerated cores, mmap-friendly I/O, and extensible
# feature computation (amplitude, baseline, OF, PCA, etc.).
# ================================================================

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import (
    Tuple,
    Dict,
    Any,
    List,
    Optional,
    Callable,
    Sequence,
    Protocol,
)

import numpy as np
import h5py
import plotly.graph_objects as go

from plotly_config import style_plot, save_plotly_figure
from triggering_tools import (
    load_trigger_list,
    load_waveform_slice,
    to_seconds,
)

# ------------------------------------------------------------------
# Optional Numba
# ------------------------------------------------------------------
HAVE_NUMBA = False
try:
    from numba import njit  # type: ignore

    HAVE_NUMBA = True
except ImportError:  # pragma: no cover
    def njit(*args, **kwargs):  # type: ignore
        def deco(f):
            return f
        return deco


# ================================================================
# Numba / vectorized cores
# ================================================================

@njit(cache=True, fastmath=True)
def _baseline_stats_core(yb: np.ndarray, Ts: float) -> Tuple[float, float, float]:
    """
    Compute baseline mean, RMS and slope on a baseline segment yb.

    yb : baseline samples [mV]
    Ts : sampling interval [s]

    Slope is computed via closed-form linear regression:
        y = a * t + b,  t = n * Ts, n = 0..N-1
    """
    N = yb.size
    if N == 0:
        return np.nan, np.nan, np.nan

    # Mean
    mean = 0.0
    for i in range(N):
        mean += yb[i]
    mean /= N

    # RMS (std)
    var = 0.0
    for i in range(N):
        diff = yb[i] - mean
        var += diff * diff
    var /= N
    rms = np.sqrt(var)

    # Slope
    if N < 2:
        return mean, rms, np.nan

    # Time samples: t_i = Ts * i
    # sx  = sum t_i
    # sxx = sum t_i^2
    # sxy = sum t_i * y_i
    # We can use closed forms for sx and sxx.
    sx = Ts * (N * (N - 1) / 2.0)
    sxx = (Ts * Ts) * (N * (N - 1) * (2.0 * N - 1.0) / 6.0)

    sy = 0.0
    sxy = 0.0
    for i in range(N):
        ti = Ts * i
        yi = yb[i]
        sy += yi
        sxy += ti * yi

    denom = (N * sxx - sx * sx)
    if denom == 0.0:
        slope = 0.0
    else:
        slope = (N * sxy - sx * sy) / denom

    return mean, rms, slope


@njit(cache=True, fastmath=True)
def _amplitude_core(y: np.ndarray) -> float:
    """Amplitude = max - min (Numba-accelerated)."""
    if y.size == 0:
        return 0.0
    ymin = y[0]
    ymax = y[0]
    for i in range(1, y.size):
        v = y[i]
        if v < ymin:
            ymin = v
        elif v > ymax:
            ymax = v
    return ymax - ymin


# ================================================================
# Public low-level helpers (Numba wrappers)
# ================================================================
def compute_amplitude(y: np.ndarray) -> float:
    """Amplitude = max - min [mV]."""
    y = np.asarray(y, dtype=np.float64)
    return float(_amplitude_core(y))


def compute_baseline_stats(
    t: np.ndarray,
    y: np.ndarray,
    fs: float,
    trigger_pos: int,
    s0: int,
    pre_time: str,
    baseline_fraction: float = 0.5,
) -> Dict[str, float]:
    """
    Compute baseline stats using a fraction of the pre-trigger region.

    Baseline region is defined as the first `baseline_fraction` of the
    interval [trigger - pre_time, trigger].

    Returns dict with keys: "BaselineMean", "BaselineRMS", "BaselineSlope".
    """
    if t.size == 0 or y.size == 0:
        return {
            "BaselineMean": np.nan,
            "BaselineRMS": np.nan,
            "BaselineSlope": np.nan,
        }

    pre_s = to_seconds(pre_time)
    trigger_t = float(trigger_pos) / float(fs)
    pre_start_t = trigger_t - pre_s
    pre_end_t = trigger_t

    # mask for pre-trigger region intersected with available window
    mask = (t >= pre_start_t) & (t < pre_end_t)
    idx_all = np.nonzero(mask)[0]
    N = idx_all.size

    if N <= 1:
        return {
            "BaselineMean": np.nan,
            "BaselineRMS": np.nan,
            "BaselineSlope": np.nan,
        }

    use_n = max(2, int(N * baseline_fraction))
    idx_sel = idx_all[:use_n]

    yb = y[idx_sel].astype(np.float64, copy=False)

    Ts = 1.0 / fs
    mean, rms, slope = _baseline_stats_core(yb, Ts)

    return {
        "BaselineMean": float(mean),
        "BaselineRMS": float(rms),
        "BaselineSlope": float(slope),
    }


def count_triggers_in_window(
    all_positions: np.ndarray,
    s0: int,
    s1: int,
) -> int:
    """
    Count how many trigger sample positions fall inside [s0, s1].

    Uses np.searchsorted for O(log N) lookup assuming all_positions is sorted.
    """
    pos = np.asarray(all_positions, dtype=np.int64)
    left = np.searchsorted(pos, s0, side="left")
    right = np.searchsorted(pos, s1, side="right")
    return int(right - left)


# ================================================================
# Waveform access abstraction (serial, mmap-friendly)
# ================================================================
class WaveformSource(Protocol):
    """
    Abstract interface for accessing waveform windows.

    This lets you plug:
      - a memmapped binary reader, or
      - an existing 'load_waveform_slice' implementation.
    """

    fs: float  # sampling frequency [Hz]

    def get_window(
        self,
        trigger_pos: int,
        pre_s: float,
        post_s: float,
    ) -> Tuple[np.ndarray, np.ndarray, int, int]:
        """
        Return (t, y, s0, s1):
            t   : time axis [s]
            y   : waveform [mV]
            s0  : global starting sample index
            s1  : global ending sample index (inclusive)
        """
        ...


class MemmapWaveformSource:
    """
    Memory-mapped waveform source for CUPID .bin files with 12-byte header and 4-byte uint32 samples.
    Ignores dtype/scale/offset arguments; always decodes CUPID 24-bit ADC format.
    """

    def __init__(self, bin_path: str, fs: float, dtype: np.dtype = None, scale: float = 1.0, offset: float = 0.0):
        self.bin_path = bin_path
        self.fs = float(fs)
        # mmap as uint8 to allow manual decoding
        self._mm = np.memmap(bin_path, dtype=np.uint8, mode="r")
        # skip 12-byte header, sample size 4 bytes
        self._data_offset = 12
        self._sample_bytes = 4
        filesize = self._mm.size
        self._n_samples = (filesize - self._data_offset) // self._sample_bytes

    def get_window(self, trigger_pos, pre_s, post_s):
        pre_samples = int(pre_s * self.fs)
        post_samples = int(post_s * self.fs)
        s0 = max(0, int(trigger_pos) - pre_samples)
        s1 = min(self._n_samples - 1, int(trigger_pos) + post_samples)
        length = s1 - s0 + 1
        if length <= 0:
            return np.empty(0), np.empty(0), s0, s1

        byte_start = self._data_offset + s0 * self._sample_bytes
        byte_end = byte_start + length * self._sample_bytes
        raw_bytes = self._mm[byte_start:byte_end]
        data = np.frombuffer(raw_bytes, dtype="<u4")

        # decode 24-bit ADC
        ADC_raw = (data >> 8) & 0xFFFFFF
        ADC_centered = ADC_raw.astype(np.int32) - 0x800000
        # convert to volts then mV using fullscale from header
        # read header
        hdr = np.frombuffer(self._mm[:12], dtype="<u4")
        # struct: magic(uint32), fs(float32), fullscale(float32); need fullscale
        # parse floats
        import struct
        _, _, fullscale = struct.unpack("<Iff", self._mm[:12])
        y = fullscale * ADC_centered / 0x800000 * 1000.0

        t = (s0 + np.arange(length)) / self.fs
        return t.astype(np.float64), y.astype(np.float64), s0, s1


class SliceWaveformSource:
    """
    Waveform source that delegates to 'load_waveform_slice' for each window.

    This keeps backward compatibility and is the place where you can later
    implement mmap inside 'load_waveform_slice' if you prefer.
    """

    def __init__(self, bin_path: str, fs: float):
        self.bin_path = bin_path
        self.fs = float(fs)

    def get_window(
        self,
        trigger_pos: int,
        pre_s: float,
        post_s: float,
    ) -> Tuple[np.ndarray, np.ndarray, int, int]:
        pre_samples = int(pre_s * self.fs)
        post_samples = int(post_s * self.fs)

        s0 = max(0, int(trigger_pos) - pre_samples)
        s1 = int(trigger_pos) + post_samples
        length = s1 - s0 + 1

        y, _meta = load_waveform_slice(self.bin_path, s0, length)  # already in mV
        t = (s0 + np.arange(length, dtype=np.float64)) / self.fs
        return t, y, s0, s1


# ================================================================
# Event context and feature functions
# ================================================================
@dataclass(frozen=True)
class EventContext:
    """
    Lightweight description of an event, passed to feature and filter functions.
    """
    index: int            # index in the trigger list
    trigger_pos: int      # global trigger sample index
    run: int
    chan: int
    fs: float             # sampling frequency [Hz]
    pre_s: float          # requested pre-trigger time [s]
    post_s: float         # requested post-trigger time [s]


# FeatureFn(t, y, ctx, positions) -> Dict[str, Any]
FeatureFn = Callable[
    [np.ndarray, np.ndarray, EventContext, np.ndarray],
    Dict[str, Any],
]

# EventFilter(ctx) -> bool  (decide whether to compute for this event)
EventFilter = Callable[[EventContext], bool]


def feature_amplitude(
    t: np.ndarray,
    y: np.ndarray,
    ctx: EventContext,
    positions: np.ndarray,
) -> Dict[str, Any]:
    """Amplitude feature: max - min over full window."""
    amp = compute_amplitude(y)
    return {"Amplitude": amp}


def feature_baseline(
    t: np.ndarray,
    y: np.ndarray,
    ctx: EventContext,
    positions: np.ndarray,
    baseline_fraction: float = 0.5,
    pre_time_str: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Baseline feature using 'compute_baseline_stats' on pre-trigger region.
    """
    # pre_time_str is needed for compute_baseline_stats API
    if pre_time_str is None:
        # reconstruct string from ctx.pre_s; you can customize this
        pre_time_str = f"{ctx.pre_s} s"

    # infer global start sample of this window from its time axis
    if t.size > 0:
        s0_global = int(round(t[0] * ctx.fs))
    else:
        # fallback: what we requested, in case of empty window
        s0_global = int(ctx.trigger_pos - ctx.pre_s * ctx.fs)

    baseline = compute_baseline_stats(
        t=t,
        y=y,
        fs=ctx.fs,
        trigger_pos=ctx.trigger_pos,
        s0=s0_global,
        pre_time=pre_time_str,
        baseline_fraction=baseline_fraction,
    )
    return baseline


def feature_trigger_multiplicity(
    t: np.ndarray,
    y: np.ndarray,
    ctx: EventContext,
    positions: np.ndarray,
) -> Dict[str, Any]:
    """
    Count how many triggers fall inside the current window.
    """
    if t.size > 0:
        s0_global = int(round(t[0] * ctx.fs))
        s1_global = int(round(t[-1] * ctx.fs))
    else:
        # fallback to the nominal window around trigger
        s0_global = max(0, int(ctx.trigger_pos - ctx.pre_s * ctx.fs))
        s1_global = int(ctx.trigger_pos + ctx.post_s * ctx.fs)

    ntrig = count_triggers_in_window(positions, s0_global, s1_global)
    return {"NTriggersInWindow": ntrig}


# ================================================================
# High-level serial analyzer (mmap- and feature-friendly)
# ================================================================
def analyze_all_events(
    folder: str,
    h5_path: str,
    run: int,
    chan: int,
    pre_time: str,
    post_time: str,
    baseline_fraction: float = 0.5,
    # Waveform source configuration
    use_memmap: bool = False,
    memmap_dtype: np.dtype = np.int16,
    memmap_scale: float = 1.0,
    memmap_offset: float = 0.0,
    # Event filter and features
    event_filter: Optional[EventFilter] = None,
    extra_features: Optional[Sequence[FeatureFn]] = None,
) -> List[Dict[str, Any]]:
    """
    Serial event analysis for a given (run, channel) with mmap-friendly I/O
    and extensible feature computation.

    Parameters
    ----------
    folder : str
        Folder containing binary waveform file.
    h5_path : str
        Path to HDF5 with trigger list.
    run, chan : int
        Run and channel identifiers.
    pre_time, post_time : str
        Pre- and post-trigger window sizes, e.g. "0.5 s", "200 ms".
    baseline_fraction : float
        Fraction (0–1) of pre-trigger region used for baseline stats.
    use_memmap : bool
        If True, use MemmapWaveformSource with given dtype/scale/offset.
        If False, fall back to SliceWaveformSource (using load_waveform_slice).
    memmap_dtype, memmap_scale, memmap_offset :
        Parameters for MemmapWaveformSource.
    event_filter : callable or None
        A function f(ctx: EventContext) -> bool.
        If provided and returns False, this event is skipped (no computation).
    extra_features : sequence of FeatureFn or None
        Additional feature functions to run on each event.
        They receive (t, y, ctx, positions) and must return a dict.

    Returns
    -------
    list of dicts, one per event (after filtering), with keys including:
        TriggerIndex, TriggerPos,
        Amplitude, NTriggersInWindow,
        BaselineMean, BaselineRMS, BaselineSlope,
    plus anything added by extra_features.
    """
    # Load trigger list
    positions, deltas, filename, fs = load_trigger_list(h5_path, run, chan)
    positions = np.asarray(positions, dtype=np.int64)

    if positions.size == 0:
        return []

    pre_s = to_seconds(pre_time)
    post_s = to_seconds(post_time)

    # Waveform source
    bin_path = os.path.join(folder, filename)
    if use_memmap:
        wf_source: WaveformSource = MemmapWaveformSource(
            bin_path=bin_path,
            fs=fs,
            dtype=memmap_dtype,
            scale=memmap_scale,
            offset=memmap_offset,
        )
    else:
        wf_source = SliceWaveformSource(bin_path=bin_path, fs=fs)

    # Built-in features
    def _baseline_feature(
        t: np.ndarray,
        y: np.ndarray,
        ctx: EventContext,
        positions: np.ndarray,
    ) -> Dict[str, Any]:
        return feature_baseline(
            t=t,
            y=y,
            ctx=ctx,
            positions=positions,
            baseline_fraction=baseline_fraction,
            pre_time_str=pre_time,
        )

    built_in_features: List[FeatureFn] = [
        feature_amplitude,
        feature_trigger_multiplicity,
        _baseline_feature,
    ]

    feature_fns: List[FeatureFn] = list(built_in_features)
    if extra_features is not None:
        feature_fns.extend(extra_features)

    results: List[Dict[str, Any]] = []

    for i, pos in enumerate(positions):
        ctx = EventContext(
            index=int(i),
            trigger_pos=int(pos),
            run=run,
            chan=chan,
            fs=float(fs),
            pre_s=pre_s,
            post_s=post_s,
        )

        if event_filter is not None and not event_filter(ctx):
            continue

        # Load waveform window (serial, mmap- or slice-based)
        t, y, s0, s1 = wf_source.get_window(
            trigger_pos=ctx.trigger_pos,
            pre_s=pre_s,
            post_s=post_s,
        )

        # Build base row
        row: Dict[str, Any] = dict(
            TriggerIndex=ctx.index,
            TriggerPos=ctx.trigger_pos,
        )

        # Run all feature functions
        for f in feature_fns:
            feat_dict = f(t, y, ctx, positions)
            if feat_dict:
                row.update(feat_dict)

        results.append(row)

    return results


# ================================================================
# -----------   PLOTTING UTILITIES (PLOTLY)   --------------------
# ================================================================
# EventDictFilter(d) -> bool, used to restrict which events are plotted
EventDictFilter = Callable[[Dict[str, Any]], bool]


def _apply_data_filter(
    data: List[Dict[str, Any]],
    data_filter: Optional[EventDictFilter],
) -> List[Dict[str, Any]]:
    if data_filter is None:
        return data
    return [d for d in data if data_filter(d)]


def scatter_plot(
    data: List[Dict[str, Any]],
    xkey: str,
    ykey: str,
    title: str = "",
    subtitle: str = "",
    save_html: bool = False,
    save_dir: str = "./analysis_plots",
    filename: str = "scatter",
    data_filter: Optional[EventDictFilter] = None,
):
    """
    Scatter plot of ykey vs xkey from a list of event dicts.

    Parameters
    ----------
    data : list of dict
        Event-level results.
    xkey, ykey : str
        Keys to use on x and y axes.
    data_filter : callable or None
        Function f(d: dict) -> bool. If provided, only events for which
        f(d) is True will be plotted. Example:
            data_filter=lambda d: d["Amplitude"] > 100
    """
    data = _apply_data_filter(data, data_filter)

    x = np.array([d[xkey] for d in data], dtype=float)
    y = np.array([d[ykey] for d in data], dtype=float)

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=x,
        y=y,
        mode="markers",
        marker=dict(size=7),
        name=f"{ykey} vs {xkey}",
    ))

    fig = style_plot(
        fig,
        xaxis_title=xkey,
        yaxis_title=ykey,
        title=title or f"{ykey} vs {xkey}",
        subtitle=subtitle,
    )

    fig.show()

    if save_html:
        save_plotly_figure(fig, save_dir, filename, image_format="png", scale=3)


def histogram_plot(
    data: List[Dict[str, Any]],
    key: str,
    title: str = "",
    subtitle: str = "",
    nbins: Optional[int] = None,
    bin_width: Optional[float] = None,
    range: Optional[Tuple[float, float]] = None,
    save_html: bool = False,
    save_dir: str = "./analysis_plots",
    filename: str = "histogram",
    data_filter: Optional[EventDictFilter] = None,
):
    """
    Histogram of a given variable from event dicts.

    Binning behaviour:
        - If nbins and bin_width are both None ⇒ automatic binning.
        - If nbins is given ⇒ use nbins.
        - If bin_width is given ⇒ use bin_width (and optional range).
        - If range is given ⇒ restrict histogram range.

    data_filter works like in scatter_plot.
    """
    data = _apply_data_filter(data, data_filter)

    values = np.array([d[key] for d in data], dtype=float)

    hist_args: Dict[str, Any] = {}
    if nbins is not None:
        hist_args["nbinsx"] = nbins
    if bin_width is not None:
        hist_args["xbins"] = dict(size=bin_width)
    if range is not None:
        hist_args.setdefault("xbins", {})
        hist_args["xbins"].update(start=range[0], end=range[1])

    fig = go.Figure()
    fig.add_trace(go.Histogram(
        x=values,
        **hist_args,
    ))

    fig = style_plot(
        fig,
        xaxis_title=key,
        yaxis_title="Counts",
        title=title or f"Histogram of {key}",
        subtitle=subtitle,
    )

    fig.show()

    if save_html:
        save_plotly_figure(fig, save_dir, filename, image_format="png", scale=3)
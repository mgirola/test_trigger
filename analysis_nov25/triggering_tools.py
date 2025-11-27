# =============================================================
# Progress listener (for batch trigger process)
# =============================================================

def _progress_listener(q):
    import sys
    while True:
        msg = q.get()
        if msg == "DONE":
            break
        tag, run, chan, processed, total = msg
        pct = 100 * processed / total
        print(f"[run {run} chan {chan}] {pct:6.2f}%")
        sys.stdout.flush()
# triggering_tools.py
# -------------------------------------------------------------
# Shared utilities for batch trigger processing and visualization
# -------------------------------------------------------------

import os
import re
import struct
import h5py
import numpy as np
from multiprocessing import Pool, cpu_count

# Import your streaming engines
from streaming_waveforms import (
    CupidWaveformReader,
    TriangularFilterStream,
    BaselineRMSP2Stream,
    TriggerStream,
)

# Optional Plotly viewer
import plotly.graph_objects as go
from plotly_config import style_plot, save_plotly_figure


# =============================================================
# Helpers
# =============================================================

FNAME_RE = re.compile(
    r"(?P<run>\d{6})_[0-9T]+_(?P<chan>\d{3})_\d{3}\.bin"
)


def parse_run_channel(filename):
    """Return (run, channel) from input .bin filename."""
    m = FNAME_RE.match(filename)
    if not m:
        return None
    return int(m.group("run")), int(m.group("chan"))


def to_seconds(v):
    """Parse values like '100 ms'."""
    if isinstance(v, (int, float)):
        return float(v)
    s = str(v).strip().lower()
    if s.endswith("ms"):
        return float(s[:-2]) * 1e-3
    if s.endswith("s"):
        return float(s[:-1])
    return float(s)


# =============================================================
# Processing a single file (run,channel)
# =============================================================

def process_single_file(
    args
):
    """
    Workhorse for parallel / serial processing.
    Parameters:
        args = (
            filepath, run, chan,
            cfg, block_size, q
        )
    Returns:
        (run, channel, positions, deltas, metadata_dict)
    """
    filepath, run, chan, cfg, block_size, q = args

    rise_time = cfg["rise_time"]
    thr_rms   = cfg["thr_rms"]
    arm_cnt   = cfg["arm_counts"]
    hold_off  = cfg["hold_off_s"]

    reader = CupidWaveformReader(
        filepath,
        adc_units=False,
        scale=1000,         # mV
        block_size=block_size,
    )
    fs = reader.fs

    filt = TriangularFilterStream(fs_hz=fs, rise_time_s=rise_time)
    rms  = BaselineRMSP2Stream()
    trig = TriggerStream(
        fs_hz=fs,
        threshold_rms=thr_rms,
        filter_stream=filt,
        rms_stream=rms,
        direction="pos2neg",
        arm_counts=arm_cnt,
        hold_off_s=hold_off,
    )

    positions = []
    deltas = []
    processed = 0
    total = reader.total_samples

    for _, x_block in reader:
        _, _, events = trig.process(x_block)

        for ev in events:
            positions.append(ev.position)
            deltas.append(ev.thr_to_zc_time)

        processed += len(x_block)
        if q is not None:
            q.put(("PROGRESS", run, chan, processed, total))

    positions = np.asarray(positions, dtype=np.int64)
    deltas    = np.asarray(deltas, dtype=np.float64)

    metadata = dict(
        filename=os.path.basename(filepath),
        run=run,
        channel=chan,
        fs_hz=fs,
        rise_time_s=rise_time,
        threshold_rms=thr_rms,
        arm_counts=arm_cnt,
        hold_off_s=hold_off,
        num_triggers=len(positions)
    )

    return run, chan, positions, deltas, metadata


# =============================================================
# Batch trigger processing (serial or parallel)
# =============================================================

def batch_trigger_process(
    folder,
    trigger_params,
    default_params,
    block_size,
    output_h5,
    parallel=True
):
    """
    Scan folder, trigger all (run,chan) that appear in trigger_params.
    Processes in parallel if parallel=True.
    """

    # Collect all .bin files
    files = [
        f for f in os.listdir(folder)
        if f.endswith(".bin") and parse_run_channel(f) is not None
    ]
    files.sort()

    # Build task list
    from multiprocessing import Manager, Process
    manager = Manager()
    q = manager.Queue()


    tasks = []
    for f in files:
        run, chan = parse_run_channel(f)
        key = (run, chan)
        if key not in trigger_params:
            continue  # skip not-specified

        cfg = trigger_params.get(key, default_params)
        filepath = os.path.join(folder, f)
        tasks.append((filepath, run, chan, cfg, block_size, q))

    if not tasks:
        print("No triggers to process — trigger_params empty?")
        return

    print(f"⚡ Processing {len(tasks)} run/channel pairs...")
    print(f"Parallel: {parallel}")

    listener = Process(target=_progress_listener, args=(q,))
    listener.start()

    # Run
    if parallel:
        ncpu = min(len(tasks), cpu_count())
        print(f"Using {ncpu} CPU cores")
        with Pool(ncpu) as pool:
            results = pool.map(process_single_file, tasks)
        q.put("DONE")
        listener.join()
    else:
        results = [process_single_file(t) for t in tasks]
        q.put("DONE")
        listener.join()

    # Write output HDF5
    with h5py.File(output_h5, "w") as h5:
        for (run, chan, positions, deltas, meta) in results:
            group = f"run{run:06d}_chan{chan:03d}"
            g = h5.create_group(group)
            g.create_dataset("positions", data=positions, compression="gzip")
            g.create_dataset("thr_to_zc_time", data=deltas, compression="gzip")
            for k, v in meta.items():
                g.attrs[k] = v

    print(f"📄 Output written to {output_h5}")


# =============================================================
# HDF5 Loader
# =============================================================

def load_trigger_list(h5_path, run, chan):
    group = f"run{run:06d}_chan{chan:03d}"
    with h5py.File(h5_path, "r") as h5:
        if group not in h5:
            raise ValueError(f"{group} not found in {h5_path}")
        g = h5[group]
        pos = g["positions"][:]
        dt  = g["thr_to_zc_time"][:]
        filename = g.attrs["filename"]
        fs = g.attrs["fs_hz"]
        return pos, dt, filename, fs


# =============================================================
# Waveform slice loader
# =============================================================

def load_waveform_slice(bin_path, start_sample, length):
    """
    Read raw CUPID waveform samples (24-bit) and decode → mV.
    """
    with open(bin_path, "rb") as f:
        magic, fs, fullscale = struct.unpack("<Iff", f.read(12))
        f.seek(12 + start_sample*4)
        data = np.fromfile(f, dtype="<u4", count=length)

    ADC_raw = (data >> 8) & 0xFFFFFF
    ADC_centered = ADC_raw.astype(np.int32) - 0x800000
    y = fullscale * ADC_centered / 0x800000
    return y * 1000.0, fs  # mV


# =============================================================
# Plotly trigger viewer
# =============================================================

def show_trigger_plotly(
    folder,
    h5_path,
    run, chan, trigger_index,
    pre_time="100 ms", post_time="2 s",
    save_html=False,
    save_dir="./trigger_plots"
):
    pos, deltas, filename, fs = load_trigger_list(h5_path, run, chan)
    Ts = 1.0 / fs

    trig_pos = int(pos[trigger_index])
    delta_t  = float(deltas[trigger_index])
    delta_smp = int(round(delta_t / Ts))
    arm_pos = trig_pos - delta_smp

    pre_s  = to_seconds(pre_time)
    post_s = to_seconds(post_time)

    s0 = max(0, trig_pos - int(pre_s * fs))
    s1 = trig_pos + int(post_s * fs)
    length = s1 - s0 + 1

    bin_path = os.path.join(folder, filename)

    # Load waveform slice
    y, fs_hdr = load_waveform_slice(bin_path, s0, length)
    t = (s0 + np.arange(length)) / fs

    trig_t = trig_pos / fs
    arm_t  = arm_pos  / fs

    # Build figure
    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=t, y=y, mode="lines", name="Waveform",
        line=dict(width=1.2, color="black"),
    ))

    fig.add_vline(
        x=trig_t,
        line=dict(color="red", width=3),
        annotation_text=f"Trigger #{trigger_index}",
        annotation_position="top right"
    )

    # Δt segment
    idx = trig_pos - s0
    if 0 <= idx < len(y):
        y_level = y[idx]
        fig.add_trace(go.Scatter(
            x=[arm_t, trig_t], y=[y_level, y_level],
            mode="lines",
            line=dict(color="red", width=3),
            name=f"Δt = {delta_t*1e3:.2f} ms"
        ))

    # Style
    subtitle = (
        f"Run {run}, Channel {chan} — "
        f"Trigger #{trigger_index} — Δt={delta_t*1e3:.2f} ms"
    )

    fig = style_plot(
        fig,
        xaxis_title="Time (s)",
        yaxis_title="mV",
        title="Triggered waveform segment",
        subtitle=subtitle
    )

    fig.show()

    if save_html:
        fname = f"run{run:06d}_chan{chan:03d}_trigger{trigger_index:05d}"
        save_plotly_figure(
            fig,
            savedir=save_dir,
            filename=fname,
            channel=chan,
            image_format="png",
            scale=4
        )
        print(f"Saved HTML → {save_dir}/{fname}.html")
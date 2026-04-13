#!/usr/bin/env python3
"""
HZ Voltage Avalanche Detector

Reads a time-series text file, removes slow drift, optionally computes
|d/dt|, and detects events using MAD thresholding.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter1d


# ========================
# Configuration
# ========================

DATA_PATH = "/Users/vladkovtunovych/LAO/LAO_long_stb_70V_FFT.txt"
OUTPUT_DIR = "/Users/vladkovtunovych/Desktop/auto_scan/Rp100/hz_avalanche_output"

TIME_COLUMN = 0  # None if time column is not present
SIGNAL_COLUMN = 1
VOLTAGE_COLUMN = None  # None if voltage is not present in the file
FS_HZ = None  # Used only when TIME_COLUMN is None

# Pre-averaging
AVG_WINDOW_S = 10.0  # Averaging window in seconds applied before everything

# Preprocessing
HP_WINDOW_S = 3.0
HP_CLIP_NEG = False
NORMALIZE_BY_BASELINE = False

# Detection choice
DETECT_ON = "hp"  # "hp" or "d_dt"
SMOOTH_S = 0.0  # Gaussian sigma in seconds (0 disables)

# MAD thresholding
USE_LOCAL_MAD = False
MAD_WINDOW_S = 1.0
MAD_SCALE = 1.4826  # Convert MAD to sigma-like scale
K_LIST = [3.0]

# Event constraints
MIN_EVENT_DURATION_S = 0.01

# Voltage mapping (used when VOLTAGE_COLUMN is None)
VOLTAGE_MAP = [
    (-41894, 0),    # Starting point
    (-37694, 70),   # Ramp up to 70V
    (-33494, 0)     # Ramp down to 0V
]

# Output plots
SHOW_PLOTS = False
HIST_LOG_Y = False


# ========================
# Data structures
# ========================

@dataclass
class Event:
    start_idx: int
    end_idx: int
    start_time: float
    end_time: float
    duration_s: float
    peak_value: float
    peak_idx: int
    integrated_value: float
    v_start: float
    v_peak: float
    v_end: float


# ========================
# Utilities
# ========================


def _safe_float_list(tokens: Sequence[str]) -> Optional[List[float]]:
    values: List[float] = []
    for tok in tokens:
        try:
            values.append(float(tok))
        except ValueError:
            return None
    return values


def load_timeseries(
    path: str,
    time_col: Optional[int],
    signal_col: int,
    voltage_col: Optional[int],
    fs_hz: Optional[float],
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Input file not found: {path}")

    rows: List[List[float]] = []
    with open(path, "r", encoding="utf-8", errors="ignore") as handle:
        for line in handle:
            raw = line.strip()
            if not raw:
                continue
            if raw.startswith("#") or raw.startswith("%"):
                continue
            if "," in raw or ";" in raw:
                tokens = [
                    tok
                    for tok in raw.replace(",", " ").replace(";", " ").split()
                    if tok
                ]
            else:
                tokens = raw.split()
            values = _safe_float_list(tokens)
            if values is None:
                continue
            rows.append(values)

    if not rows:
        raise ValueError("No numeric data found in file.")

    max_col = max(v for v in [time_col, signal_col, voltage_col] if v is not None)
    for row in rows:
        if len(row) <= max_col:
            raise ValueError(
                f"Expected at least {max_col + 1} columns, but found a row with {len(row)} columns."
            )

    data = np.asarray(rows, dtype=float)

    if time_col is None:
        if fs_hz is None:
            raise ValueError("TIME_COLUMN is None and FS_HZ is not provided.")
        times = np.arange(data.shape[0], dtype=float) / float(fs_hz)
    else:
        times = data[:, time_col]

    signal = data[:, signal_col]
    voltage = data[:, voltage_col] if voltage_col is not None else None

    order = np.argsort(times)
    times = times[order]
    signal = signal[order]
    if voltage is not None:
        voltage = voltage[order]

    return times, signal, voltage


def voltage_from_map(times: np.ndarray, voltage_map: Sequence[Tuple[float, float]]) -> np.ndarray:
    if len(voltage_map) < 2:
        raise ValueError("VOLTAGE_MAP must contain at least two points.")
    t_map = np.array([pair[0] for pair in voltage_map], dtype=float)
    v_map = np.array([pair[1] for pair in voltage_map], dtype=float)
    sort_idx = np.argsort(t_map)
    t_map = t_map[sort_idx]
    v_map = v_map[sort_idx]
    return np.interp(times, t_map, v_map, left=v_map[0], right=v_map[-1])


def split_up_down(
    times: np.ndarray,
    voltages: np.ndarray,
    voltage_map: Sequence[Tuple[float, float]],
) -> Tuple[np.ndarray, np.ndarray]:
    """Return boolean masks for the up-ramp and down-ramp portions.

    The peak time is identified from voltage_map as the entry with the
    highest voltage value.
    """
    v_max_idx = int(np.argmax([v for _, v in voltage_map]))
    t_peak = voltage_map[v_max_idx][0]
    mask_up = times <= t_peak
    mask_down = times >= t_peak
    return mask_up, mask_down


def time_weighted_moving_average(times: np.ndarray, values: np.ndarray, window_s: float) -> np.ndarray:
    if window_s <= 0:
        return values.copy()

    t_min = times[0]
    t_max = times[-1]
    half = 0.5 * window_s

    t0 = np.clip(times - half, t_min, t_max)
    t1 = np.clip(times + half, t_min, t_max)

    cumulative = np.zeros_like(values)
    dt = np.diff(times)
    incremental = 0.5 * (values[1:] + values[:-1]) * dt
    cumulative[1:] = np.cumsum(incremental)

    i0 = np.interp(t0, times, cumulative)
    i1 = np.interp(t1, times, cumulative)

    denom = t1 - t0
    denom[denom == 0] = np.nan
    avg = (i1 - i0) / denom
    return np.nan_to_num(avg, nan=values)


def compute_detect_trace(
    times: np.ndarray,
    signal_raw: np.ndarray,
    signal_hp: np.ndarray,
    detect_on: str,
    smooth_s: float,
) -> np.ndarray:
    if detect_on == "hp":
        trace = signal_hp.copy()
    elif detect_on == "d_dt":
        trace = np.gradient(signal_raw, times)
        trace = np.abs(trace)
    else:
        raise ValueError("DETECT_ON must be 'hp' or 'd_dt'.")

    if smooth_s > 0:
        dt_med = np.median(np.diff(times))
        if dt_med <= 0:
            raise ValueError("Non-positive median dt; cannot smooth.")
        sigma_samples = smooth_s / dt_med
        trace = gaussian_filter1d(trace, sigma=sigma_samples, mode="nearest")

    return trace


def mad_stats(values: np.ndarray) -> Tuple[float, float]:
    med = np.median(values)
    mad = np.median(np.abs(values - med))
    return med, mad


def local_mad_threshold(
    times: np.ndarray,
    values: np.ndarray,
    window_s: float,
    k: float,
    mad_scale: float,
) -> np.ndarray:
    if window_s <= 0:
        raise ValueError("MAD_WINDOW_S must be positive for local MAD.")

    thresholds = np.zeros_like(values)
    for i, t in enumerate(times):
        t0 = t - 0.5 * window_s
        t1 = t + 0.5 * window_s
        left = np.searchsorted(times, t0, side="left")
        right = np.searchsorted(times, t1, side="right")
        segment = values[left:right]
        if segment.size < 3:
            thresholds[i] = np.nan
            continue
        med, mad = mad_stats(segment)
        thresholds[i] = med + k * mad_scale * mad

    nan_mask = np.isnan(thresholds)
    if np.any(nan_mask):
        med, mad = mad_stats(values)
        thresholds[nan_mask] = med + k * mad_scale * mad

    return thresholds


def find_events(
    times: np.ndarray,
    detect_trace: np.ndarray,
    threshold: np.ndarray,
    min_duration_s: float,
    voltages: np.ndarray,
) -> List[Event]:
    above = detect_trace > threshold
    idx = np.where(above)[0]
    if idx.size == 0:
        return []

    splits = np.where(np.diff(idx) > 1)[0]
    starts = np.insert(idx[splits + 1], 0, idx[0])
    ends = np.append(idx[splits], idx[-1])

    events: List[Event] = []
    for start_idx, end_idx in zip(starts, ends):
        start_time = float(times[start_idx])
        end_time = float(times[end_idx])
        duration = end_time - start_time
        if duration < min_duration_s:
            continue

        segment = detect_trace[start_idx : end_idx + 1]
        peak_rel = int(np.argmax(segment))
        peak_idx = start_idx + peak_rel
        peak_value = float(detect_trace[peak_idx])
        integrated = float(np.trapezoid(segment, times[start_idx : end_idx + 1]))

        events.append(
            Event(
                start_idx=start_idx,
                end_idx=end_idx,
                start_time=start_time,
                end_time=end_time,
                duration_s=duration,
                peak_value=peak_value,
                peak_idx=peak_idx,
                integrated_value=integrated,
                v_start=float(voltages[start_idx]),
                v_peak=float(voltages[peak_idx]),
                v_end=float(voltages[end_idx]),
            )
        )

    return events


def save_event_list_txt(path: str, events_up: Sequence[Event], events_down: Sequence[Event]) -> None:
    header = "# start_idx end_idx start_time end_time duration_s peak_value peak_idx integrated_value V_start V_peak V_end\n"
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("# === RAMP UP ===\n")
        handle.write(header)
        for ev in events_up:
            handle.write(
                f"{ev.start_idx:8d} {ev.end_idx:8d} {ev.start_time:12.6f} {ev.end_time:12.6f} "
                f"{ev.duration_s:10.6f} {ev.peak_value:12.6f} {ev.peak_idx:8d} {ev.integrated_value:14.6f} "
                f"{ev.v_start:10.4f} {ev.v_peak:10.4f} {ev.v_end:10.4f}\n"
            )
        handle.write("\n# === RAMP DOWN ===\n")
        handle.write(header)
        for ev in events_down:
            handle.write(
                f"{ev.start_idx:8d} {ev.end_idx:8d} {ev.start_time:12.6f} {ev.end_time:12.6f} "
                f"{ev.duration_s:10.6f} {ev.peak_value:12.6f} {ev.peak_idx:8d} {ev.integrated_value:14.6f} "
                f"{ev.v_start:10.4f} {ev.v_peak:10.4f} {ev.v_end:10.4f}\n"
            )


def save_event_csv(path: str, events_up: Sequence[Event], events_down: Sequence[Event]) -> None:
    header = "ramp,start_idx,end_idx,start_time,end_time,duration_s,peak_value,peak_idx,integrated_value,V_start,V_peak,V_end\n"
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(header)
        for ev in events_up:
            handle.write(
                f"UP,{ev.start_idx},{ev.end_idx},{ev.start_time:.6f},{ev.end_time:.6f},{ev.duration_s:.6f},"
                f"{ev.peak_value:.6f},{ev.peak_idx},{ev.integrated_value:.6f},{ev.v_start:.4f},{ev.v_peak:.4f},{ev.v_end:.4f}\n"
            )
        for ev in events_down:
            handle.write(
                f"DOWN,{ev.start_idx},{ev.end_idx},{ev.start_time:.6f},{ev.end_time:.6f},{ev.duration_s:.6f},"
                f"{ev.peak_value:.6f},{ev.peak_idx},{ev.integrated_value:.6f},{ev.v_start:.4f},{ev.v_peak:.4f},{ev.v_end:.4f}\n"
            )


def plot_averaged_signal(
    voltages: np.ndarray,
    signal_avg: np.ndarray,
    mask_up: np.ndarray,
    mask_down: np.ndarray,
    output_path: str,
) -> None:
    """Plot averaged signal vs voltage, with up/down subplots."""
    fig, (ax_up, ax_down) = plt.subplots(2, 1, figsize=(12, 10), sharex=True)

    # Up ramp
    ax_up.plot(voltages[mask_up], signal_avg[mask_up], color="tab:blue", linewidth=1.2, label=f"avg ({AVG_WINDOW_S}s)")
    ax_up.set_ylabel("Signal")
    ax_up.set_title("Ramp UP (0 → 70 V)")
    ax_up.grid(True, alpha=0.3)
    ax_up.legend(loc="upper left")

    # Down ramp
    ax_down.plot(voltages[mask_down], signal_avg[mask_down], color="tab:blue", linewidth=1.2, label=f"avg ({AVG_WINDOW_S}s)")
    ax_down.set_xlabel("Voltage (V)")
    ax_down.set_ylabel("Signal")
    ax_down.set_title("Ramp DOWN (70 → 0 V)")
    ax_down.grid(True, alpha=0.3)
    ax_down.legend(loc="upper left")

    fig.suptitle(f"Signal averaging ({AVG_WINDOW_S}s window)", fontsize=14)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    if SHOW_PLOTS:
        plt.show()
    plt.close(fig)


def _plot_detection_ax(
    ax: plt.Axes,
    voltages: np.ndarray,
    signal: np.ndarray,
    detect_trace: np.ndarray,
    threshold: np.ndarray,
    events: Sequence[Event],
    title: str,
) -> None:
    """Draw detection results on a single Axes object."""
    ax.plot(voltages, signal, color="gray", linewidth=1.0, label="signal (avg)")
    ax.plot(voltages, detect_trace, color="tab:blue", linewidth=1.0, label="detect")
    ax.plot(voltages, threshold, color="tab:red", linewidth=1.0, label="threshold")
    for ev in events:
        ax.axvspan(ev.v_start, ev.v_end, color="tab:orange", alpha=0.2)
    ax.set_ylabel("Signal / Detect")
    ax.set_title(f"{title}  ({len(events)} events)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left")


def plot_detection(
    voltages_up: np.ndarray,
    signal_up: np.ndarray,
    detect_up: np.ndarray,
    threshold_up: np.ndarray,
    events_up: Sequence[Event],
    voltages_down: np.ndarray,
    signal_down: np.ndarray,
    detect_down: np.ndarray,
    threshold_down: np.ndarray,
    events_down: Sequence[Event],
    output_path: str,
) -> None:
    fig, (ax_up, ax_down) = plt.subplots(2, 1, figsize=(12, 10), sharex=True)

    _plot_detection_ax(ax_up, voltages_up, signal_up, detect_up, threshold_up, events_up, "Ramp UP (0 → 70 V)")
    _plot_detection_ax(ax_down, voltages_down, signal_down, detect_down, threshold_down, events_down, "Ramp DOWN (70 → 0 V)")
    ax_down.set_xlabel("Voltage (V)")

    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    if SHOW_PLOTS:
        plt.show()
    plt.close(fig)


def plot_combined_overview(
    v_up: np.ndarray,
    sig_up: np.ndarray,
    events_up: Sequence[Event],
    v_down: np.ndarray,
    sig_down: np.ndarray,
    events_down: Sequence[Event],
    output_path: str,
) -> None:
    """Combined plot: averaged signal (top) + event intensity spikes (bottom) on shared x-axis, UP and DOWN as two subplots."""
    fig, (ax_up, ax_down) = plt.subplots(2, 1, figsize=(12, 10), sharex=True)

    # --- UP ramp ---
    ax_up.plot(v_up, sig_up, color="tab:green", linewidth=1.5, label="signal (avg)")
    ax_up_ev = ax_up.twinx()
    if events_up:
        ev_v = np.array([ev.v_peak for ev in events_up])
        ev_pk = np.array([ev.peak_value for ev in events_up])
        _, stemlines, _ = ax_up_ev.stem(ev_v, ev_pk, linefmt="tab:blue", markerfmt=" ", basefmt=" ")
        stemlines.set_linewidth(1.0)
        stemlines.set_alpha(0.7)
    ax_up.set_ylabel("Signal", color="tab:green")
    ax_up_ev.set_ylabel("Event intensity", color="tab:blue")
    ax_up.set_title(f"Ramp UP (0 \u2192 70 V)  \u2013  {len(events_up)} events")
    ax_up.grid(True, alpha=0.3)
    ax_up.legend(loc="upper left")

    # --- DOWN ramp ---
    ax_down.plot(v_down, sig_down, color="tab:green", linewidth=1.5, label="signal (avg)")
    ax_down_ev = ax_down.twinx()
    if events_down:
        ev_v = np.array([ev.v_peak for ev in events_down])
        ev_pk = np.array([ev.peak_value for ev in events_down])
        _, stemlines, _ = ax_down_ev.stem(ev_v, ev_pk, linefmt="tab:blue", markerfmt=" ", basefmt=" ")
        stemlines.set_linewidth(1.0)
        stemlines.set_alpha(0.7)
    ax_down.set_xlabel("Voltage (V)")
    ax_down.set_ylabel("Signal", color="tab:green")
    ax_down_ev.set_ylabel("Event intensity", color="tab:blue")
    ax_down.set_title(f"Ramp DOWN (70 \u2192 0 V)  \u2013  {len(events_down)} events")
    ax_down.grid(True, alpha=0.3)
    ax_down.legend(loc="upper left")

    fig.suptitle("Signal & event intensity overview", fontsize=14)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    if SHOW_PLOTS:
        plt.show()
    plt.close(fig)


def plot_histograms(
    events_up: Sequence[Event],
    events_down: Sequence[Event],
    output_dir: str,
    tag: str,
) -> None:
    """Histograms with UP/DOWN subplots side by side."""

    def _extract(evts):
        if not evts:
            return np.array([]), np.array([]), np.array([])
        return (
            np.array([ev.duration_s for ev in evts]),
            np.array([ev.peak_value for ev in evts]),
            np.array([ev.integrated_value for ev in evts]),
        )

    dur_up, pk_up, intg_up = _extract(events_up)
    dur_dn, pk_dn, intg_dn = _extract(events_down)

    def _hist_pair(vals_up, vals_dn, title, filename):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
        if vals_up.size:
            ax1.hist(vals_up, bins=50, color="tab:blue", alpha=0.7)
        ax1.set_title(f"UP – {title}")
        ax1.set_xlabel(title)
        ax1.set_ylabel("Count")
        if HIST_LOG_Y:
            ax1.set_yscale("log")
        ax1.grid(True, alpha=0.3)

        if vals_dn.size:
            ax2.hist(vals_dn, bins=50, color="tab:orange", alpha=0.7)
        ax2.set_title(f"DOWN – {title}")
        ax2.set_xlabel(title)
        if HIST_LOG_Y:
            ax2.set_yscale("log")
        ax2.grid(True, alpha=0.3)

        fig.tight_layout()
        fig.savefig(os.path.join(output_dir, f"{filename}_{tag}.png"), dpi=200)
        plt.close(fig)

    _hist_pair(dur_up, dur_dn, "Event duration (s)", "hist_duration")
    _hist_pair(pk_up, pk_dn, "Peak value", "hist_peak")
    _hist_pair(intg_up, intg_dn, "Integrated value", "hist_integrated")


# ========================
# Main
# ========================


def main() -> None:
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("[INFO] Loading data...")
    times, signal_raw, voltage_col = load_timeseries(
        DATA_PATH, TIME_COLUMN, SIGNAL_COLUMN, VOLTAGE_COLUMN, FS_HZ
    )
    if times.size < 3:
        raise ValueError("Not enough samples for detection.")

    if voltage_col is None:
        voltages = voltage_from_map(times, VOLTAGE_MAP)
    else:
        voltages = voltage_col

    print(f"[INFO] Samples: {times.size}")
    print(f"[INFO] Time span: {times[0]:.3f} to {times[-1]:.3f} s")

    # ---- Split into up / down ramps ----
    mask_up, mask_down = split_up_down(times, voltages, VOLTAGE_MAP)
    print(f"[INFO] Up-ramp samples: {mask_up.sum()}, Down-ramp samples: {mask_down.sum()}")

    # ---- Step 1: 10s averaging before everything ----
    print(f"[INFO] Averaging signal with {AVG_WINDOW_S}s window...")
    signal_avg = time_weighted_moving_average(times, signal_raw, AVG_WINDOW_S)

    avg_plot_path = os.path.join(OUTPUT_DIR, "averaged_signal.png")
    plot_averaged_signal(voltages, signal_avg, mask_up, mask_down, avg_plot_path)
    print(f"[INFO] Averaged plot saved to {avg_plot_path}")

    # ---- Helper to run full detection pipeline on a segment ----
    def _detect_segment(
        t_seg: np.ndarray,
        sig_seg: np.ndarray,
        v_seg: np.ndarray,
        label: str,
    ):
        baseline = time_weighted_moving_average(t_seg, sig_seg, HP_WINDOW_S)
        hp = sig_seg - baseline
        if HP_CLIP_NEG:
            hp = np.clip(hp, 0.0, None)

        s_seg = sig_seg.copy()
        if NORMALIZE_BY_BASELINE:
            scale = np.median(s_seg)
            if scale == 0:
                scale = np.median(np.abs(s_seg))
            if scale != 0:
                s_seg = s_seg / scale
                hp = hp / scale

        dt = compute_detect_trace(t_seg, s_seg, hp, DETECT_ON, SMOOTH_S)
        return s_seg, dt

    # ---- Step 2: Detect separately on up / down ----
    t_up, sig_up, v_up = times[mask_up], signal_avg[mask_up], voltages[mask_up]
    t_down, sig_down, v_down = times[mask_down], signal_avg[mask_down], voltages[mask_down]

    sig_up_proc, detect_up = _detect_segment(t_up, sig_up, v_up, "UP")
    sig_down_proc, detect_down = _detect_segment(t_down, sig_down, v_down, "DOWN")

    for k in K_LIST:
        print(f"[INFO] Detecting events with K={k:.3f}")

        # --- UP ramp ---
        if USE_LOCAL_MAD:
            thr_up = local_mad_threshold(t_up, detect_up, MAD_WINDOW_S, k, MAD_SCALE)
        else:
            med, mad = mad_stats(detect_up)
            thr_up = np.full_like(detect_up, med + k * MAD_SCALE * mad)

        events_up = find_events(t_up, detect_up, thr_up, MIN_EVENT_DURATION_S, v_up)

        # --- DOWN ramp ---
        if USE_LOCAL_MAD:
            thr_down = local_mad_threshold(t_down, detect_down, MAD_WINDOW_S, k, MAD_SCALE)
        else:
            med, mad = mad_stats(detect_down)
            thr_down = np.full_like(detect_down, med + k * MAD_SCALE * mad)

        events_down = find_events(t_down, detect_down, thr_down, MIN_EVENT_DURATION_S, v_down)

        tag = f"K_{k:.2f}"
        out_plot = os.path.join(OUTPUT_DIR, f"events_{tag}.png")
        out_txt = os.path.join(OUTPUT_DIR, f"events_{tag}.txt")
        out_csv = os.path.join(OUTPUT_DIR, f"events_{tag}.csv")

        print(f"[INFO] Events UP: {len(events_up)}, DOWN: {len(events_down)}")

        plot_detection(
            v_up, sig_up_proc, detect_up, thr_up, events_up,
            v_down, sig_down_proc, detect_down, thr_down, events_down,
            out_plot,
        )
        plot_histograms(events_up, events_down, OUTPUT_DIR, tag)
        save_event_list_txt(out_txt, events_up, events_down)
        save_event_csv(out_csv, events_up, events_down)

        out_overview = os.path.join(OUTPUT_DIR, f"overview_{tag}.png")
        plot_combined_overview(
            v_up, sig_up_proc, events_up,
            v_down, sig_down_proc, events_down,
            out_overview,
        )

    print("[INFO] Done.")


if __name__ == "__main__":
    main()

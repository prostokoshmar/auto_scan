#!/usr/bin/env python3
"""
Frequency Velocity Analyzer (Minimal)
=====================================
Generate only the ramp-up and ramp-down voltage plots with averaged
frequency (green) and log-scale v^2 event stripes (blue).
"""

from __future__ import annotations

import os
from typing import List, Optional, Tuple

import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

plt.rcParams.update({
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 13,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
})


# ================================================================
# Configuration
# ================================================================

DATA_PATH = "/Users/vladkovtunovych/LAO/LAO_long_stb_70V_FFT.txt"
OUTPUT_DIR = "output/frequency_analysis"

TIME_COL = 0
FREQ_COL = 1

SMOOTH_SIGMA_S = 0.05        # seconds — noise smoothing
NO_SMOOTH = False

BACKGROUND_SIGMA_S = 300.0   # seconds — slow ramp removal

DECIMATE = 10  # keep every Nth sample (1667 Hz -> ~167 Hz)

MIN_SEPARATION = 0.2         # seconds between peaks
MIN_PROMINENCE_FACTOR = 6.0  # prominence = factor * MAD-sigma

GREEN_AVG_WINDOW_S = 10.0    # seconds for green frequency trace
DISPLAY_PEAK_QUANTILE = 0.98 # show only strongest peaks
DISPLAY_MAX_PEAKS = 400      # hard cap for plotted peak stripes

# Voltage mapping: (time_s, voltage_V)
VOLTAGE_MAP = [
    (-41894, 0),
    (-37694, 70),
    (-33494, 0),
]


# ================================================================
# I/O helpers
# ================================================================

def _try_float(tok: str) -> Optional[float]:
    try:
        return float(tok)
    except ValueError:
        return None


def load_data(
    path: str,
    time_col: int,
    freq_col: int,
    time_range: Optional[Tuple[float, float]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Input file not found: {path}")

    rows: List[List[float]] = []
    with open(path, "r", encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            raw = line.strip()
            if not raw or raw[0] in ("#", "%", "!"):
                continue
            for sep in (",", ";", "\t"):
                if sep in raw:
                    raw = raw.replace(sep, " ")
            tokens = raw.split()
            vals = [_try_float(t) for t in tokens]
            if any(v is None for v in vals):
                continue
            if time_range is not None:
                tv = vals[time_col]
                if tv < time_range[0] or tv > time_range[1]:
                    continue
            rows.append(vals)  # type: ignore[arg-type]

    if not rows:
        raise ValueError("No numeric data found in file.")

    data = np.asarray(rows, dtype=float)
    max_col = max(time_col, freq_col)
    if data.shape[1] <= max_col:
        raise ValueError(
            f"Need at least {max_col + 1} columns, got {data.shape[1]}."
        )

    t = data[:, time_col]
    f = data[:, freq_col]

    order = np.argsort(t)
    t, f = t[order], f[order]

    valid = np.isfinite(t) & np.isfinite(f)
    t, f = t[valid], f[valid]

    dt = np.diff(t)
    keep = np.concatenate(([True], dt > 0))
    t, f = t[keep], f[keep]

    return t, f


# ================================================================
# Processing helpers
# ================================================================

def smooth_frequency(
    f: np.ndarray,
    sigma: int,
    disable: bool,
) -> np.ndarray:
    if disable or f.size < 10:
        return f.copy()
    return gaussian_filter1d(f, sigma=sigma)


def moving_average_seconds(
    f: np.ndarray,
    dt: float,
    window_s: float,
) -> np.ndarray:
    if f.size < 3 or window_s <= 0:
        return f.copy()
    n = max(1, int(round(window_s / dt)))
    if n <= 1:
        return f.copy()
    kernel = np.ones(n, dtype=float) / float(n)
    return np.convolve(f, kernel, mode="same")


def compute_dfdt(t: np.ndarray, f_smooth: np.ndarray) -> np.ndarray:
    return np.gradient(f_smooth, t)


def compute_energy(dfdt: np.ndarray) -> np.ndarray:
    return dfdt ** 2


def extract_local_maxima(
    e: np.ndarray,
    t: np.ndarray,
    min_separation_s: float = 0.2,
    prom_factor: float = 6.0,
) -> Tuple[np.ndarray, np.ndarray]:
    if e.size < 10:
        return np.array([]), np.array([], dtype=int)

    dt = float(np.median(np.diff(t)))
    distance = max(1, int(min_separation_s / dt))

    med = np.median(e)
    mad = np.median(np.abs(e - med))
    sigma = 1.4826 * mad if mad > 0 else np.std(e)

    prominence = prom_factor * sigma

    idx, _ = find_peaks(e, distance=distance, prominence=prominence)
    return e[idx], idx.astype(int)


def select_display_peaks(
    peak_indices: np.ndarray,
    energy: np.ndarray,
    quantile: float,
    max_peaks: int,
) -> np.ndarray:
    if peak_indices.size == 0:
        return peak_indices

    peak_energy = energy[peak_indices]
    thr = np.quantile(peak_energy, np.clip(quantile, 0.0, 1.0))
    keep = peak_indices[peak_energy >= thr]

    if keep.size > max_peaks:
        keep_energy = energy[keep]
        top_order = np.argsort(keep_energy)[-max_peaks:]
        keep = keep[top_order]

    return np.sort(keep)


# ================================================================
# Main
# ================================================================

def main() -> None:
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("[INFO] Loading data...")
    vmap_times = [tp for tp, _ in VOLTAGE_MAP]
    time_range = (min(vmap_times), max(vmap_times))
    t, f_raw = load_data(DATA_PATH, TIME_COL, FREQ_COL, time_range=time_range)
    print(f"[INFO] Loaded {t.size} samples, time span {t[0]:.3f} - {t[-1]:.3f} s")

    if DECIMATE > 1:
        t = t[::DECIMATE]
        f_raw = f_raw[::DECIMATE]
        print(f"[INFO] Decimated by {DECIMATE}x -> {t.size} samples")

    dt = float(np.median(np.diff(t)))
    smooth_sigma = max(1, int(SMOOTH_SIGMA_S / dt))
    bg_sigma = max(1, int(BACKGROUND_SIGMA_S / dt))

    f_smooth = smooth_frequency(f_raw, smooth_sigma, NO_SMOOTH)
    f_green_avg = moving_average_seconds(f_smooth, dt, GREEN_AVG_WINDOW_S)

    background = gaussian_filter1d(f_smooth, sigma=bg_sigma)
    f_detrended = f_smooth - background

    dfdt = compute_dfdt(t, f_detrended)
    energy = compute_energy(dfdt)
    energy_plot = np.maximum(energy, 1e-20)

    _, peak_idx = extract_local_maxima(
        energy, t,
        min_separation_s=MIN_SEPARATION,
        prom_factor=MIN_PROMINENCE_FACTOR,
    )

    print("[INFO] Generating voltage-domain plots (Up/Down)...")

    v_times = [p[0] for p in VOLTAGE_MAP]
    v_vals = [p[1] for p in VOLTAGE_MAP]
    voltage_array = np.interp(t, v_times, v_vals)

    t_peak_voltage = v_times[1]
    mask_up = t <= t_peak_voltage
    mask_down = t > t_peak_voltage

    datasets = [
        ("Ramp Up", mask_up, "combined_hz_velocity_ramp_up.png"),
        ("Ramp Down", mask_down, "combined_hz_velocity_ramp_down.png"),
    ]

    for label, mask, fname in datasets:
        if not np.any(mask):
            continue

        v_seg = voltage_array[mask]
        e_seg = energy_plot[mask]
        f_seg = f_green_avg[mask]

        p_mask = (t[peak_idx] <= t_peak_voltage) if (label == "Ramp Up") else (t[peak_idx] > t_peak_voltage)
        p_idx_seg = peak_idx[p_mask]
        p_idx_seg = select_display_peaks(
            p_idx_seg, energy_plot,
            quantile=DISPLAY_PEAK_QUANTILE,
            max_peaks=DISPLAY_MAX_PEAKS,
        )

        fig, ax1 = plt.subplots(figsize=(10, 6))

        ax1.plot(v_seg, f_seg, color="#2E7D32", lw=2.0, alpha=0.9, zorder=1)
        ax1.set_xlabel("Voltage (V)")
        ax1.set_ylabel("Frequency (Hz)", color="#2E7D32")
        ax1.tick_params(axis='y', labelcolor="#2E7D32")
        ax1.grid(True, alpha=0.3)

        ax2 = ax1.twinx()
        seg_positive_energy = e_seg[e_seg > 0]
        seg_bottom = max(1e-20, float(np.min(seg_positive_energy)) * 0.9) if seg_positive_energy.size > 0 else 1e-20

        if p_idx_seg.size > 0:
            pv_seg = np.interp(t[p_idx_seg], v_times, v_vals)
            pe_seg = energy_plot[p_idx_seg]
            ax2.vlines(
                pv_seg,
                seg_bottom,
                pe_seg,
                color="#1565C0",
                lw=0.7,
                alpha=0.75,
                zorder=2,
            )

        ax2.set_yscale("log")
        ax2.set_ylim(bottom=seg_bottom)
        ax2.set_ylabel(r"$v_m^2$ (Hz$^2$/s$^2$)", color="#1565C0")
        ax2.tick_params(axis='y', labelcolor="#1565C0")

        ax1.set_title(f"Dynamics vs Voltage ({label})")

        fig.tight_layout()
        fig.savefig(os.path.join(OUTPUT_DIR, fname), dpi=300)
        plt.close(fig)

    print(f"[INFO] All outputs saved to {OUTPUT_DIR}/")
    print("[INFO] Done.")


if __name__ == "__main__":
    main()
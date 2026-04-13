#!/usr/bin/env python3
"""Load time-frequency data only."""

from __future__ import annotations

import os
from typing import List, Tuple

import numpy as np
import matplotlib.pyplot as plt

# ================================================================
# Parameters
# ================================================================

DATA_PATH = "/Users/vladkovtunovych/LAO/LAO_long_stb_70V_FFT.txt"
OUTPUT_DIR = "output/voltage_plots"

TIME_COL = 0
FREQ_COL = 1

VOLTAGE_BIN_WIDTH = 0.2      # V, bin width for voltage averaging

# Voltage mapping: (time_s, voltage_V)
VOLTAGE_MAP = [
    (-41894, 0),    # Starting point
    (-37694, 70),   # Ramp up to 70V
    (-33494, 0)     # Ramp down to 0V
]


def load_data(path: str) -> Tuple[np.ndarray, np.ndarray]:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Input file not found: {path}")

    t_list: List[float] = []
    f_list: List[float] = []
    with open(path, "r", encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            s = line.strip()
            if not s or s[0] in "#%!":
                continue
            s = s.replace(",", " ").replace(";", " ").replace("\t", " ")
            parts = s.split()
            if len(parts) <= max(TIME_COL, FREQ_COL):
                continue
            try:
                t_list.append(float(parts[TIME_COL]))
                f_list.append(float(parts[FREQ_COL]))
            except ValueError:
                continue

    t = np.array(t_list)
    f = np.array(f_list)
    order = np.argsort(t)
    return t[order], f[order]


def bin_average(voltage: np.ndarray, freq: np.ndarray, bin_width: float = 0.5):
    """Average frequency in uniform voltage bins."""
    v_min, v_max = voltage.min(), voltage.max()
    edges = np.arange(v_min, v_max + bin_width, bin_width)
    bin_idx = np.digitize(voltage, edges) - 1
    
    v_centers = []
    f_means = []
    for i in range(len(edges) - 1):
        mask = bin_idx == i
        if np.sum(mask) > 0:
            v_centers.append(0.5 * (edges[i] + edges[i + 1]))
            f_means.append(np.mean(freq[mask]))
    
    return np.array(v_centers), np.array(f_means)


if __name__ == "__main__":
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # Load data
    t, f_raw = load_data(DATA_PATH)
    print(f"Loaded {len(t)} data points")
    
    # Filter to voltage map time window only
    v_times = [p[0] for p in VOLTAGE_MAP]
    v_vals = [p[1] for p in VOLTAGE_MAP]
    t_min, t_max = min(v_times), max(v_times)
    
    in_range = (t >= t_min) & (t <= t_max)
    t = t[in_range]
    f_raw = f_raw[in_range]
    print(f"After filtering to voltage window: {len(t)} data points")
    
    # Interpolate voltage for each time point
    voltage_array = np.interp(t, v_times, v_vals)
    
    # Identify turnaround time (peak voltage)
    t_peak_voltage = v_times[1]  # Middle point is peak
    
    # Split data into ramp up and ramp down
    mask_up = t <= t_peak_voltage
    mask_down = t > t_peak_voltage
    
    datasets = [
        ("Ramp Up", mask_up, "frequency_vs_voltage_ramp_up.png"),
        ("Ramp Down", mask_down, "frequency_vs_voltage_ramp_down.png"),
    ]
    
    for label, mask, filename in datasets:
        if not np.any(mask):
            continue
            
        v_seg = voltage_array[mask]
        f_seg = f_raw[mask]
        
        # Bin-average: group by voltage bins, compute mean frequency per bin
        v_binned, f_binned = bin_average(v_seg, f_seg, bin_width=VOLTAGE_BIN_WIDTH)
        
        # Compute squared drop velocity: v² = (dHz/dV)²
        dHz = np.diff(f_binned)               # Hz2 - Hz1
        dV = np.diff(v_binned)                # V2 - V1
        dV[dV == 0] = np.nan                  # avoid division by zero
        dHzdV = dHz / dV                      # slope
        v2 = dHzdV ** 2                       # squared velocity
        v_midpoints = 0.5 * (v_binned[:-1] + v_binned[1:])  # midpoint voltages
        
        # Remove NaN entries
        valid = np.isfinite(v2) & (v2 > 0)
        v2 = v2[valid]
        v_mid = v_midpoints[valid]
        
        # Create plot with twin axes
        fig, ax1 = plt.subplots(figsize=(10, 6))
        
        # Green: averaged frequency (left axis)
        ax1.plot(v_binned, f_binned, color="#2E7D32", lw=2.0, alpha=0.9)
        ax1.set_xlabel("Voltage (V)")
        ax1.set_ylabel("Frequency (Hz)", color="#2E7D32")
        ax1.tick_params(axis='y', labelcolor="#2E7D32")
        ax1.grid(False)
        
        # Blue: squared drop velocity as spikes (right axis, log)
        ax2 = ax1.twinx()
        if len(v2) > 0:
            bottom = np.percentile(v2, 1)
            ax2.vlines(v_mid, bottom, v2, color="#1565C0", lw=0.7, alpha=0.75)
            ax2.set_yscale("log")
            ax2.set_ylim(bottom=bottom)
        ax2.set_ylabel(r"$v^2 = (d\mathrm{Hz}/dV)^2_{\max}$", color="#1565C0")
        ax2.tick_params(axis='y', labelcolor="#1565C0")
        
        ax1.set_title(f"Dynamics vs Voltage ({label})")
        
        fig.tight_layout()
        fig.savefig(os.path.join(OUTPUT_DIR, filename), dpi=300)
        plt.close(fig)
        
        # ---- Distribution N(v²) with power-law fit ----
        if len(v2) > 0:
            # Log-bin the v² values
            log_v2 = np.log10(v2)
            logbin = 0.15
            log_min = np.floor(log_v2.min() / logbin) * logbin
            log_max = np.ceil(log_v2.max() / logbin) * logbin
            bin_edges = np.arange(log_min, log_max + logbin, logbin)
            
            counts, _ = np.histogram(log_v2, bins=bin_edges)
            bin_centers_log = 0.5 * (bin_edges[:-1] + bin_edges[1:])
            bin_centers = 10 ** bin_centers_log
            
            # Keep only non-zero bins for fitting
            nz = counts > 0
            x_fit = bin_centers_log[nz]
            y_fit = np.log10(counts[nz].astype(float))
            
            # Power-law fit: log N = -ε * log(v²) + C
            coeffs = np.polyfit(x_fit, y_fit, 1)
            slope = coeffs[0]
            intercept = coeffs[1]
            epsilon = -slope
            
            print(f"  [{label}] Power-law exponent ε = {epsilon:.3f}")
            print(f"  [{label}] v² stats: N={len(v2)}, "
                  f"median={np.median(v2):.2e}, "
                  f"mean={np.mean(v2):.2e}, "
                  f"max={np.max(v2):.2e}")
            
            # --- Plot 1: N(v²) scatter + fit (paper style) ---
            dist_fname = filename.replace(".png", "_Nv2_distribution.png")
            fig_d, ax_d = plt.subplots(figsize=(8, 6))
            
            ax_d.scatter(bin_centers[nz], counts[nz],
                         s=30, color="#1565C0", zorder=3, label="Data")
            
            # Fit line
            x_line = np.linspace(x_fit.min(), x_fit.max(), 200)
            y_line = 10 ** (slope * x_line + intercept)
            ax_d.plot(10 ** x_line, y_line, color="red", lw=2.0,
                      label=rf"$N(v^2) \propto (v^2)^{{-\varepsilon}}$,  $\varepsilon = {epsilon:.2f}$")
            
            ax_d.set_xscale("log")
            ax_d.set_yscale("log")
            ax_d.set_xlabel(r"$v_m^2$  (Hz$^2$/V$^2$)")
            ax_d.set_ylabel(r"$N(v_m^2)$")
            ax_d.set_title(f"Distribution of squared drop velocity maxima ({label})")
            ax_d.legend(fontsize=11)
            ax_d.grid(False)
            
            fig_d.tight_layout()
            fig_d.savefig(os.path.join(OUTPUT_DIR, dist_fname), dpi=300)
            plt.close(fig_d)
            print(f"  Saved {dist_fname}")
            
            # --- Plot 2: Histogram bars (kept for reference) ---
            hist_fname = filename.replace(".png", "_v2_histogram.png")
            fig_h, ax_h = plt.subplots(figsize=(8, 5))
            
            hist_bins = 10 ** bin_edges
            ax_h.hist(v2, bins=hist_bins, edgecolor="black", linewidth=0.5,
                      color="#1565C0", alpha=0.8)
            ax_h.set_xscale("log")
            ax_h.set_yscale("log")
            ax_h.set_xlabel(r"$v_m^2$  (Hz$^2$/V$^2$)")
            ax_h.set_ylabel("Count")
            ax_h.set_title(f"Distribution of $v_m^2$ ({label})")
            ax_h.grid(False)
            
            fig_h.tight_layout()
            fig_h.savefig(os.path.join(OUTPUT_DIR, hist_fname), dpi=300)
            plt.close(fig_h)
            print(f"  Saved {hist_fname}")
        
        print(f"Saved {filename}")
    
    print(f"All plots saved to {OUTPUT_DIR}/")
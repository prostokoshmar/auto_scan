#!/usr/bin/env python3
"""
Barkhausen avalanche analysis — time-domain approach (Puchberger et al.).

Pipeline:
  1. Load raw f(t), decimate, Gaussian-smooth
  2. v(t) = df/dt  via np.gradient  →  v²(t)
  3. Robust threshold from MAD of v(t):  σ_v = 1.4826 · MAD(v)
  4. Detect avalanches with hysteresis, min-duration, gap-merge
  5. One v_m² = max(v²) per avalanche
  6. CCDF of v_m² + MLE power-law fit above x_min
"""

from __future__ import annotations

import os
from typing import List, Tuple

import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter1d
from scipy.stats import chi2 as _chi2

# ================================================================
# Global plot style — thicker lines, ticks, and text
# ================================================================
plt.rcParams.update({
    "font.size": 40,
    "axes.titlesize": 40,
    "axes.labelsize": 40,
    "xtick.labelsize": 40,
    "ytick.labelsize": 40,
    "xtick.major.width": 2.5,
    "ytick.major.width": 2.5,
    "xtick.minor.width": 1.5,
    "ytick.minor.width": 1.5,
    "xtick.major.size": 10,
    "ytick.major.size": 10,
    "xtick.minor.size": 6,
    "ytick.minor.size": 6,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": False,
    "ytick.right": False,
    "axes.linewidth": 4.0,
    "lines.linewidth": 8.0,
    "legend.fontsize": 32,
    "legend.framealpha": 0.9,
})

# Conversion factor: 1 Hz = HZ_TO_UM µm
# Threshold detection and fitting operate in Hz; plotted values are converted to µm.
HZ_TO_UM: float = 0.03

# ================================================================
# Parameters
# ================================================================

DATA_PATH = "/Users/vladkovtunovych/LAO/LAO_long_stb_70V_FFT.txt"
OUTPUT_DIR = "output/avalanche_plots"

TIME_COL = 0
FREQ_COL = 1

# --- Pre-processing ---
DECIMATE = 10              # take every N-th sample
SMOOTH_SIGMA_S = 5      # Gaussian σ in seconds — used when MOVING_AVG_S is None
MOVING_AVG_S = None       # moving-average window in seconds; set to e.g. 0.5 to use instead of Gaussian

# --- Avalanche detection ---
THRESHOLD_K = 1.4           # threshold = K × σ_v  (MAD-based)
MIN_DURATION_S = 0.5      # minimum avalanche duration (s)
MERGE_GAP_S = 2          # merge avalanches closer than this (s)

# --- Distribution ---
LOG_BIN_WIDTH = 0.08         # log-bin width for N(v_m²)  (smaller → more points on log-log plot)

# Voltage mapping for ramp splitting: (time_s, voltage_V)
VOLTAGE_MAP = [
    (-41894, 0),
    (-37694, 70),
    (-33494, 0),
]


# ================================================================
# I/O
# ================================================================

def load_data(path: str) -> Tuple[np.ndarray, np.ndarray]:
    """Load time-frequency text file."""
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


# ================================================================
# Pre-processing
# ================================================================

def preprocess(t: np.ndarray, f: np.ndarray,
               decimate: int = 10, sigma_s: float = 0.05,
               moving_avg_s: float | None = None,
               ) -> Tuple[np.ndarray, np.ndarray]:
    """Decimate and smooth f(t).

    If *moving_avg_s* is not None, a moving-average filter with a window
    of that many seconds is applied.  Otherwise a Gaussian filter with
    σ = *sigma_s* seconds is used.
    """
    # Decimate
    t = t[::decimate]
    f = f[::decimate]

    dt_median = np.median(np.diff(t))

    if moving_avg_s is not None:
        win = max(1, int(round(moving_avg_s / dt_median)))
        if win % 2 == 0:
            win += 1  # keep odd for symmetric window
        print(f"  dt_median = {dt_median:.6f} s  →  moving-avg window = {win} samples ({moving_avg_s} s)")
        f_smooth = np.convolve(f, np.ones(win) / win, mode="same")
    else:
        sigma_samples = sigma_s / dt_median if dt_median > 0 else 1.0
        print(f"  dt_median = {dt_median:.6f} s  →  Gaussian σ = {sigma_samples:.1f} samples ({sigma_s} s)")
        f_smooth = gaussian_filter1d(f, sigma=sigma_samples)

    return t, f_smooth


# ================================================================
# Velocity computation
# ================================================================

def compute_velocity(t: np.ndarray, f: np.ndarray
                     ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    v(t) = df/dt using np.gradient (central differences, same length).
    Returns t, v, v².
    """
    v = np.gradient(f, t)
    v2 = v ** 2
    return t, v, v2


# ================================================================
# Robust threshold (MAD)
# ================================================================

def mad_threshold(v: np.ndarray, K: float = 5.0) -> Tuple[float, float]:
    """
    σ_v = 1.4826 × MAD(v)  (consistent estimator of σ for Gaussian)
    threshold on |v| = K × σ_v
    Returns (sigma_v, threshold_v2) where threshold_v2 = (K × σ_v)².
    """
    mad = np.median(np.abs(v - np.median(v)))
    sigma_v = 1.4826 * mad
    thr_v = K * sigma_v
    thr_v2 = thr_v ** 2
    return sigma_v, thr_v2


# ================================================================
# Avalanche detection with hysteresis + merge + min-duration
# ================================================================

def detect_avalanches(v2: np.ndarray, t: np.ndarray,
                      threshold: float,
                      min_dur: float = 0.02,
                      merge_gap: float = 0.02
                      ) -> List[Tuple[int, int]]:
    """
    Detect avalanches as contiguous regions where v²(t) > threshold,
    then merge close events and discard short ones.

    Returns list of (start_idx, end_idx).
    """
    above = v2 > threshold

    # --- find raw contiguous regions ---
    diff = np.diff(above.astype(np.int8))
    starts = np.where(diff == 1)[0] + 1
    ends = np.where(diff == -1)[0] + 1

    if above[0]:
        starts = np.concatenate(([0], starts))
    if above[-1]:
        ends = np.concatenate((ends, [len(v2)]))

    if len(starts) == 0:
        return []

    regions = list(zip(starts.tolist(), ends.tolist()))

    # --- merge gaps smaller than merge_gap ---
    merged: List[Tuple[int, int]] = [regions[0]]
    for s, e in regions[1:]:
        prev_s, prev_e = merged[-1]
        gap = t[s] - t[min(prev_e, len(t) - 1)]
        if gap <= merge_gap:
            merged[-1] = (prev_s, e)  # extend previous
        else:
            merged.append((s, e))

    # --- discard events shorter than min_dur ---
    filtered = []
    for s, e in merged:
        duration = t[min(e - 1, len(t) - 1)] - t[s]
        if duration >= min_dur:
            filtered.append((s, e))

    return filtered


def extract_maxima(v2: np.ndarray,
                   avalanches: List[Tuple[int, int]]) -> np.ndarray:
    """For each avalanche, extract v_m² = max(v²(t))."""
    return np.array([v2[s:e].max() for s, e in avalanches if e > s])


# ================================================================
# CCDF + MLE power-law fit
# ================================================================

def mle_power_law(x: np.ndarray, x_min: float) -> float:
    """
    MLE estimate of exponent α for  P(x) ∝ x^{-α},  x ≥ x_min.
    (continuous case, Clauset et al. 2009)
    α = 1 + N / Σ ln(x_i / x_min)
    """
    tail = x[x >= x_min]
    n = len(tail)
    if n < 5:
        return np.nan
    alpha = 1.0 + n / np.sum(np.log(tail / x_min))
    return alpha


def choose_xmin_ks(x: np.ndarray) -> Tuple[float, float]:
    """
    Simple x_min selection: try percentiles 50–90 of x
    and pick the one that minimises KS distance.
    Returns (x_min, alpha).
    """
    x_sorted = np.sort(x)
    best_ks = np.inf
    best_xmin = x_sorted[0]
    best_alpha = np.nan

    # Candidates: 20 percentiles between 30th and 85th
    for pct in np.linspace(30, 85, 20):   # instead of 30–85
        xm = np.percentile(x, pct)
        tail = x_sorted[x_sorted >= xm]
        n = len(tail)
        if n < 10:
            continue
        alpha = mle_power_law(x, xm)
        if np.isnan(alpha) or alpha <= 1:
            continue
        # Empirical CDF of tail
        ecdf = np.arange(1, n + 1) / n
        # Theoretical CDF: 1 - (x/x_min)^{-(alpha-1)}
        tcdf = 1 - (tail / xm) ** (-(alpha - 1))
        ks = np.max(np.abs(ecdf - tcdf))
        if ks < best_ks:
            best_ks = ks
            best_xmin = xm
            best_alpha = alpha

    return best_xmin, best_alpha


def ccdf(x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Complementary CDF:  P(X ≥ x) = 1 - F(x)."""
    x_sorted = np.sort(x)
    p = 1.0 - np.arange(1, len(x) + 1) / (len(x) + 1)
    return x_sorted, p


# ================================================================
# Plotting
# ================================================================

def plot_v2_time_series(t, v2, threshold, avalanches,
                        label, fname, out_dir):
    """Plot v²(t) with threshold and detected avalanche spans."""
    # Convert Hz → µm for the plot (1 Hz = HZ_TO_UM µm, so v² in Hz²/s² → µm²/s²)
    v2_um = v2 * HZ_TO_UM**2
    thr_um = threshold * HZ_TO_UM**2

    fig, ax = plt.subplots(figsize=(22, 7))
    ax.semilogy(t, v2_um, lw=2.5, color="#1565C0", alpha=0.7, rasterized=True)
    ax.axhline(thr_um, color="red", ls="--", lw=4.0,
               label=f"Threshold ({THRESHOLD_K}σ)")

    # Shade avalanche regions
    for s, e in avalanches[:500]:   # cap to avoid slow rendering
        ax.axvspan(t[s], t[min(e - 1, len(t) - 1)],
                   color="orange", alpha=0.25, lw=0)

    ax.set_xlabel("Time (s)")
    ax.set_ylabel(r"$v^2(t)$  [µm$^2$/s$^2$]")
    ax.set_title(f"$v^2(t)$ with detected avalanches ({label})")
    ax.legend(loc="upper right")
    ax.tick_params(which="both", width=2.5, length=10)
    ax.grid(False)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, fname), dpi=200)
    plt.close(fig)
    print(f"  Saved {fname}")


def plot_ccdf(vm2, x_min, alpha, epsilon, label, fname, out_dir):
    """
    Paper-style CCDF plot of v_m² with power-law fit.
    ε = α - 1  (exponent in N(v_m²) ~ (v_m²)^{-ε}).
    """
    # Convert Hz → µm for the plot (v_m² in Hz²/s² → µm²/s²)
    vm2_um = vm2 * HZ_TO_UM**2
    x_min_um = x_min * HZ_TO_UM**2

    x_s, p_s = ccdf(vm2_um)

    fig, ax = plt.subplots(figsize=(14, 11))
    ax.scatter(x_s, p_s, s=60, color="#1565C0", alpha=0.8,
               edgecolors="none", label="Data (CCDF)")

    # Fit line (CCDF of power law: P(≥x) = (x/x_min)^{-(α-1)} )
    x_fit = np.logspace(np.log10(x_min_um), np.log10(x_s.max()), 200)
    p_fit = (x_fit / x_min_um) ** (-(alpha - 1))
    ax.plot(x_fit, p_fit, color="red", lw=5.0,
            label=rf"$P(\geq v_m^2) \propto (v_m^2)^{{-(\alpha-1)}}$"
                  "\n"
                  rf"$\alpha = {alpha:.2f}$,  $\varepsilon = {epsilon:.2f}$")

    ax.axvline(x_min_um, color="gray", ls=":", lw=3.0, label=rf"$x_{{\min}}$")

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"$v_m^2$  (µm$^2$/s$^2$)")
    ax.set_ylabel(r"$P(V_m^2 \geq v_m^2)$")
    ax.set_title(f"CCDF of avalanche maxima ({label})")
    ax.legend(fontsize=32, loc="lower left")
    ax.tick_params(which="both", width=2.5, length=10)
    ax.grid(False)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, fname), dpi=300)
    plt.close(fig)
    print(f"  Saved {fname}")


def plot_averaged_ramps(t_up, f_up, v2_up, thr_up, aval_up,
                        t_down, f_down, v2_down, thr_down, aval_down,
                        fname, out_dir):
    """
    Two-subplot plot: ramp-up (top) and ramp-down (bottom) on a voltage axis.

    Each subplot shows:
      - v²(t) only where it exceeds the threshold (scatter)
      - detected bursts as shaded regions
      - threshold line
    No raw frequency data.
    """
    # --- Build time→voltage interpolation from VOLTAGE_MAP ---
    vm_t = np.array([p[0] for p in VOLTAGE_MAP], dtype=float)
    vm_v = np.array([p[1] for p in VOLTAGE_MAP], dtype=float)

    def t_to_volt_up(t):
        return np.interp(t, vm_t[:2], vm_v[:2])

    def t_to_volt_down(t):
        return np.interp(t, vm_t[1:], vm_v[1:])

    volt_up = t_to_volt_up(t_up)
    volt_down = t_to_volt_down(t_down)

    # Convert Hz → µm for the plot (f in Hz → µm; v² in Hz²/s² → µm²/s²)
    # Ramp up:   0 µm at start → Δ µm at end   (subtract first point)
    # Ramp down: Δ µm at start → 0 µm at end   (subtract last point)
    f_up_um    = (f_up   - f_up[0])    * HZ_TO_UM
    f_down_um  = (f_down - f_down[-1]) * HZ_TO_UM
    v2_up_um   = v2_up   * HZ_TO_UM**2
    v2_down_um = v2_down * HZ_TO_UM**2
    thr_up_um  = thr_up  * HZ_TO_UM**2
    thr_down_um = thr_down * HZ_TO_UM**2

    fig, (ax_up, ax_dn) = plt.subplots(2, 1, figsize=(22, 16), sharex=True)

    # Compute a shared displacement y-range across both ramps
    # Round limits so the top is e.g. 9.xxx and lower tick values go down
    all_freq = np.concatenate([f_up_um, f_down_um])
    freq_lo = np.nanmin(all_freq)
    freq_hi = np.nanmax(all_freq)
    # Snap to nice round boundaries (floor/ceil to 0.01 units)
    freq_lo_nice = np.floor(freq_lo * 100) / 100
    freq_hi_nice = np.ceil(freq_hi * 100) / 100
    shared_freq_lim = (freq_lo_nice, freq_hi_nice)

    # ---------- helper to draw one subplot ----------
    def _draw(ax, volt, freq, v2, thr, avalanches, t_arr, t_to_volt,
              color, label):
        # --- smoothed displacement on a twin y-axis (black) ---
        ax_f = ax.twinx()
        ax_f.plot(volt, freq, lw=5.0, color="black", alpha=0.9, zorder=1,
                  label="Displacement")
        ax_f.set_ylabel("Displacement (µm)", color="black")
        ax_f.tick_params(axis="y", labelcolor="black", width=2.5,
                         length=10, labelsize=40)
        ax_f.set_ylim(shared_freq_lim)

        # v² above threshold as spikes (stem plot)
        above = v2 > thr
        if np.any(above):
            markerline, stemlines, baseline = ax.stem(
                volt[above], v2[above], linefmt=color, markerfmt=" ",
                basefmt=" ", label=rf"$v^2$")
            stemlines.set_linewidth(3.5)
            stemlines.set_alpha(0.9)

        # shade burst regions
        for s, e in avalanches[:500]:
            v_s = t_to_volt(t_arr[s])
            v_e = t_to_volt(t_arr[min(e - 1, len(t_arr) - 1)])
            ax.axvspan(min(v_s, v_e), max(v_s, v_e),
                       color=color, alpha=0.15, lw=0)

        ax.set_yscale("log")
        ax.set_ylabel(r"$v^2(t)$  [µm$^2$/s$^2$]")
        ax.set_title(label)
        ax.tick_params(which="both", width=2.5, length=10, labelsize=40)
        # combined legend
        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = ax_f.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=32)
        ax.grid(False)
        ax_f.grid(False)

    _draw(ax_up, volt_up, f_up_um, v2_up_um, thr_up_um, aval_up, t_up,
          t_to_volt_up, "#1565C0","Compression")
    _draw(ax_dn, volt_down, f_down_um, v2_down_um, thr_down_um, aval_down, t_down,
          t_to_volt_down, "#CC2200", "Relaxation")

    ax_dn.set_xlabel("Voltage (V)")
    ax_dn.tick_params(which="both", width=2.5, length=10, labelsize=40)
    fig.suptitle(r"Detected bursts & $v^2$ above threshold", fontsize=40, y=1.01)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, fname), dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {fname}")


def plot_pdf_binned(vm2, x_min, alpha, epsilon, label, fname, out_dir,
                    logbin: float = 0.20):
    """Log-binned PDF (histogram) of v_m² with power-law overlay."""
    # Convert Hz → µm for the plot (v_m² in Hz²/s² → µm²/s²)
    vm2_um  = vm2   * HZ_TO_UM**2
    x_min_um = x_min * HZ_TO_UM**2

    log_vm2 = np.log10(vm2_um)
    log_min = np.floor(log_vm2.min() / logbin) * logbin
    log_max = np.ceil(log_vm2.max() / logbin) * logbin
    edges = np.arange(log_min, log_max + logbin, logbin)

    counts, _ = np.histogram(log_vm2, bins=edges)
    centers_log = 0.5 * (edges[:-1] + edges[1:])
    centers = 10 ** centers_log

    nz = counts > 0

    fig, ax = plt.subplots(figsize=(14, 11))
    ax.scatter(centers[nz], counts[nz], s=100, color="#1565C0", zorder=3,
               label="Data")

    # Power-law overlay in the tail region
    tail_mask = centers[nz] >= x_min_um
    if np.any(tail_mask):
        x_line = np.logspace(np.log10(x_min_um), np.log10(centers[nz].max()), 200)
        # Normalise to match counts at x_min
        idx_xmin = np.argmin(np.abs(centers[nz] - x_min_um))
        c0 = counts[nz][idx_xmin]
        y_line = c0 * (x_line / x_min_um) ** (-epsilon)
        ax.plot(x_line, y_line, color="red", lw=5.0,
                label=rf"$(v_m^2)^{{-\varepsilon}}$,  $\varepsilon = {epsilon:.2f}$")

    ax.axvline(x_min_um, color="gray", ls=":", lw=3.0)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"$v_m^2$  (µm$^2$/s$^2$)")
    ax.set_ylabel(r"$N(v_m^2)$")
    ax.set_title(f"Distribution of avalanche maxima ({label})")
    ax.legend(fontsize=32)
    ax.tick_params(which="both", width=2.5, length=10, top=False, right=False)
    
    ax.grid(False)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, fname), dpi=300)
    plt.close(fig)
    print(f"  Saved {fname}")


def plot_N_vm2_loglog(vm2, x_min, alpha, epsilon, label, fname, out_dir,
                      logbin: float = 0.20):
    """
    Paper-style log-log plot of N(v_m²) — the distribution of squared
    maximum drop velocities (Puchberger et al. style for LaAlO₃).

    Logarithmic binning: bin edges equally spaced in log₁₀(v_m²),
    counts N per bin plotted at the geometric centre of each bin.
    Power-law fit  N ∝ (v_m²)^{-ε}  overlaid as a straight line.
    """
    # Convert Hz → µm for the plot (v_m² in Hz²/s² → µm²/s²)
    vm2_um   = vm2   * HZ_TO_UM**2
    x_min_um = x_min * HZ_TO_UM**2

    log_vm2 = np.log10(vm2_um)
    log_min = np.floor(log_vm2.min() / logbin) * logbin
    log_max = np.ceil(log_vm2.max() / logbin) * logbin
    edges = np.arange(log_min, log_max + logbin, logbin)

    counts, _ = np.histogram(log_vm2, bins=edges)
    centers_log = 0.5 * (edges[:-1] + edges[1:])
    centers = 10 ** centers_log

    nz = counts > 0

    # ---- figure ----
    fig, ax = plt.subplots(figsize=(14, 11))

    # Data points: filled circles
    ax.plot(centers[nz], counts[nz],
            "o", ms=14, mfc="#1565C0", mec="black", mew=2.0,
            zorder=5, label="Data")

    # Power-law fit line over the tail
    tail_mask = centers[nz] >= x_min_um
    if np.any(tail_mask):
        # extend fit line a bit beyond the data for visual clarity
        x_lo = x_min_um
        x_hi = centers[nz].max() * 1.5
        x_line = np.logspace(np.log10(x_lo), np.log10(x_hi), 300)

        # anchor fit amplitude to the bin closest to x_min
        idx_anchor = np.argmin(np.abs(centers[nz] - x_min_um))
        N_anchor = counts[nz][idx_anchor]
        y_line = N_anchor * (x_line / x_min_um) ** (-epsilon)

        ax.plot(x_line, y_line, "-", color="red", lw=5.0, zorder=4,
                label=rf"$N \propto (v_m^2)^{{-\varepsilon}}$"
                       "\n"
                       rf"$\varepsilon = {epsilon:.2f}$")

    # x_min marker
    ax.axvline(x_min_um, color="grey", ls=":", lw=3.0, alpha=0.7)

    # Axes
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"$v_m^{\,2}$  (µm$^2\,$s$^{-2}$)", fontsize=40)
    ax.set_ylabel(r"$N(v_m^{\,2})$", fontsize=40)
    ax.set_title(f"LaAlO$_3$ — distribution of $v_m^2$ ({label})",
                 fontsize=40, pad=12)

    # Annotation box with exponent
    ax.annotate(rf"$\varepsilon = {epsilon:.2f}$",
                xy=(0.97, 0.95), xycoords="axes fraction",
                ha="right", va="top", fontsize=36,
                bbox=dict(boxstyle="round,pad=0.4", fc="white",
                          ec="gray", alpha=0.85, lw=2.0))

    ax.legend(fontsize=32, loc="lower left", framealpha=0.9)
    ax.tick_params(which="both", direction="in", top=False, right=False,
                   width=2.5, length=10, labelsize=40)
    
    ax.minorticks_on()

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, fname), dpi=300)
    plt.close(fig)
    print(f"  Saved {fname}")


def plot_N_vm2_combined(vm2_up, x_min_up, alpha_up, epsilon_up,
                        vm2_down, x_min_down, alpha_down, epsilon_down,
                        fname, out_dir, logbin: float = 0.20):
    """
    Combined log-log N(v_m²) plot: ramp-up (blue) + ramp-down (red).
    Error bars = asymmetric 1-σ Poisson CI (Garwood / chi² method).
    Units on axes: mm²/s²  (1 Hz = HZ_TO_UM µm = HZ_TO_UM×10⁻³ mm).
    All fitting / detection was done in Hz.
    """
    HZ_TO_MM = HZ_TO_UM * 1e-3  # mm per Hz

    def _bin(vm2_hz):
        """Return (centers_mm2, counts, err_lo, err_hi) for one ramp.

        Error bars use the asymmetric 1-σ Poisson confidence interval
        (Garwood / chi² method) which is correct on a log–log scale and
        avoids the symmetric √N over-estimate for small counts.
        """
        vm2_mm = vm2_hz * HZ_TO_MM**2
        log_v  = np.log10(vm2_mm)
        log_min = np.floor(log_v.min() / logbin) * logbin
        log_max = np.ceil(log_v.max()  / logbin) * logbin
        edges   = np.arange(log_min, log_max + logbin, logbin)
        counts, _ = np.histogram(log_v, bins=edges)
        centers   = 10 ** (0.5 * (edges[:-1] + edges[1:]))
        # Asymmetric Poisson ¼-σ CI  (~20 %) — compact bars on log scale
        n = counts.astype(float)
        lo = np.where(n > 0, _chi2.ppf(0.40, 2 * n)     / 2, 0.0)
        hi =                  _chi2.ppf(0.60, 2 * (n + 1)) / 2
        err_lo = np.clip(n - lo, 0, None)   # downward bar
        err_hi = hi - n                      # upward bar
        return centers, counts, err_lo, err_hi

    c_up,   n_up,   elo_up,   ehi_up   = _bin(vm2_up)
    c_down, n_down, elo_down, ehi_down = _bin(vm2_down)
    x_min_up_mm   = x_min_up   * HZ_TO_MM**2
    x_min_down_mm = x_min_down * HZ_TO_MM**2

    nz_up   = n_up   > 0
    nz_down = n_down > 0

    fig, ax = plt.subplots(figsize=(14, 11))

    # --- Ramp Up (blue) ---
    ax.errorbar(c_up[nz_up], n_up[nz_up],
                yerr=[elo_up[nz_up], ehi_up[nz_up]],
                fmt="o", ms=12, color="#1565C0", mec="#0D3C6E", mew=2.0,
                ecolor="#1565C0", elinewidth=3.0, capsize=6, capthick=3.0,
                zorder=5, label="Ramp Up")
    if np.any(c_up[nz_up] >= x_min_up_mm):
        idx_a  = np.argmin(np.abs(c_up[nz_up] - x_min_up_mm))
        N_a    = n_up[nz_up][idx_a]
        x_line = np.logspace(np.log10(x_min_up_mm),
                             np.log10(c_up[nz_up].max() * 1.5), 300)
        ax.plot(x_line, N_a * (x_line / x_min_up_mm) ** (-epsilon_up),
                "-", color="#1565C0", lw=5.0, zorder=4, alpha=0.85,
                label=rf"Up fit: $\varepsilon={epsilon_up:.2f}$")
    ax.axvline(x_min_up_mm, color="#1565C0", ls=":", lw=2.5, alpha=0.6)

    # --- Ramp Down (red) ---
    ax.errorbar(c_down[nz_down], n_down[nz_down],
                yerr=[elo_down[nz_down], ehi_down[nz_down]],
                fmt="s", ms=12, color="#CC2200", mec="#7A1200", mew=2.0,
                ecolor="#CC2200", elinewidth=3.0, capsize=6, capthick=3.0,
                zorder=5, label="Ramp Down")
    if np.any(c_down[nz_down] >= x_min_down_mm):
        idx_b  = np.argmin(np.abs(c_down[nz_down] - x_min_down_mm))
        N_b    = n_down[nz_down][idx_b]
        x_line = np.logspace(np.log10(x_min_down_mm),
                             np.log10(c_down[nz_down].max() * 1.5), 300)
        ax.plot(x_line, N_b * (x_line / x_min_down_mm) ** (-epsilon_down),
                "-", color="#CC2200", lw=5.0, zorder=4, alpha=0.85,
                label=rf"Down fit: $\varepsilon={epsilon_down:.2f}$")
    ax.axvline(x_min_down_mm, color="#CC2200", ls=":", lw=2.5, alpha=0.6)

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"$v_m^{\,2}$  (mm$^2\,$s$^{-2}$)", fontsize=40)
    ax.set_ylabel(r"$N(v_m^{\,2})$", fontsize=40)
    ax.set_title(r"LaAlO$_3$ — combined ramp-up vs ramp-down $N(v_m^2)$",
                 fontsize=40, pad=12)
    ax.legend(fontsize=32, loc="lower left", framealpha=0.9)
    ax.tick_params(which="both", direction="in", top=False, right=False,
                   width=2.5, length=10, labelsize=40)
    ax.minorticks_on()

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, fname), dpi=300)
    plt.close(fig)
    print(f"  Saved {fname}")



if __name__ == "__main__":
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Load raw data
    t_raw, f_raw = load_data(DATA_PATH)
    print(f"Loaded {len(t_raw)} raw data points")

    # Filter to voltage-map time window
    v_times = [p[0] for p in VOLTAGE_MAP]
    t_min, t_max = min(v_times), max(v_times)
    mask_win = (t_raw >= t_min) & (t_raw <= t_max)
    t_raw = t_raw[mask_win]
    f_raw = f_raw[mask_win]
    print(f"After time-window filter: {len(t_raw)} points")

    # Turnaround for ramp splitting
    t_turn = v_times[1]
    mask_up = t_raw <= t_turn
    mask_down = t_raw > t_turn

    datasets = [
        ("Ramp Up",   mask_up,   "ramp_up"),
        ("Ramp Down", mask_down, "ramp_down"),
    ]

    # Store per-ramp results for the combined plot
    ramp_results = {}

    for label, mask, prefix in datasets:
        if not np.any(mask):
            continue

        t_seg = t_raw[mask]
        f_seg = f_raw[mask]
        print(f"\n{'='*50}")
        print(f"  {label}: {len(t_seg)} raw points")
        print(f"{'='*50}")

        # 1. Decimate + smooth (moving avg or Gaussian)
        t_proc, f_proc = preprocess(t_seg, f_seg,
                                     decimate=DECIMATE,
                                     sigma_s=SMOOTH_SIGMA_S,
                                     moving_avg_s=MOVING_AVG_S)
        print(f"  After decimate ×{DECIMATE}: {len(t_proc)} points")

        # 2. Velocity: v(t) = df/dt, v²(t)
        t_v, v, v2 = compute_velocity(t_proc, f_proc)
        print(f"  v(t) computed: {len(v)} points")

        # 3. MAD-based threshold
        sigma_v, thr_v2 = mad_threshold(v, K=THRESHOLD_K)
        print(f"  σ_v (MAD) = {sigma_v:.4e} Hz/s")
        print(f"  Threshold |v| > {THRESHOLD_K}σ  →  v² > {thr_v2:.4e}")

        # 4. Detect avalanches (hysteresis + merge + min-duration)
        avalanches = detect_avalanches(v2, t_v, thr_v2,
                                        min_dur=MIN_DURATION_S,
                                        merge_gap=MERGE_GAP_S)
        print(f"  Detected {len(avalanches)} avalanches")

        if len(avalanches) == 0:
            print("  ⚠ No avalanches — try lowering THRESHOLD_K or MIN_DURATION_S")
            continue

        # 5. One v_m² per avalanche
        vm2 = extract_maxima(v2, avalanches)
        vm2 = vm2[vm2 > 0]
        print(f"  Avalanche maxima: {len(vm2)}")
        print(f"  v_m² range: [{vm2.min():.4e}, {vm2.max():.4e}]")

        # 6. Plot v²(t) time series
        plot_v2_time_series(t_v, v2, thr_v2, avalanches, label,
                            f"{prefix}_v2_timeseries.png", OUTPUT_DIR)

        # 7. Fit power law via MLE + x_min selection
        x_min, alpha = choose_xmin_ks(vm2)
        epsilon = alpha - 1   # N(v_m²) ~ (v_m²)^{-ε}
        print(f"  x_min = {x_min:.4e}")
        print(f"  α (MLE) = {alpha:.3f}")
        print(f"  ε = α − 1 = {epsilon:.3f}")

        # 8. Plots: CCDF + binned PDF
        plot_ccdf(vm2, x_min, alpha, epsilon, label,
                  f"{prefix}_ccdf.png", OUTPUT_DIR)

        plot_pdf_binned(vm2, x_min, alpha, epsilon, label,
                        f"{prefix}_Nvm2_distribution.png", OUTPUT_DIR,
                        logbin=LOG_BIN_WIDTH)

        plot_N_vm2_loglog(vm2, x_min, alpha, epsilon, label,
                          f"{prefix}_Nvm2_loglog.png", OUTPUT_DIR,
                          logbin=LOG_BIN_WIDTH)

        # Save for combined plot
        ramp_results[prefix] = dict(
            t=t_v, f=f_proc, v2=v2, thr=thr_v2, avalanches=avalanches,
            vm2=vm2, x_min=x_min, alpha=alpha, epsilon=epsilon,
        )

    # 9. Combined ramp-up vs ramp-down plot
    if "ramp_up" in ramp_results and "ramp_down" in ramp_results:
        ru = ramp_results["ramp_up"]
        rd = ramp_results["ramp_down"]
        print(f"\n{'='*50}")
        print("  Generating combined ramp-up vs ramp-down plot")
        print(f"{'='*50}")
        plot_averaged_ramps(
            ru["t"], ru["f"], ru["v2"], ru["thr"], ru["avalanches"],
            rd["t"], rd["f"], rd["v2"], rd["thr"], rd["avalanches"],
            "ramp_up_vs_down_combined.png", OUTPUT_DIR,
        )

        # Combined N(v²) with error bars (mm²/s² units)
        if "vm2" in ru and "vm2" in rd:
            plot_N_vm2_combined(
                ru["vm2"], ru["x_min"], ru["alpha"], ru["epsilon"],
                rd["vm2"], rd["x_min"], rd["alpha"], rd["epsilon"],
                "ramp_up_vs_down_Nvm2_combined.png", OUTPUT_DIR,
                logbin=LOG_BIN_WIDTH,
            )

    print(f"\nAll plots saved to {OUTPUT_DIR}/")
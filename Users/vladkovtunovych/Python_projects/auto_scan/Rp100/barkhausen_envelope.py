#!/usr/bin/env python3
"""
Barkhausen Analysis: Fig. 1–2 style (Salje et al.)

Produces a dual-axis publication-quality figure:
  - Left axis: Raw frequency f(t) (gray) + smooth green envelope
  - Right axis: Squared frequency-change rate (df/dt)² with blue event spikes

Physics:
  - Green envelope: quasi-static background (running median filter)
  - Blue spikes: Barkhausen-like depinning events (local maxima of (df/dt)²)

Usage:
    python barkhausen_envelope.py
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import median_filter
from pathlib import Path

# Fix matplotlib overflow for large datasets
plt.rcParams['agg.path.chunksize'] = 10000


# ============================================================================
# CONFIGURATION - ADJUST ALL PARAMETERS HERE
# ============================================================================

# Input data file (CSV or TXT with time, frequency columns)
DATA_FILE = '/Users/vladkovtunovych/LAO/LAO_long_stb_70V_FFT.txt'

# Voltage mapping: define time points and corresponding voltages
# Format: (time_in_seconds, voltage_in_volts)
voltage_map = [
    (-41894, 0),    # Starting point
    (-37694, 70),   # Ramp up to 70V
    (-33494, 0)     # Ramp down to 0V
]

# Time/Voltage range to plot
XMIN = -41894           # Minimum time (s)
XMAX = -33494           # Maximum time (s)
PLOT_VS_VOLTAGE = True  # True: x-axis = voltage, False: x-axis = time

# Branch selection for Barkhausen analysis
# Voltage sweep typically has up-ramp (0→70V) and down-ramp (70→0V)
# Salje-style papers show only ONE monotonic branch to avoid hysteresis duplication
BRANCH_TO_ANALYZE = 'up'  # Options: 'up' (increasing voltage), 'down' (decreasing voltage), 'both'
                           # 'up': 0 → 70V (recommended for Fig. 1-2 style)
                           # 'down': 70 → 0V
                           # 'both': analyze separately, produce two figures

# Frequency range (Hz) - set to None for auto-scaling
YMIN = None
YMAX = None

# Envelope computation
MEDIAN_WINDOW = 10001   # Running median filter window (data points, must be odd)
                        # Very large window for ultra-smooth envelope (paper-style)

# Visual decimation (for clean Fig. 1 style plot)
DECIMATE_FOR_PLOT = True        # Reduce point density for cleaner visualization
DECIMATION_FACTOR = 50           # Plot every Nth point (1 = all points)
                                 # Typical: 20-100 to match DMA time resolution

# Stretched exponential fitting (optional, for comparison)
USE_STRETCHED_EXP_FIT = False   # Add stretched exponential fit line
TAU_INITIAL = 2000              # Initial guess for time constant (s)
BETA_INITIAL = 0.5              # Initial guess for stretching exponent

# Output files (saved in same directory as input file)
OUTPUT_PNG = 'salje_fig1_style.png'
OUTPUT_PDF = 'salje_fig1_style.pdf'

# Plot styling
FIGURE_SIZE = (10, 6)          # Figure dimensions (width, height) in inches
DPI = 300                       # Resolution for PNG output
LABEL_FONTSIZE = 16             # Axis label font size
TICK_FONTSIZE = 14              # Tick label font size
LINE_WIDTH_RAW = 0.8            # Raw data line thickness (thicker for visibility)
LINE_WIDTH_ENVELOPE = 3.0       # Green envelope line thickness
LINE_WIDTH_FIT = 2.0            # Stretched exponential fit line thickness
RAW_COLOR = 'gray'              # Raw data color (darker for visibility)
RAW_ALPHA = 0.5                 # Raw data transparency
ENVELOPE_COLOR = 'green'        # Green envelope color
FIT_COLOR = 'red'               # Stretched exponential fit color
FIT_STYLE = '--'                # Fit line style
SHOW_GRID = True                # Display grid
SHOW_LEGEND = True              # Display legend
SHOW_PLOT = True                # Show interactive plot window


# ============================================================================
# VOLTAGE MAPPING
# ============================================================================

def time_to_voltage(time_array):
    """Convert time to voltage using linear interpolation."""
    times = np.array([point[0] for point in voltage_map])
    voltages = np.array([point[1] for point in voltage_map])
    voltage_array = np.interp(time_array, times, voltages)
    return voltage_array


# ============================================================================
# DATA LOADING
# ============================================================================

def load_data(filepath):
    """
    Load time and frequency data from text file.
    Auto-detects delimiter. Skips lines starting with '%' or '#'.
    
    Returns: time, frequency, voltage (all np.ndarray)
    """
    time_data = []
    frequency_data = []
    
    with open(filepath, 'r') as f:
        for line in f:
            if line.startswith(('%', '#')) or not line.strip():
                continue
            
            for delimiter in [';', ',', '\t', ' ']:
                parts = line.strip().split(delimiter)
                parts = [p.strip() for p in parts if p.strip()]
                
                if len(parts) >= 2:
                    try:
                        time_data.append(float(parts[0]))
                        frequency_data.append(float(parts[1]))
                        break
                    except ValueError:
                        continue
    
    if not time_data:
        raise ValueError(f"No valid data found in {filepath}")
    
    time_array = np.array(time_data)
    frequency_array = np.array(frequency_data)
    voltage_array = time_to_voltage(time_array)
    
    return time_array, frequency_array, voltage_array


# ============================================================================
# BRANCH SEPARATION
# ============================================================================

def split_into_branches(time, frequency, voltage):
    """
    Split voltage sweep into up-ramp and down-ramp branches.
    
    Returns:
        up_branch: dict with 'time', 'frequency', 'voltage' for up-ramp
        down_branch: dict with 'time', 'frequency', 'voltage' for down-ramp
    """
    # Find peak voltage point (transition from up to down)
    peak_idx = np.argmax(voltage)
    
    # Split at peak
    up_branch = {
        'time': time[:peak_idx+1],
        'frequency': frequency[:peak_idx+1],
        'voltage': voltage[:peak_idx+1]
    }
    
    down_branch = {
        'time': time[peak_idx:],
        'frequency': frequency[peak_idx:],
        'voltage': voltage[peak_idx:]
    }
    
    return up_branch, down_branch


# ============================================================================
# ENVELOPE & EVENT DETECTION
# ============================================================================

def compute_green_envelope(frequency, window_size):
    """
    Compute smooth background envelope using running median filter.
    Preserves monotonic trends while rejecting outliers (Barkhausen jumps).
    """
    if window_size % 2 == 0:
        window_size += 1
    envelope = median_filter(frequency, size=window_size, mode='nearest')
    return envelope


def fit_stretched_exponential(time, frequency, tau_init, beta_init):
    """
    Fit stretched exponential relaxation to frequency data.
    Model: f(t) = f0 - A * [1 - exp(-(t/tau)^beta)]
    
    Returns fitted curve or None if fit fails.
    """
    from scipy.optimize import curve_fit
    
    # Normalize time to start from 0
    t_norm = time - time[0]
    
    def stretched_exp(t, f0, A, tau, beta):
        return f0 - A * (1 - np.exp(-(t / tau) ** beta))
    
    # Initial guess
    f0_guess = frequency[0]
    A_guess = frequency[0] - frequency[-1]
    p0 = [f0_guess, A_guess, tau_init, beta_init]
    
    try:
        popt, _ = curve_fit(stretched_exp, t_norm, frequency, p0=p0, maxfev=10000)
        fitted = stretched_exp(t_norm, *popt)
        print(f"\nStretched exponential fit:")
        print(f"  f0 = {popt[0]:.1f} Hz")
        print(f"  A = {popt[1]:.1f} Hz")
        print(f"  tau = {popt[2]:.1f} s")
        print(f"  beta = {popt[3]:.3f}")
        return fitted
    except:
        print("\nWarning: Stretched exponential fit failed")
        return None


# ============================================================================
# PLOTTING (Salje Fig. 1 style)
# ============================================================================

def plot_salje_fig1_style(x_data, x_label, frequency, envelope, fitted_curve, output_dir, branch_label=''):
    """
    Generate Salje Fig. 1 style plot: clean single-axis with jerky motion visible.
    
    Shows:
    - Raw frequency data (with visible steps)
    - Smooth green envelope
    - Optional: red dashed stretched exponential fit
    """
    fig, ax = plt.subplots(figsize=FIGURE_SIZE, dpi=DPI)
    
    # Optionally decimate for cleaner visualization
    if DECIMATE_FOR_PLOT and DECIMATION_FACTOR > 1:
        plot_indices = np.arange(0, len(x_data), DECIMATION_FACTOR)
        x_plot = x_data[plot_indices]
        f_plot = frequency[plot_indices]
        env_plot = envelope[plot_indices]
        fit_plot = fitted_curve[plot_indices] if fitted_curve is not None else None
    else:
        x_plot = x_data
        f_plot = frequency
        env_plot = envelope
        fit_plot = fitted_curve
    
    # Plot smooth green envelope
    ax.plot(x_plot, env_plot, color=ENVELOPE_COLOR, linewidth=LINE_WIDTH_ENVELOPE,
            label='Quasi-static background', zorder=3)
    
    # Plot fitted curve if available
    if fit_plot is not None:
        ax.plot(x_plot, fit_plot, color=FIT_COLOR, linewidth=LINE_WIDTH_FIT,
                linestyle=FIT_STYLE, label='Stretched exp. fit', zorder=2)
    
    # Axis labels
    ax.set_xlabel(x_label, fontsize=LABEL_FONTSIZE)
    ax.set_ylabel('Frequency (Hz)', fontsize=LABEL_FONTSIZE)
    
    # Apply Y-axis limits if specified
    if YMIN is not None or YMAX is not None:
        ax.set_ylim(YMIN, YMAX)
    
    # Tick styling
    ax.tick_params(labelsize=TICK_FONTSIZE)
    
    # Legend
    if SHOW_LEGEND:
        ax.legend(fontsize=TICK_FONTSIZE, frameon=True, loc='best')
    
    # Grid
    if SHOW_GRID:
        ax.grid(True, linestyle='--', alpha=0.3)
    
    plt.tight_layout()
    
    # Save outputs
    suffix = f'_{branch_label}' if branch_label else ''
    png_path = output_dir / OUTPUT_PNG.replace('.png', f'{suffix}.png')
    pdf_path = output_dir / OUTPUT_PDF.replace('.pdf', f'{suffix}.pdf')
    
    plt.savefig(png_path, dpi=DPI, bbox_inches='tight')
    plt.savefig(pdf_path, bbox_inches='tight')
    
    print(f"\nSaved figures:")
    print(f"  {png_path}")
    print(f"  {pdf_path}")
    
    if SHOW_PLOT:
        plt.show()
    else:
        plt.close()


# ============================================================================
# MAIN ROUTINE
# ============================================================================

def main():
    """Main analysis pipeline."""
    
    # Load data
    print(f"Loading data from: {DATA_FILE}")
    time, frequency, voltage = load_data(DATA_FILE)
    print(f"Loaded {len(time)} data points")
    print(f"Time range: {time.min():.1f} to {time.max():.1f} s")
    print(f"Voltage range: {voltage.min():.1f} to {voltage.max():.1f} V")
    print(f"Frequency range: {frequency.min():.1f} to {frequency.max():.1f} Hz")
    
    # Apply time window
    mask = (time >= XMIN) & (time <= XMAX)
    time_filtered = time[mask]
    voltage_filtered = voltage[mask]
    frequency_filtered = frequency[mask]
    
    print(f"\nAfter time filtering ({XMIN} to {XMAX} s):")
    print(f"  {len(time_filtered)} points remaining")
    
    # Split into up-ramp and down-ramp branches
    print(f"\nSplitting voltage sweep into branches...")
    up_branch, down_branch = split_into_branches(time_filtered, frequency_filtered, voltage_filtered)
    print(f"  Up-ramp: {len(up_branch['time'])} points (V: {up_branch['voltage'].min():.1f} → {up_branch['voltage'].max():.1f})")
    print(f"  Down-ramp: {len(down_branch['time'])} points (V: {down_branch['voltage'].max():.1f} → {down_branch['voltage'].min():.1f})")
    
    # Determine which branches to analyze
    branches_to_analyze = []
    if BRANCH_TO_ANALYZE == 'up':
        branches_to_analyze = [('up', up_branch)]
    elif BRANCH_TO_ANALYZE == 'down':
        branches_to_analyze = [('down', down_branch)]
    elif BRANCH_TO_ANALYZE == 'both':
        branches_to_analyze = [('up', up_branch), ('down', down_branch)]
    else:
        raise ValueError(f"Invalid BRANCH_TO_ANALYZE: {BRANCH_TO_ANALYZE}. Must be 'up', 'down', or 'both'.")
    
    print(f"\nAnalyzing branch(es): {BRANCH_TO_ANALYZE}")
    
    # Output directory
    output_dir = Path(DATA_FILE).parent
    
    # Process each selected branch
    for branch_name, branch in branches_to_analyze:
        print(f"\n{'='*60}")
        print(f"Processing {branch_name}-ramp branch")
        print(f"{'='*60}")
        
        time_b = branch['time']
        frequency_b = branch['frequency']
        voltage_b = branch['voltage']
        
        # Compute green envelope on this branch only
        print(f"\nComputing smooth envelope (median window: {MEDIAN_WINDOW})")
        envelope = compute_green_envelope(frequency_b, MEDIAN_WINDOW)
        
        # Optional: fit stretched exponential
        fitted_curve = None
        if USE_STRETCHED_EXP_FIT:
            print(f"\nFitting stretched exponential...")
            fitted_curve = fit_stretched_exponential(time_b, frequency_b, TAU_INITIAL, BETA_INITIAL)
        
        # Determine x-axis data and label
        if PLOT_VS_VOLTAGE:
            x_data = voltage_b
            x_label = 'Voltage (V)'
        else:
            x_data = time_b
            x_label = 'Time (s)'
        
        # Print summary statistics
        residual = frequency_b - envelope
        print(f"\nData summary:")
        print(f"  Frequency range: {frequency_b.min():.1f} to {frequency_b.max():.1f} Hz")
        print(f"  Total frequency change: {frequency_b[0] - frequency_b[-1]:.1f} Hz")
        print(f"  RMS residual: {np.sqrt(np.mean(residual**2)):.2f} Hz")
        if DECIMATE_FOR_PLOT:
            print(f"  Plotting decimation: {DECIMATION_FACTOR}x (every {DECIMATION_FACTOR}th point)")
        
        # Plot Salje Fig. 1 style figure
        plot_salje_fig1_style(x_data, x_label, frequency_b, envelope, fitted_curve,
                             output_dir, branch_label=branch_name)
    
    print("\nAnalysis complete.")


if __name__ == '__main__':
    main()

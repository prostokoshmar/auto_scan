import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.interpolate import interp1d
from scipy.optimize import curve_fit
import os


# ========================
# Configuration
# ========================

# Sample data (with sample)
sample_file = '/Users/vladkovtunovych/LAO/LAO_long_stb_70V_FFT.txt'
sample_voltage_map = [
    (-41894, 0),    # Starting point
    (-37694, 70),   # Ramp up to 70V
    (-33494, 0)     # Ramp down to 0V
]

# Calibration data (no sample)
calibration_file = '/Users/vladkovtunovych/exchangefolder/calibration/HZ_voltage/meas_plotter_filtered2.txt'
calibration_voltage_map = [
    (-344, 0),      # Starting point
    (-265, 120),    # Ramp up to 120V
    (-255, 120),    # Hold at 120V
    (-185, 0)       # Ramp down to 0V
]

# Processing parameters
bins = 10  # Bin size in seconds for averaging
Lfont = 20  # Font size for plots
use_offset = True  # Set to True to show offset label with base frequency
base_freq_mhz = 9.879  # Base frequency in MHz for offset display
poly_degree = 2  # Polynomial degree for baseline fitting (1=linear, 2=quadratic, 3=cubic)

# Output directory
output_dir = '/Users/vladkovtunovych/Desktop/auto_scan/Rp100/calibration_output'
os.makedirs(output_dir, exist_ok=True)


# ========================
# Helper Functions
# ========================

def read_data_file(filepath):
    """
    Read data file, skip header lines starting with %, handle 1 or 2+ column formats.
    Returns: time_data, frequency_data as numpy arrays
    """
    time_data = []
    frequency_data = []
    
    with open(filepath, 'r') as f:
        for line in f:
            if line.startswith('%'):
                continue
            if line.strip():  # Skip empty lines
                # Try different separators
                if ';' in line:
                    parts = line.strip().split(';')
                elif ',' in line:
                    parts = line.strip().split(',')
                elif '\t' in line:
                    parts = line.strip().split('\t')
                else:
                    parts = line.strip().split()
                
                # Handle different formats
                if len(parts) >= 2:
                    time_data.append(float(parts[0]))
                    frequency_data.append(float(parts[1]))
                elif len(parts) == 1:
                    # Single column - assume it's frequency, generate time index
                    frequency_data.append(float(parts[0]))
    
    # If only frequency data was found, generate time index
    if len(time_data) == 0 and len(frequency_data) > 0:
        time_data = list(range(len(frequency_data)))
    
    return np.array(time_data), np.array(frequency_data)


def time_to_voltage(time_array, voltage_map):
    """
    Convert time values to voltage values using piecewise-linear interpolation
    based on the voltage_map.
    """
    times = np.array([point[0] for point in voltage_map])
    voltages = np.array([point[1] for point in voltage_map])
    
    # Use numpy's interp for linear interpolation
    voltage_array = np.interp(time_array, times, voltages)
    
    return voltage_array


def find_sweep_midpoint(voltage_map):
    """
    Find the time point where voltage reaches maximum (transition from forward to backward).
    Handles cases with plateau (multiple points at max voltage).
    """
    voltages = [point[1] for point in voltage_map]
    max_voltage = max(voltages)
    
    # Find the last time point where voltage equals max
    for i in range(len(voltage_map) - 1, -1, -1):
        if voltage_map[i][1] == max_voltage:
            return voltage_map[i][0]
    
    # Fallback to middle point
    return voltage_map[len(voltage_map) // 2][0]


def separate_sweeps(time_data, voltage_data, frequency_data, voltage_map):
    """
    Separate data into forward (increasing voltage) and backward (decreasing voltage) sweeps.
    Returns: (forward_V, forward_f), (backward_V, backward_f)
    """
    midpoint_time = find_sweep_midpoint(voltage_map)
    
    forward_mask = time_data <= midpoint_time
    backward_mask = time_data > midpoint_time
    
    forward_V = voltage_data[forward_mask]
    forward_f = frequency_data[forward_mask]
    
    backward_V = voltage_data[backward_mask]
    backward_f = frequency_data[backward_mask]
    
    return (forward_V, forward_f), (backward_V, backward_f)


def average_by_voltage_bins(voltage, frequency, n_bins=50):
    """
    Average frequency data into voltage bins.
    Returns: avg_voltage, avg_frequency
    """
    if len(voltage) == 0:
        return np.array([]), np.array([])
    
    df = pd.DataFrame({'voltage': voltage, 'frequency': frequency})
    df = df.sort_values('voltage')
    
    # Create bins based on voltage range
    v_min, v_max = df['voltage'].min(), df['voltage'].max()
    bin_edges = np.linspace(v_min, v_max, n_bins + 1)
    
    df['v_bin'] = pd.cut(df['voltage'], bins=bin_edges, labels=False, include_lowest=True)
    
    averaged = df.groupby('v_bin').agg({
        'voltage': 'mean',
        'frequency': 'mean'
    }).reset_index(drop=True)
    
    return averaged['voltage'].values, averaged['frequency'].values


def create_interpolator(voltage, frequency):
    """
    Create interpolation function f(V) from voltage and frequency data.
    Returns: interpolation function
    """
    if len(voltage) < 2:
        return None
    
    # Sort by voltage
    sorted_idx = np.argsort(voltage)
    v_sorted = voltage[sorted_idx]
    f_sorted = frequency[sorted_idx]
    
    # Create interpolator with extrapolation
    interp_func = interp1d(v_sorted, f_sorted, kind='linear', 
                           bounds_error=False, fill_value='extrapolate')
    
    return interp_func


def affine_fit(V_sample, f_sample, f_cal_interp, V_min=0, V_max=None, degree=1):
    """
    Fit f_sample(V) ≈ p(f_cal(V)) using polynomial least squares.
    For degree=1: f_sample ≈ a + b * f_cal(V)
    For degree=2: f_sample ≈ a + b * f_cal(V) + c * f_cal(V)^2
    
    Parameters:
    - V_sample: voltage array for sample
    - f_sample: frequency array for sample
    - f_cal_interp: interpolation function for calibration f_cal(V)
    - V_min, V_max: voltage range for fitting (optional)
    - degree: polynomial degree (1=linear, 2=quadratic, etc.)
    
    Returns: polynomial coefficients [a, b, c, ...] (constant first)
    """
    # Filter to voltage range if specified
    if V_max is not None:
        mask = (V_sample >= V_min) & (V_sample <= V_max)
    else:
        mask = V_sample >= V_min
    
    V_fit = V_sample[mask]
    f_fit = f_sample[mask]
    
    if len(V_fit) < degree + 1:
        print(f"Warning: Not enough data points for degree {degree} polynomial")
        return tuple([0.0] + [1.0 if i == 1 else 0.0 for i in range(degree)])
    
    # Get calibration values at sample voltages
    f_cal_fit = f_cal_interp(V_fit)
    
    # Remove NaN or inf values
    valid_mask = np.isfinite(f_cal_fit) & np.isfinite(f_fit)
    f_cal_fit = f_cal_fit[valid_mask]
    f_fit = f_fit[valid_mask]
    
    if len(f_cal_fit) < degree + 1:
        print(f"Warning: Not enough valid data points for degree {degree} polynomial")
        return tuple([0.0] + [1.0 if i == 1 else 0.0 for i in range(degree)])
    
    # Polynomial fit: f_sample = p(f_cal) where p is polynomial of given degree
    # Using polyfit (returns coefficients in descending order: [c_n, ..., c_1, c_0])
    coeffs = np.polyfit(f_cal_fit, f_fit, degree)
    
    # Calculate R² for quality check
    f_predicted = np.polyval(coeffs, f_cal_fit)
    ss_res = np.sum((f_fit - f_predicted) ** 2)
    ss_tot = np.sum((f_fit - np.mean(f_fit)) ** 2)
    r_squared = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0
    
    # Print coefficients (reverse order for readability: a + b*x + c*x^2 + ...)
    coeffs_reversed = coeffs[::-1]
    coeff_str = ", ".join([f"c{i} = {coeffs_reversed[i]:.2e}" for i in range(len(coeffs_reversed))])
    print(f"  Polynomial fit (degree {degree}): {coeff_str}, R² = {r_squared:.4f}")
    
    return coeffs


# ========================
# Main Processing
# ========================

print("=" * 60)
print("CALIBRATION CORRECTION PIPELINE")
print("=" * 60)

# Step 1: Read sample data
print("\n[1] Reading sample data...")
sample_time, sample_freq = read_data_file(sample_file)
print(f"  Sample data points: {len(sample_time)}")

# Step 2: Read calibration data
print("\n[2] Reading calibration data...")
cal_time, cal_freq = read_data_file(calibration_file)
print(f"  Calibration data points: {len(cal_time)}")

# Step 3: Convert time to voltage for both datasets
print("\n[3] Converting time to voltage...")
sample_voltage = time_to_voltage(sample_time, sample_voltage_map)
cal_voltage = time_to_voltage(cal_time, calibration_voltage_map)
print(f"  Sample voltage range: {sample_voltage.min():.1f} to {sample_voltage.max():.1f} V")
print(f"  Calibration voltage range: {cal_voltage.min():.1f} to {cal_voltage.max():.1f} V")

# Step 4: Separate into forward and backward sweeps
print("\n[4] Separating forward and backward sweeps...")
(sample_V_fwd, sample_f_fwd), (sample_V_bwd, sample_f_bwd) = separate_sweeps(
    sample_time, sample_voltage, sample_freq, sample_voltage_map)
(cal_V_fwd, cal_f_fwd), (cal_V_bwd, cal_f_bwd) = separate_sweeps(
    cal_time, cal_voltage, cal_freq, calibration_voltage_map)

print(f"  Sample - Forward: {len(sample_V_fwd)} pts, Backward: {len(sample_V_bwd)} pts")
print(f"  Calibration - Forward: {len(cal_V_fwd)} pts, Backward: {len(cal_V_bwd)} pts")

# Step 5: Average into voltage bins for cleaner interpolation
print("\n[5] Averaging data into voltage bins...")
cal_V_fwd_avg, cal_f_fwd_avg = average_by_voltage_bins(cal_V_fwd, cal_f_fwd, n_bins=100)
cal_V_bwd_avg, cal_f_bwd_avg = average_by_voltage_bins(cal_V_bwd, cal_f_bwd, n_bins=100)
sample_V_fwd_avg, sample_f_fwd_avg = average_by_voltage_bins(sample_V_fwd, sample_f_fwd, n_bins=100)
sample_V_bwd_avg, sample_f_bwd_avg = average_by_voltage_bins(sample_V_bwd, sample_f_bwd, n_bins=100)

# Step 6: Create calibration interpolation functions f_cal(V)
print("\n[6] Creating calibration interpolation functions...")
cal_interp_fwd = create_interpolator(cal_V_fwd_avg, cal_f_fwd_avg)
cal_interp_bwd = create_interpolator(cal_V_bwd_avg, cal_f_bwd_avg)
print("  Calibration interpolators created")

# Step 7: Polynomial fit for forward and backward sweeps
print(f"\n[7] Performing polynomial fit (degree {poly_degree})...")

# Forward sweep fit (use voltage range 0 to 70V where calibration is defined)
print("  Forward sweep:")
coeffs_fwd = affine_fit(sample_V_fwd_avg, sample_f_fwd_avg, cal_interp_fwd, 
                        V_min=0, V_max=70, degree=poly_degree)

# Backward sweep fit
print("  Backward sweep:")
coeffs_bwd = affine_fit(sample_V_bwd_avg, sample_f_bwd_avg, cal_interp_bwd, 
                        V_min=0, V_max=70, degree=poly_degree)

# Step 8: Calculate baseline and corrected frequency
print("\n[8] Calculating baseline and corrected frequency...")

# For forward sweep
baseline_fwd = np.polyval(coeffs_fwd, cal_interp_fwd(sample_V_fwd))
corrected_f_fwd = sample_f_fwd - baseline_fwd

# For backward sweep
baseline_bwd = np.polyval(coeffs_bwd, cal_interp_bwd(sample_V_bwd))
corrected_f_bwd = sample_f_bwd - baseline_bwd

print(f"  Forward - Mean correction: {np.mean(baseline_fwd):.2f} Hz")
print(f"  Backward - Mean correction: {np.mean(baseline_bwd):.2f} Hz")

# Step 9: Save results
print("\n[9] Saving results...")

# Combine forward and backward for saving
combined_V = np.concatenate([sample_V_fwd, sample_V_bwd])
combined_f_raw = np.concatenate([sample_f_fwd, sample_f_bwd])
combined_baseline = np.concatenate([baseline_fwd, baseline_bwd])
combined_f_corrected = np.concatenate([corrected_f_fwd, corrected_f_bwd])
combined_time = np.concatenate([sample_time[sample_time <= find_sweep_midpoint(sample_voltage_map)],
                                sample_time[sample_time > find_sweep_midpoint(sample_voltage_map)]])

# Save to CSV
output_csv = os.path.join(output_dir, 'corrected_data.csv')
df_output = pd.DataFrame({
    'time_s': combined_time,
    'voltage_V': combined_V,
    'frequency_raw_Hz': combined_f_raw,
    'baseline_Hz': combined_baseline,
    'frequency_corrected_Hz': combined_f_corrected
})
df_output.to_csv(output_csv, index=False)
print(f"  Saved: {output_csv}")

# Save to TXT (time;frequency format)
output_txt = os.path.join(output_dir, 'corrected_data.txt')
with open(output_txt, 'w') as f:
    f.write("% Calibration-corrected frequency data\n")
    f.write("% Time (s); Corrected Frequency (Hz)\n")
    for t, freq_corr in zip(combined_time, combined_f_corrected):
        f.write(f"{t};{freq_corr}\n")
print(f"  Saved: {output_txt}")

# Save raw frequency vs time (time;frequency format)
output_raw_txt = os.path.join(output_dir, 'frequency_vs_time.txt')
with open(output_raw_txt, 'w') as f:
    f.write("% Raw frequency data\n")
    f.write("% Time (s); Frequency (Hz)\n")
    for t, freq_raw in zip(combined_time, combined_f_raw):
        f.write(f"{t};{freq_raw}\n")
print(f"  Saved: {output_raw_txt}")

# Save fit parameters
params_file = os.path.join(output_dir, 'fit_parameters.txt')
with open(params_file, 'w') as f:
    f.write(f"POLYNOMIAL FIT PARAMETERS (degree {poly_degree})\n")
    f.write("=" * 40 + "\n\n")
    f.write("Forward sweep (0→max V):\n")
    coeffs_fwd_rev = coeffs_fwd[::-1]
    for i, c in enumerate(coeffs_fwd_rev):
        f.write(f"  c{i} (x^{i}) = {c:.6e} Hz\n")
    f.write("\nBackward sweep (max→0 V):\n")
    coeffs_bwd_rev = coeffs_bwd[::-1]
    for i, c in enumerate(coeffs_bwd_rev):
        f.write(f"  c{i} (x^{i}) = {c:.6e} Hz\n")
print(f"  Saved: {params_file}")

# Step 10: Create plots
print("\n[10] Creating plots...")

# Calculate offset for display
if use_offset:
    base_freq_hz = base_freq_mhz * 1e6
    corrected_f_fwd_display = corrected_f_fwd - base_freq_hz
    corrected_f_bwd_display = corrected_f_bwd - base_freq_hz
else:
    corrected_f_fwd_display = corrected_f_fwd
    corrected_f_bwd_display = corrected_f_bwd

# Average corrected data for cleaner display
sample_V_fwd_avg_corr, corrected_f_fwd_avg = average_by_voltage_bins(sample_V_fwd, corrected_f_fwd_display, n_bins=100)
sample_V_bwd_avg_corr, corrected_f_bwd_avg = average_by_voltage_bins(sample_V_bwd, corrected_f_bwd_display, n_bins=100)

# Main plot: Corrected data in LaAlO3 style
fig, ax = plt.subplots(figsize=(8, 6))

# Plot forward and backward sweeps
ax.plot(sample_V_fwd_avg_corr, corrected_f_fwd_avg, linewidth=2, color='blue', label='Forward Avg')
ax.plot(sample_V_bwd_avg_corr, corrected_f_bwd_avg, linewidth=2, color='red', label='Backward Avg')

# Styling
ax.set_xlabel('Voltage (V)', fontsize=Lfont)
ax.set_ylabel('Frequency (Hz)', fontsize=Lfont)
ax.set_title('LaAlO3', fontsize=Lfont)
ax.grid(True, alpha=0.3)
ax.legend(loc='best', fontsize=14)
ax.tick_params(axis='both', which='major', labelsize=Lfont - 2)

# Set x-axis limits
max_voltage = max(sample_voltage_map, key=lambda x: x[1])[1]
ax.set_xlim(-5, max_voltage + 5)

"""# Add offset text in top left corner if offset is enabled
if use_offset:
    offset_text = f'+{base_freq_mhz} MHz'
    ax.text(0.02, 0.98, offset_text, transform=ax.transAxes, 
            fontsize=Lfont, verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))"""

plt.tight_layout()
main_plot_file = os.path.join(output_dir, 'corrected_data_plot.png')
plt.savefig(main_plot_file, dpi=150)
print(f"  Saved: {main_plot_file}")

# Detailed diagnostic plot: Calibration curve and sample data
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# Plot 1a: Forward sweep - raw data
ax = axes[0, 0]
ax.plot(cal_V_fwd_avg, cal_f_fwd_avg, 'b-', linewidth=2, label='Calibration (no sample)', alpha=0.7)
ax.plot(sample_V_fwd_avg, sample_f_fwd_avg, 'r-', linewidth=2, label='Sample data', alpha=0.7)
# Plot fitted baseline
V_range = np.linspace(0, 70, 100)
fitted_baseline_fwd = np.polyval(coeffs_fwd, cal_interp_fwd(V_range))
ax.plot(V_range, fitted_baseline_fwd, 'g--', linewidth=2, label=f'Fitted baseline (deg {poly_degree})')
ax.set_xlabel('Voltage (V)', fontsize=Lfont)
ax.set_ylabel('Frequency (Hz)', fontsize=Lfont)
ax.set_title('Forward Sweep (0→max V)', fontsize=Lfont)
ax.legend(fontsize=10)
ax.grid(True, alpha=0.3)

# Plot 1b: Backward sweep - raw data
ax = axes[0, 1]
ax.plot(cal_V_bwd_avg, cal_f_bwd_avg, 'b-', linewidth=2, label='Calibration (no sample)', alpha=0.7)
ax.plot(sample_V_bwd_avg, sample_f_bwd_avg, 'r-', linewidth=2, label='Sample data', alpha=0.7)
# Plot fitted baseline
fitted_baseline_bwd = np.polyval(coeffs_bwd, cal_interp_bwd(V_range))
ax.plot(V_range, fitted_baseline_bwd, 'g--', linewidth=2, label=f'Fitted baseline (deg {poly_degree})')
ax.set_xlabel('Voltage (V)', fontsize=Lfont)
ax.set_ylabel('Frequency (Hz)', fontsize=Lfont)
ax.set_title('Backward Sweep (max→0 V)', fontsize=Lfont)
ax.legend(fontsize=10)
ax.grid(True, alpha=0.3)

# Plot 2a: Forward sweep - corrected
ax = axes[1, 0]
ax.plot(sample_V_fwd_avg_corr, corrected_f_fwd_avg, 'blue', linewidth=2, label='Forward Avg')
ax.axhline(y=0, color='k', linestyle='--', linewidth=1, alpha=0.5)
ax.set_xlabel('Voltage (V)', fontsize=Lfont)
ax.set_ylabel('Corrected Frequency (Hz)', fontsize=Lfont)
ax.set_title('Forward Sweep - Corrected', fontsize=Lfont)
ax.legend(fontsize=10)
ax.grid(True, alpha=0.3)

# Plot 2b: Backward sweep - corrected
ax = axes[1, 1]
ax.plot(sample_V_bwd_avg_corr, corrected_f_bwd_avg, 'red', linewidth=2, label='Backward Avg')
ax.axhline(y=0, color='k', linestyle='--', linewidth=1, alpha=0.5)
ax.set_xlabel('Voltage (V)', fontsize=Lfont)
ax.set_ylabel('Corrected Frequency (Hz)', fontsize=Lfont)
ax.set_title('Backward Sweep - Corrected', fontsize=Lfont)
ax.legend(fontsize=10)
ax.grid(True, alpha=0.3)

plt.tight_layout()
plot_file = os.path.join(output_dir, 'diagnostic_plot.png')
plt.savefig(plot_file, dpi=150)
print(f"  Saved: {plot_file}")

# Plot 2: Time series comparison
fig, axes = plt.subplots(3, 1, figsize=(12, 10))

# Plot raw frequency vs time
ax = axes[0]
ax.plot(combined_time, combined_f_raw, 'b-', linewidth=1, alpha=0.7, label='Raw frequency')
ax.set_xlabel('Time (s)', fontsize=Lfont)
ax.set_ylabel('Frequency (Hz)', fontsize=Lfont)
ax.set_title('Raw Sample Data', fontsize=Lfont)
ax.legend(fontsize=10)
ax.grid(True, alpha=0.3)

# Plot baseline vs time
ax = axes[1]
ax.plot(combined_time, combined_baseline, 'g-', linewidth=1, alpha=0.7, label='Baseline (fitted)')
ax.set_xlabel('Time (s)', fontsize=Lfont)
ax.set_ylabel('Frequency (Hz)', fontsize=Lfont)
ax.set_title('Fitted Baseline', fontsize=Lfont)
ax.legend(fontsize=10)
ax.grid(True, alpha=0.3)

# Plot corrected frequency vs time
ax = axes[2]
ax.plot(combined_time, combined_f_corrected, 'purple', linewidth=1, alpha=0.7, label='Corrected frequency')
ax.axhline(y=0, color='k', linestyle='--', linewidth=1, alpha=0.5)
ax.set_xlabel('Time (s)', fontsize=Lfont)
ax.set_ylabel('Corrected Frequency (Hz)', fontsize=Lfont)
ax.set_title('Corrected Sample Data', fontsize=Lfont)
ax.legend(fontsize=10)
ax.grid(True, alpha=0.3)

plt.tight_layout()
timeseries_plot_file = os.path.join(output_dir, 'time_series_comparison.png')
plt.savefig(timeseries_plot_file, dpi=150)
print(f"  Saved: {timeseries_plot_file}")

# Show statistics
print("\n" + "=" * 60)
print("STATISTICS")
print("=" * 60)
print(f"Raw frequency - Mean: {np.mean(combined_f_raw):.2f} Hz, Std: {np.std(combined_f_raw):.2f} Hz")
print(f"Corrected frequency - Mean: {np.mean(combined_f_corrected):.2f} Hz, Std: {np.std(combined_f_corrected):.2f} Hz")
print(f"Baseline correction - Mean: {np.mean(combined_baseline):.2f} Hz")
print("\n✓ Processing complete!")
print(f"Output directory: {output_dir}")

plt.show()

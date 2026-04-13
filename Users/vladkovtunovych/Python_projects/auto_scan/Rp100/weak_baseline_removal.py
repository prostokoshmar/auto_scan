import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter1d
import os


# ========================
# Configuration
# ========================

# Input data (already calibration-corrected)
input_file = '/Users/vladkovtunovych/Desktop/auto_scan/Rp100/calibration_output/corrected_data.txt'

# Voltage map for the data
voltage_map = [
    (-41894, 0),    # Starting point
    (-37694, 70),   # Ramp up to 70V
    (-33494, 0)     # Ramp down to 0V
]

# Processing parameters
smoothing_scale_V = 1.5  # Smoothing scale in VOLTS
edge_exclusion_V = 5.0   # Exclude first/last 5V from quantitative analysis
Lfont = 20  # Font size for plots

# Output directory
output_dir = '/Users/vladkovtunovych/Desktop/auto_scan/Rp100/weak_baseline_output'
os.makedirs(output_dir, exist_ok=True)


# ========================
# Helper Functions
# ========================

def read_data_file(filepath):
    """
    Read data file, skip header lines starting with %, handle various formats.
    Returns: voltage_data, frequency_data as numpy arrays
    """
    voltage_data = []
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
                    voltage_data.append(float(parts[0]))
                    frequency_data.append(float(parts[1]))
                elif len(parts) == 1:
                    frequency_data.append(float(parts[0]))
    
    # If only frequency data was found, generate voltage index
    if len(voltage_data) == 0 and len(frequency_data) > 0:
        print("  Warning: No voltage column found, generating index")
        voltage_data = list(range(len(frequency_data)))
    
    return np.array(voltage_data), np.array(frequency_data)


def time_to_voltage(time_array, voltage_map):
    """
    Convert time values to voltage values using piecewise-linear interpolation.
    """
    times = np.array([point[0] for point in voltage_map])
    voltages = np.array([point[1] for point in voltage_map])
    voltage_array = np.interp(time_array, times, voltages)
    return voltage_array


def find_sweep_midpoint(voltage_map):
    """
    Find the time point where voltage reaches maximum (transition from forward to backward).
    """
    voltages = [point[1] for point in voltage_map]
    max_voltage = max(voltages)
    
    # Find the last time point where voltage equals max
    for i in range(len(voltage_map) - 1, -1, -1):
        if voltage_map[i][1] == max_voltage:
            return voltage_map[i][0]
    
    return voltage_map[len(voltage_map) // 2][0]


def separate_sweeps(voltage_data, frequency_data):
    """
    Separate data into forward and backward sweeps based on voltage.
    Assumes voltage increases then decreases (forward then backward sweep).
    Returns: (forward_V, forward_f), (backward_V, backward_f)
    """
    # Find the peak voltage (transition point)
    max_idx = np.argmax(voltage_data)
    
    # Split at maximum voltage
    forward_V = voltage_data[:max_idx+1]
    forward_f = frequency_data[:max_idx+1]
    
    backward_V = voltage_data[max_idx+1:]
    backward_f = frequency_data[max_idx+1:]
    
    return (forward_V, forward_f), (backward_V, backward_f)


def compute_weak_baseline(voltage, frequency, smoothing_scale_V):
    """
    Compute weak baseline using uniform filter with smoothing scale in volts.
    Automatically converts voltage scale to points.
    
    Parameters:
    - voltage: voltage array (must be sorted or nearly sorted)
    - frequency: frequency array (f_after_cal)
    - smoothing_scale_V: smoothing scale in volts (e.g., 1.5 V)
    
    Returns: weak_baseline array (same length as frequency)
    """
    if len(voltage) < 10:
        return np.zeros_like(frequency)
    
    # Calculate points per volt
    V_min, V_max = voltage.min(), voltage.max()
    V_range = V_max - V_min
    N = len(voltage)
    
    if V_range < 0.1:  # Avoid division by near-zero
        return np.zeros_like(frequency)
    
    points_per_V = N / V_range
    WIN_PTS = int(round(smoothing_scale_V * points_per_V))
    
    # Force odd window size (required by some filters, good practice)
    if WIN_PTS % 2 == 0:
        WIN_PTS += 1
    
    # Minimum window size
    WIN_PTS = max(WIN_PTS, 3)
    
    print(f"    V range: {V_min:.2f} to {V_max:.2f} V")
    print(f"    Points per volt: {points_per_V:.1f}")
    print(f"    Window size: {WIN_PTS} points ({smoothing_scale_V} V)")
    
    # Apply uniform filter (O(N) efficient for large arrays)
    weak_baseline = uniform_filter1d(frequency, size=WIN_PTS, mode='nearest')
    
    return weak_baseline


def decimate_for_plotting(voltage, frequency, max_points=50000):
    """
    Decimate data for efficient plotting while preserving structure.
    """
    if len(voltage) <= max_points:
        return voltage, frequency
    
    # Simple decimation by stride
    stride = len(voltage) // max_points
    return voltage[::stride], frequency[::stride]


# ========================
# Main Processing
# ========================

print("=" * 60)
print("WEAK BASELINE REMOVAL (Stage 2)")
print("=" * 60)

# Step 1: Read calibration-corrected data (voltage already in first column)
print("\n[1] Reading calibration-corrected data...")
voltage_data, freq_after_cal = read_data_file(input_file)
print(f"  Data points: {len(voltage_data)}")
print(f"  Voltage range: {voltage_data.min():.1f} to {voltage_data.max():.1f} V")
print(f"  Frequency range: {freq_after_cal.min():.2f} to {freq_after_cal.max():.2f} Hz")

# Step 2: Separate into forward and backward sweeps
print("\n[2] Separating forward and backward sweeps...")
(V_fwd, f_fwd), (V_bwd, f_bwd) = separate_sweeps(voltage_data, freq_after_cal)
print(f"  Forward: {len(V_fwd)} points")
print(f"  Backward: {len(V_bwd)} points")

# Step 3: Compute weak baseline for each sweep
print("\n[3] Computing weak baseline...")
print("  Forward sweep:")
weak_base_fwd = compute_weak_baseline(V_fwd, f_fwd, smoothing_scale_V)
residual_fwd = f_fwd - weak_base_fwd

print("  Backward sweep:")
weak_base_bwd = compute_weak_baseline(V_bwd, f_bwd, smoothing_scale_V)
residual_bwd = f_bwd - weak_base_bwd

print(f"\n  Forward residual - Mean: {np.mean(residual_fwd):.2f} Hz, Std: {np.std(residual_fwd):.2f} Hz")
print(f"  Backward residual - Mean: {np.mean(residual_bwd):.2f} Hz, Std: {np.std(residual_bwd):.2f} Hz")

# Step 4: Identify valid regions (exclude first/last 5V)
print(f"\n[4] Marking valid regions (excluding first/last {edge_exclusion_V} V)...")
V_min_valid = voltage_data.min() + edge_exclusion_V
V_max_valid = voltage_data.max() - edge_exclusion_V

valid_mask_fwd = (V_fwd >= V_min_valid) & (V_fwd <= V_max_valid)
valid_mask_bwd = (V_bwd >= V_min_valid) & (V_bwd <= V_max_valid)

print(f"  Valid voltage range: {V_min_valid:.1f} to {V_max_valid:.1f} V")
print(f"  Forward valid points: {np.sum(valid_mask_fwd)} / {len(V_fwd)}")
print(f"  Backward valid points: {np.sum(valid_mask_bwd)} / {len(V_bwd)}")

# Step 5: Save results
print("\n[5] Saving results...")

# Combine forward and backward
combined_V = np.concatenate([V_fwd, V_bwd])
combined_f_after_cal = np.concatenate([f_fwd, f_bwd])
combined_weak_base = np.concatenate([weak_base_fwd, weak_base_bwd])
combined_residual = np.concatenate([residual_fwd, residual_bwd])
combined_valid = np.concatenate([valid_mask_fwd, valid_mask_bwd])

# Save to CSV
output_csv = os.path.join(output_dir, 'weak_baseline_data.csv')
df_output = pd.DataFrame({
    'voltage_V': combined_V,
    'f_after_cal_Hz': combined_f_after_cal,
    'weak_baseline_Hz': combined_weak_base,
    'residual_final_Hz': combined_residual,
    'valid_region': combined_valid.astype(int)
})
df_output.to_csv(output_csv, index=False)
print(f"  Saved: {output_csv}")

# Save to TXT (voltage;residual format)
output_txt = os.path.join(output_dir, 'residual_final.txt')
with open(output_txt, 'w') as f:
    f.write("% Weak baseline removed (final residual)\n")
    f.write("% Voltage (V); Residual Frequency (Hz)\n")
    for v, res in zip(combined_V, combined_residual):
        f.write(f"{v};{res}\n")
print(f"  Saved: {output_txt}")

# Save processing parameters
params_file = os.path.join(output_dir, 'processing_parameters.txt')
with open(params_file, 'w') as f:
    f.write("WEAK BASELINE REMOVAL PARAMETERS\n")
    f.write("=" * 40 + "\n\n")
    f.write(f"Smoothing scale: {smoothing_scale_V} V\n")
    f.write(f"Edge exclusion: {edge_exclusion_V} V\n")
    f.write(f"Valid voltage range: {V_min_valid:.1f} to {V_max_valid:.1f} V\n\n")
    f.write("Statistics (valid regions only):\n")
    f.write(f"  Forward residual - Std: {np.std(residual_fwd[valid_mask_fwd]):.2f} Hz\n")
    f.write(f"  Backward residual - Std: {np.std(residual_bwd[valid_mask_bwd]):.2f} Hz\n")
print(f"  Saved: {params_file}")

# Step 6: Create plots
print("\n[6] Creating plots...")

# Decimate data for plotting
print("  Decimating data for efficient plotting...")
V_fwd_plot, f_fwd_plot = decimate_for_plotting(V_fwd, f_fwd)
V_fwd_plot2, weak_fwd_plot = decimate_for_plotting(V_fwd, weak_base_fwd)
V_fwd_plot3, res_fwd_plot = decimate_for_plotting(V_fwd, residual_fwd)

V_bwd_plot, f_bwd_plot = decimate_for_plotting(V_bwd, f_bwd)
V_bwd_plot2, weak_bwd_plot = decimate_for_plotting(V_bwd, weak_base_bwd)
V_bwd_plot3, res_bwd_plot = decimate_for_plotting(V_bwd, residual_bwd)

# Plot 1: Overview - f_after_cal, weak_baseline, and residual
fig, axes = plt.subplots(3, 1, figsize=(12, 12))

# Plot 1a: f_after_cal vs V
ax = axes[0]
ax.plot(V_fwd_plot, f_fwd_plot, 'b-', linewidth=1, alpha=0.7, label='Forward')
ax.plot(V_bwd_plot, f_bwd_plot, 'r-', linewidth=1, alpha=0.7, label='Backward')
ax.axvline(x=V_min_valid, color='gray', linestyle='--', linewidth=1, alpha=0.5, label='Valid region')
ax.axvline(x=V_max_valid, color='gray', linestyle='--', linewidth=1, alpha=0.5)
ax.set_xlabel('Voltage (V)', fontsize=Lfont)
ax.set_ylabel('Frequency (Hz)', fontsize=Lfont)
ax.set_title('After Calibration Correction (f_after_cal)', fontsize=Lfont)
ax.legend(fontsize=12)
ax.grid(True, alpha=0.3)
ax.tick_params(axis='both', which='major', labelsize=Lfont - 2)

# Plot 1b: Weak baseline vs V
ax = axes[1]
ax.plot(V_fwd_plot2, weak_fwd_plot, 'b-', linewidth=2, label='Forward')
ax.plot(V_bwd_plot2, weak_bwd_plot, 'r-', linewidth=2, label='Backward')
ax.axvline(x=V_min_valid, color='gray', linestyle='--', linewidth=1, alpha=0.5)
ax.axvline(x=V_max_valid, color='gray', linestyle='--', linewidth=1, alpha=0.5)
ax.set_xlabel('Voltage (V)', fontsize=Lfont)
ax.set_ylabel('Frequency (Hz)', fontsize=Lfont)
ax.set_title(f'Weak Baseline ({smoothing_scale_V} V smoothing)', fontsize=Lfont)
ax.legend(fontsize=12)
ax.grid(True, alpha=0.3)
ax.tick_params(axis='both', which='major', labelsize=Lfont - 2)

# Plot 1c: Residual vs V
ax = axes[2]
ax.plot(V_fwd_plot3, res_fwd_plot, 'b-', linewidth=1, alpha=0.7, label='Forward')
ax.plot(V_bwd_plot3, res_bwd_plot, 'r-', linewidth=1, alpha=0.7, label='Backward')
ax.axvline(x=V_min_valid, color='gray', linestyle='--', linewidth=1, alpha=0.5)
ax.axvline(x=V_max_valid, color='gray', linestyle='--', linewidth=1, alpha=0.5)
ax.axhline(y=0, color='k', linestyle='-', linewidth=1, alpha=0.3)
ax.set_xlabel('Voltage (V)', fontsize=Lfont)
ax.set_ylabel('Frequency (Hz)', fontsize=Lfont)
ax.set_title('Final Residual (f_after_cal - weak_baseline)', fontsize=Lfont)
ax.legend(fontsize=12)
ax.grid(True, alpha=0.3)
ax.tick_params(axis='both', which='major', labelsize=Lfont - 2)

plt.tight_layout()
overview_plot_file = os.path.join(output_dir, 'overview_plot.png')
plt.savefig(overview_plot_file, dpi=150)
print(f"  Saved: {overview_plot_file}")

# Plot 2: Zoom plot (example: 34-36 V with ±10 Hz limits)
zoom_V_min = 34
zoom_V_max = 36
zoom_y_limit = 10

fig, ax = plt.subplots(figsize=(10, 6))

# Filter data for zoom region
zoom_mask_fwd = (V_fwd >= zoom_V_min) & (V_fwd <= zoom_V_max)
zoom_mask_bwd = (V_bwd >= zoom_V_min) & (V_bwd <= zoom_V_max)

if np.sum(zoom_mask_fwd) > 0:
    V_zoom_fwd, res_zoom_fwd = decimate_for_plotting(
        V_fwd[zoom_mask_fwd], residual_fwd[zoom_mask_fwd], max_points=10000)
    ax.plot(V_zoom_fwd, res_zoom_fwd, 'b-', linewidth=1.5, alpha=0.8, label='Forward')

if np.sum(zoom_mask_bwd) > 0:
    V_zoom_bwd, res_zoom_bwd = decimate_for_plotting(
        V_bwd[zoom_mask_bwd], residual_bwd[zoom_mask_bwd], max_points=10000)
    ax.plot(V_zoom_bwd, res_zoom_bwd, 'r-', linewidth=1.5, alpha=0.8, label='Backward')

ax.axhline(y=0, color='k', linestyle='-', linewidth=1, alpha=0.3)
ax.set_xlabel('Voltage (V)', fontsize=Lfont)
ax.set_ylabel('Residual Frequency (Hz)', fontsize=Lfont)
ax.set_title(f'Zoom: {zoom_V_min}-{zoom_V_max} V', fontsize=Lfont)
ax.set_xlim(zoom_V_min, zoom_V_max)
ax.set_ylim(-zoom_y_limit, zoom_y_limit)
ax.legend(fontsize=12)
ax.grid(True, alpha=0.3)
ax.tick_params(axis='both', which='major', labelsize=Lfont - 2)

plt.tight_layout()
zoom_plot_file = os.path.join(output_dir, 'zoom_plot_34-36V.png')
plt.savefig(zoom_plot_file, dpi=150)
print(f"  Saved: {zoom_plot_file}")

# Plot 3: Separate forward and backward in one figure
fig, axes = plt.subplots(2, 1, figsize=(12, 10))

# Forward sweep
ax = axes[0]
ax.plot(V_fwd_plot, f_fwd_plot, 'b-', linewidth=1, alpha=0.4, label='f_after_cal')
ax.plot(V_fwd_plot2, weak_fwd_plot, 'g-', linewidth=2, label='Weak baseline')
ax.plot(V_fwd_plot3, res_fwd_plot, 'purple', linewidth=1, alpha=0.7, label='Residual')
ax.axvline(x=V_min_valid, color='gray', linestyle='--', linewidth=1, alpha=0.5)
ax.axvline(x=V_max_valid, color='gray', linestyle='--', linewidth=1, alpha=0.5)
ax.axhline(y=0, color='k', linestyle='-', linewidth=1, alpha=0.3)
ax.set_xlabel('Voltage (V)', fontsize=Lfont)
ax.set_ylabel('Frequency (Hz)', fontsize=Lfont)
ax.set_title('Forward Sweep (0→max V)', fontsize=Lfont)
ax.legend(fontsize=12)
ax.grid(True, alpha=0.3)
ax.tick_params(axis='both', which='major', labelsize=Lfont - 2)

# Backward sweep
ax = axes[1]
ax.plot(V_bwd_plot, f_bwd_plot, 'r-', linewidth=1, alpha=0.4, label='f_after_cal')
ax.plot(V_bwd_plot2, weak_bwd_plot, 'g-', linewidth=2, label='Weak baseline')
ax.plot(V_bwd_plot3, res_bwd_plot, 'purple', linewidth=1, alpha=0.7, label='Residual')
ax.axvline(x=V_min_valid, color='gray', linestyle='--', linewidth=1, alpha=0.5)
ax.axvline(x=V_max_valid, color='gray', linestyle='--', linewidth=1, alpha=0.5)
ax.axhline(y=0, color='k', linestyle='-', linewidth=1, alpha=0.3)
ax.set_xlabel('Voltage (V)', fontsize=Lfont)
ax.set_ylabel('Frequency (Hz)', fontsize=Lfont)
ax.set_title('Backward Sweep (max→0 V)', fontsize=Lfont)
ax.legend(fontsize=12)
ax.grid(True, alpha=0.3)
ax.tick_params(axis='both', which='major', labelsize=Lfont - 2)

plt.tight_layout()
separate_plot_file = os.path.join(output_dir, 'separate_sweeps_plot.png')
plt.savefig(separate_plot_file, dpi=150)
print(f"  Saved: {separate_plot_file}")

print("\n" + "=" * 60)
print("WEAK BASELINE REMOVAL COMPLETE")
print("=" * 60)
print(f"Output directory: {output_dir}")
print("\nNext steps:")
print("  - Review residual_final.txt for Barkhausen event detection")
print("  - Check zoom plots for step-like features (~5 Hz)")
print("  - Valid region for analysis: {:.1f} to {:.1f} V".format(V_min_valid, V_max_valid))

plt.show()

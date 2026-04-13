import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import fft
import os


# Plot limits - adjust these to cut the data
xmin = None
xmax = 0
ymin = None  # Set to None for auto-scaling, or specify a value
ymax = None  # Set to None for auto-scaling, or specify a value
Lfont = 20  # Label font size
y_unit = 'Hz'  # Options: 'auto', 'Hz', 'kHz', 'MHz' - Set which unit to display on y-axis
y_decimals = 0  # Number of decimal places to show on y-axis
use_offset = True  # Set to True to subtract base MHz and show offset label, False to show full values
bins = 10.0  # Bin size in seconds for averaging
base_freq_mhz = 9.879  # Get MHz value as integer
show_raw_data = True  # Set to False to hide raw data and only show averaged data

# Noise subtraction settings
subtract_noise = False  # Set to True to enable noise subtraction
use_entire_range = False  # Set to True to analyze periodicity in entire visible range, False to use noise_xmin/xmax only
noise_xmin = -33000  # Start of noise reference region (only used if use_entire_range=False)
noise_xmax = 0  # End of noise reference region (only used if use_entire_range=False)
n_frequencies_to_remove = 100  # Number of dominant noise frequencies to remove (try 50-500 for smoother results)

# Outlier removal settings
remove_outliers = False  # Set to True to remove large spikes/dips
outlier_window = 500  # Window size for rolling statistics (in data points)
outlier_threshold = 3.0  # Number of standard deviations to consider as outlier

# Deviation clamping settings
clamp_deviations = False  # Set to True to limit deviations in stable region
clamp_time_start = -31420  # Time after which to apply clamping (in seconds)
clamp_max_deviation = 50.0  # Maximum allowed deviation in Hz from baseline
clamp_use_trend = True  # Set to True to follow trend, False for horizontal baseline
clamp_trend_degree = 1  # Polynomial degree for trend (1=linear, 2=quadratic, etc.)

# Smoothing for clamped region
smooth_clamped_region = False  # Set to True to apply additional smoothing to clamped region
smooth_window = 200000  # Window size for moving average smoothing (in data points)

# Export settings
export_processed_data = True  # Set to True to export processed data to txt file

# Read the data file'
data_file = '/Users/vladkovtunovych/exchangefolder/calibration/HZ_voltage/meas_plotter_filtered2.txt'

# Skip the header lines (lines starting with %)
time_data = []
frequency_data = []

with open(data_file, 'r') as f:
    for line in f:
        if line.startswith('%'):
            continue
        if line.strip():  # Skip empty lines
            parts = line.strip().split(';')
            if len(parts) == 2:
                time_data.append(float(parts[0]))
                frequency_data.append(float(parts[1]))

# Convert to numpy arrays
time_data = np.array(time_data)
frequency_data = np.array(frequency_data)

# Noise subtraction (if enabled)
if subtract_noise:
    # Determine which region to use for FFT analysis
    if use_entire_range:
        # Use entire dataset for FFT analysis
        analysis_mask = (time_data >= xmin) & (time_data <= xmax)
        analysis_time = time_data[analysis_mask]
        analysis_freq = frequency_data[analysis_mask]
        region_desc = f"entire visible range ({xmin} to {xmax} s)"
    else:
        # Use specified noise reference region
        analysis_mask = (time_data >= noise_xmin) & (time_data <= noise_xmax)
        analysis_time = time_data[analysis_mask]
        analysis_freq = frequency_data[analysis_mask]
        region_desc = f"noise region ({noise_xmin} to {noise_xmax} s)"
    
    if len(analysis_freq) > 10:
        # Sort analysis data by time to ensure even spacing
        sort_idx = np.argsort(analysis_time)
        analysis_time_sorted = analysis_time[sort_idx]
        analysis_freq_sorted = analysis_freq[sort_idx]
        
        # Calculate sampling rate from analysis region
        dt = np.median(np.diff(analysis_time_sorted))
        sampling_rate = 1.0 / dt
        
        # Perform FFT on analysis region
        analysis_fft = fft.rfft(analysis_freq_sorted)
        analysis_freqs = fft.rfftfreq(len(analysis_freq_sorted), dt)
        analysis_power = np.abs(analysis_fft) ** 2
        
        # Find dominant frequencies (exclude DC component)
        dominant_indices = np.argsort(analysis_power[1:])[-n_frequencies_to_remove:] + 1
        dominant_freqs = analysis_freqs[dominant_indices]
        
        print(f"FFT-based periodicity removal:")
        print(f"  Analysis region: {region_desc} ({len(analysis_freq)} points)")
        print(f"  Sampling rate: {sampling_rate:.4f} Hz (dt: {dt:.2f} s)")
        print(f"  Removing {n_frequencies_to_remove} dominant frequencies:")
        for i, freq_hz in enumerate(sorted(dominant_freqs)[:10]):  # Show first 10
            period_s = 1.0 / freq_hz if freq_hz > 0 else np.inf
            print(f"    {i+1}. {freq_hz:.6f} Hz (period: {period_s:.1f} s)")
        if n_frequencies_to_remove > 10:
            print(f"    ... and {n_frequencies_to_remove - 10} more")
        
        # Sort all data by time
        all_sort_idx = np.argsort(time_data)
        time_data_sorted = time_data[all_sort_idx]
        frequency_data_sorted = frequency_data[all_sort_idx]
        
        # Reconstruct periodic pattern for all data points
        all_periodic_model = np.zeros_like(frequency_data_sorted)
        for idx in dominant_indices:
            amplitude = np.abs(analysis_fft[idx]) / len(analysis_freq_sorted) * 2
            phase = np.angle(analysis_fft[idx])
            freq_hz = analysis_freqs[idx]
            all_periodic_model += amplitude * np.cos(2 * np.pi * freq_hz * time_data_sorted + phase)
        
        # Subtract periodic model from all data
        frequency_data_cleaned = frequency_data_sorted - all_periodic_model
        
        # Restore original order
        restore_order = np.argsort(all_sort_idx)
        frequency_data = frequency_data_cleaned[restore_order]
        
        print(f"  Periodicity removed from all {len(frequency_data)} data points")
    else:
        print("Warning: Not enough data points in analysis region for FFT")

# Outlier removal (if enabled)
if remove_outliers:
    # Sort data by time for rolling statistics
    sort_idx = np.argsort(time_data)
    time_sorted = time_data[sort_idx]
    freq_sorted = frequency_data[sort_idx]
    
    # Convert to pandas for rolling calculations
    df_temp = pd.DataFrame({'time': time_sorted, 'frequency': freq_sorted})
    
    # Calculate rolling mean and std
    rolling_mean = df_temp['frequency'].rolling(window=outlier_window, center=True, min_periods=1).mean()
    rolling_std = df_temp['frequency'].rolling(window=outlier_window, center=True, min_periods=1).std()
    
    # Identify outliers
    deviation = np.abs(df_temp['frequency'] - rolling_mean)
    outlier_mask = deviation > (outlier_threshold * rolling_std)
    
    n_outliers = outlier_mask.sum()
    if n_outliers > 0:
        print(f"\nOutlier removal:")
        print(f"  Window size: {outlier_window} points")
        print(f"  Threshold: {outlier_threshold} standard deviations")
        print(f"  Found {n_outliers} outliers ({100*n_outliers/len(freq_sorted):.2f}% of data)")
        
        # Replace outliers with rolling mean
        freq_cleaned = freq_sorted.copy()
        freq_cleaned[outlier_mask] = rolling_mean[outlier_mask]
        
        # Restore original order
        restore_order = np.argsort(sort_idx)
        frequency_data = freq_cleaned[restore_order]
        
        print(f"  Outliers replaced with local rolling mean")
    else:
        print(f"\nOutlier removal: No outliers found")

# Deviation clamping (if enabled)
if clamp_deviations:
    # Find data in the stable region (after clamp_time_start)
    stable_mask = time_data >= clamp_time_start
    stable_time = time_data[stable_mask]
    stable_freq = frequency_data[stable_mask]
    
    if len(stable_freq) > 0:
        print(f"\nDeviation clamping:")
        print(f"  Baseline calculated from data after {clamp_time_start} s only")
        print(f"  Stable region has {len(stable_freq)} points")
        
        if clamp_use_trend:
            # Fit polynomial trend to stable region
            trend_coeffs = np.polyfit(stable_time, stable_freq, clamp_trend_degree)
            trend_poly = np.poly1d(trend_coeffs)
            
            # Calculate baseline as the trend for each point in stable region
            baseline_stable = trend_poly(stable_time)
            
            trend_type = "linear" if clamp_trend_degree == 1 else f"polynomial (degree {clamp_trend_degree})"
            print(f"  Using {trend_type} trend as baseline")
            if clamp_trend_degree == 1:
                slope = trend_coeffs[0]
                print(f"  Trend slope: {slope:.6f} Hz/s")
        else:
            # Use constant median as baseline
            baseline_value = np.median(stable_freq)
            baseline_stable = np.full_like(stable_freq, baseline_value)
            print(f"  Using horizontal baseline (median): {baseline_value:.2f} Hz")
        
        # Clamp deviations in stable region only
        clamped_freq = frequency_data.copy()
        deviation_from_baseline = stable_freq - baseline_stable
        
        # Apply clamping: limit to ±clamp_max_deviation
        clamped_deviation = np.clip(deviation_from_baseline, -clamp_max_deviation, clamp_max_deviation)
        clamped_freq[stable_mask] = baseline_stable + clamped_deviation
        
        # Count how many points were clamped
        n_clamped = np.sum(np.abs(deviation_from_baseline) > clamp_max_deviation)
        
        print(f"  Max allowed deviation: ±{clamp_max_deviation} Hz from baseline")
        print(f"  Points clamped: {n_clamped} ({100*n_clamped/len(stable_freq):.2f}% of stable region)")
        
        # Update frequency data
        frequency_data = clamped_freq
        
        # Apply smoothing to clamped region if enabled
        if smooth_clamped_region:
            # Sort data in clamped region by time for proper smoothing
            stable_idx = np.where(stable_mask)[0]
            sort_order = np.argsort(time_data[stable_mask])
            stable_idx_sorted = stable_idx[sort_order]
            
            # Apply moving average to clamped region
            df_smooth = pd.DataFrame({'freq': frequency_data[stable_idx_sorted]})
            smoothed = df_smooth['freq'].rolling(window=smooth_window, center=True, min_periods=1).mean()
            
            # Update the clamped region with smoothed values
            frequency_data[stable_idx_sorted] = smoothed.values
            
            print(f"\nSmoothing applied to clamped region:")
            print(f"  Window size: {smooth_window} points")
            print(f"  Method: Moving average")
    else:
        print(f"\nWarning: No data points found after {clamp_time_start} s for clamping")

# Export processed data (if enabled)
if export_processed_data:
    # Generate output filename by adding _FFT before extension
    base_name = os.path.splitext(data_file)[0]
    extension = os.path.splitext(data_file)[1]
    output_file = f"{base_name}_FFT{extension}"
    
    # Export all processed data (not just visible range)
    with open(output_file, 'w') as f:
        # Write header
        f.write("% Time (s);Frequency (Hz)\n")
        f.write("% Processed with FFT noise removal, outlier removal, clamping, and smoothing\n")
        
        # Write data
        for t, freq in zip(time_data, frequency_data):
            f.write(f"{t};{freq}\n")
    
    print(f"\nProcessed data exported to: {output_file}")
    print(f"  Total points exported: {len(time_data)}")

# Filter data for the x-axis range
mask = (time_data >= xmin) & (time_data <= xmax)

# Add y-axis filtering if limits are specified
if ymin is not None:
    mask = mask & (frequency_data >= ymin)
if ymax is not None:
    mask = mask & (frequency_data <= ymax)

filtered_time = time_data[mask]
filtered_frequency = frequency_data[mask]

# Calculate average every half second
df = pd.DataFrame({'time': filtered_time, 'frequency': filtered_frequency})
df = df.sort_values('time')

# Create 0.5 second bins
bin_edges = np.arange(df['time'].min(), df['time'].max() + bins, bins)
df['time_bin'] = pd.cut(df['time'], bins=bin_edges, labels=False, include_lowest=True)

# Calculate average for each bin
averaged = df.groupby('time_bin').agg({
    'time': 'mean',
    'frequency': 'mean'
}).reset_index(drop=True)

# Create the plot
plt.figure(figsize=(8, 6))

# Calculate offset if needed
if use_offset:
    # Determine which frequency values to use for base calculation
    if ymin is not None and ymax is not None:
        freq_for_base = np.array([ymin, ymax])
    else:
        freq_for_base = filtered_frequency
    
    # Calculate the base frequency (in MHz) for offset display
    
    base_freq_hz = base_freq_mhz * 1e6  # Convert back to Hz
    
    # Apply offset
    filtered_frequency_offset = filtered_frequency - base_freq_hz
    averaged_frequency_offset = averaged['frequency'] - base_freq_hz
else:
    # No offset
    filtered_frequency_offset = filtered_frequency
    averaged_frequency_offset = averaged['frequency']

# Determine the range of frequencies to choose appropriate unit
if ymin is not None and ymax is not None:
    freq_range = ymax - ymin
else:
    freq_range = filtered_frequency_offset.max() - filtered_frequency_offset.min()

# Automatically select unit based on range or manual selection
if y_unit == 'auto':
    if freq_range >= 1e6:  # Range is >= 1 MHz
        freq_unit = 'MHz'
        freq_scale = 1e6
    elif freq_range >= 1e3:  # Range is >= 1 kHz
        freq_unit = 'kHz'
        freq_scale = 1e3
    else:  # Range is < 1 kHz
        freq_unit = 'Hz'
        freq_scale = 1
elif y_unit == 'Hz':
    freq_unit = 'Hz'
    freq_scale = 1
elif y_unit == 'kHz':
    freq_unit = 'kHz'
    freq_scale = 1e3
elif y_unit == 'MHz':
    freq_unit = 'MHz'
    freq_scale = 1e6

# Scale the data for plotting
filtered_frequency_scaled = filtered_frequency_offset / freq_scale
averaged_frequency_scaled = averaged_frequency_offset / freq_scale

if show_raw_data:
    plt.plot(filtered_time, filtered_frequency_scaled, linewidth=2, alpha=0.5, label='Raw data')
plt.plot(averaged['time'], averaged_frequency_scaled, linewidth=2, color='red', label=f'Average ({bins}s bins)')

plt.xlabel('Time (s)', fontsize=Lfont)
plt.ylabel(f'Frequency ({freq_unit})', fontsize=Lfont)
plt.title('Frequency vs Time', fontsize=Lfont)
plt.grid(True, alpha=0.3)
plt.xlim(xmin, xmax)

# Set y-axis limits with scaling
if ymin is not None and ymax is not None:
    if use_offset:
        plt.ylim((ymin - base_freq_hz) / freq_scale, (ymax - base_freq_hz) / freq_scale)
    else:
        plt.ylim(ymin / freq_scale, ymax / freq_scale)
else:
    plt.ylim(filtered_frequency_scaled.min(), filtered_frequency_scaled.max())

# Format y-axis to show specified decimal places
ax = plt.gca()
ax.ticklabel_format(style='plain', axis='y', useOffset=False)
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.{y_decimals}f}"))

# Add offset text in top left corner if offset is enabled
if use_offset:
    offset_text = f'+{base_freq_mhz} MHz'
    plt.text(0.02, 0.98, offset_text, transform=ax.transAxes, 
             fontsize=Lfont, verticalalignment='top',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

plt.legend(loc='best', fontsize=14)
plt.tick_params(axis='both', which='major', labelsize=Lfont - 2)
plt.tight_layout()

# Display statistics for filtered data
mean_freq = np.mean(filtered_frequency)
std_freq = np.std(filtered_frequency)
print(f"Statistics for visible range ({xmin} to {xmax} s):")
print(f"Mean Frequency: {mean_freq:.2f} Hz")
print(f"Std Deviation: {std_freq:.2f} Hz")
print(f"Min Frequency: {filtered_frequency.min():.2f} Hz")
print(f"Max Frequency: {filtered_frequency.max():.2f} Hz")
print(f"Data points in range: {len(filtered_time)}")
print(f"Display unit: {freq_unit} (range: {freq_range:.2f} Hz)")
if use_offset:
    print(f"Base frequency (offset): {base_freq_mhz} MHz ({base_freq_hz:.0f} Hz)")

plt.show()

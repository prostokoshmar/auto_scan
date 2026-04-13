import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import interpolate
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
import os
from datetime import datetime

# =====================================================
# CONFIGURATION SETTINGS
# =====================================================

# Input/Output settings
input_file = '/Users/vladkovtunovych/Downloads/meas_plotter_20251115_195714.txt'
output_dir = '/Users/vladkovtunovych/Downloads'  # Same folder as script
output_prefix = 'linearized'  # Prefix for output files

# Data filtering settings
xmin = -3600
xmax = 0
ymin = None  # Set to None for auto-scaling, or specify a value
ymax = None  # Set to None for auto-scaling, or specify a value

# Linearization settings
linearization_method = 'preserve_small_deviations'  # Options: 'none', 'linear_detrend', 'polynomial_detrend', 'moving_average_detrend', 'force_linear', 'preserve_small_deviations'
polynomial_degree = 2  # For polynomial detrending (1=linear, 2=quadratic, 3=cubic, etc.)
moving_window = 100  # Window size for moving average detrending
max_deviation = 5.0  # Maximum allowed deviation from smooth trend (Hz)
smoothing_window = 200  # Window for determining the smooth trend
max_deviation_hz = 5.0  # Maximum allowed deviation from smooth trend (Hz)
smooth_window = 200  # Window size for smoothing filter

# Averaging settings
bins = 10.0  # Bin size in seconds for averaging
apply_averaging = True  # Whether to apply averaging

# Plot settings
create_plots = True  # Whether to create and save plots
show_original = True  # Show original data alongside linearized data
show_trend = True  # Show the trend that was removed
Lfont = 16  # Label font size
base_freq_mhz = 9.883  # Base frequency for offset display
use_offset = True  # Use offset display

# =====================================================
# LINEARIZATION FUNCTIONS
# =====================================================

def linear_detrend(time, frequency):
    """Remove linear trend from the data"""
    lr = LinearRegression()
    time_reshaped = time.reshape(-1, 1)
    lr.fit(time_reshaped, frequency)
    
    trend = lr.predict(time_reshaped)
    detrended = frequency - trend + np.mean(frequency)
    
    return detrended, trend

def polynomial_detrend(time, frequency, degree=2):
    """Remove polynomial trend from the data"""
    poly_features = PolynomialFeatures(degree=degree)
    time_poly = poly_features.fit_transform(time.reshape(-1, 1))
    
    lr = LinearRegression()
    lr.fit(time_poly, frequency)
    
    trend = lr.predict(time_poly)
    detrended = frequency - trend + np.mean(frequency)
    
    return detrended, trend

def moving_average_detrend(time, frequency, window=100):
    """Remove moving average trend from the data"""
    df_temp = pd.DataFrame({'time': time, 'freq': frequency}).sort_values('time')
    trend = df_temp['freq'].rolling(window=window, center=True).mean()
    
    trend = trend.fillna(method='bfill').fillna(method='ffill')
    detrended = frequency - trend.values + np.mean(frequency)
    
    return detrended, trend.values

def force_linear(time, frequency):
    """Force the data to follow a linear trend"""
    lr = LinearRegression()
    time_reshaped = time.reshape(-1, 1)
    lr.fit(time_reshaped, frequency)
    
    linear_freq = lr.predict(time_reshaped)
    trend = frequency - linear_freq
    
    return linear_freq, trend

def preserve_small_deviations(time, frequency, max_dev=5.0, window=200):
    """Preserve small deviations while removing large trends"""
    # Create a smooth baseline using a large window moving average
    df_temp = pd.DataFrame({'time': time, 'freq': frequency}).sort_values('time')
    smooth_baseline = df_temp['freq'].rolling(window=window, center=True).mean()
    smooth_baseline = smooth_baseline.fillna(method='bfill').fillna(method='ffill')
    
    # Calculate deviations from the smooth baseline
    deviations = frequency - smooth_baseline.values
    
    # Keep small deviations, but limit large ones
    limited_deviations = np.clip(deviations, -max_dev, max_dev)
    
    # Add limited deviations back to a linear trend
    # Fit a linear trend to the smooth baseline for overall direction
    lr = LinearRegression()
    time_reshaped = time.reshape(-1, 1)
    lr.fit(time_reshaped, smooth_baseline.values)
    linear_trend = lr.predict(time_reshaped)
    
    # Combine linear trend with limited deviations
    linearized = linear_trend + limited_deviations
    
    # The "trend" we removed is the difference between original and result
    trend = frequency - linearized
    
    return linearized, trend

def constrained_smooth(time, frequency, max_dev=5.0):
    """Create smooth data with maximum deviation constraint"""
    # Start with a polynomial fit for the overall trend
    poly_features = PolynomialFeatures(degree=3)
    time_poly = poly_features.fit_transform(time.reshape(-1, 1))
    lr = LinearRegression()
    lr.fit(time_poly, frequency)
    smooth_trend = lr.predict(time_poly)
    
    # Calculate deviations from smooth trend
    deviations = frequency - smooth_trend
    
    # Limit deviations to maximum allowed
    limited_deviations = np.clip(deviations, -max_dev, max_dev)
    
    # Apply smoothing to the limited deviations to make them more natural
    df_temp = pd.DataFrame({'dev': limited_deviations})
    smoothed_dev = df_temp['dev'].rolling(window=20, center=True).mean()
    smoothed_dev = smoothed_dev.fillna(method='bfill').fillna(method='ffill')
    
    # Combine smooth trend with smoothed limited deviations
    linearized = smooth_trend + smoothed_dev.values
    
    trend = frequency - linearized
    return linearized, trend

# =====================================================
# MAIN PROCESSING
# =====================================================

def process_frequency_data():
    """Main function to process and linearize frequency data"""
    
    print(f"Processing frequency data with method: {linearization_method}")
    print(f"Input file: {input_file}")
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Read the data file
    time_data = []
    frequency_data = []
    
    try:
        with open(input_file, 'r') as f:
            for line in f:
                if line.startswith('%'):
                    continue
                if line.strip():  # Skip empty lines
                    parts = line.strip().split(';')
                    if len(parts) == 2:
                        time_data.append(float(parts[0]))
                        frequency_data.append(float(parts[1]))
    except FileNotFoundError:
        print(f"Error: Could not find input file {input_file}")
        return
    except Exception as e:
        print(f"Error reading file: {e}")
        return
    
    # Convert to numpy arrays
    time_data = np.array(time_data)
    frequency_data = np.array(frequency_data)
    
    print(f"Loaded {len(time_data)} data points")
    
    # Filter data for the specified range
    mask = (time_data >= xmin) & (time_data <= xmax)
    
    if ymin is not None:
        mask = mask & (frequency_data >= ymin)
    if ymax is not None:
        mask = mask & (frequency_data <= ymax)
    
    filtered_time = time_data[mask]
    filtered_frequency = frequency_data[mask]
    
    print(f"After filtering: {len(filtered_time)} data points in range [{xmin}, {xmax}]")
    
    if len(filtered_time) == 0:
        print("Error: No data points in the specified range")
        return
    
    # Apply linearization
    linearized_frequency = filtered_frequency.copy()
    trend_data = np.zeros_like(filtered_frequency)
    
    if linearization_method == 'linear_detrend':
        linearized_frequency, trend_data = linear_detrend(filtered_time, filtered_frequency)
    elif linearization_method == 'polynomial_detrend':
        linearized_frequency, trend_data = polynomial_detrend(filtered_time, filtered_frequency, polynomial_degree)
    elif linearization_method == 'moving_average_detrend':
        linearized_frequency, trend_data = moving_average_detrend(filtered_time, filtered_frequency, moving_window)
    elif linearization_method == 'force_linear':
        linearized_frequency, trend_data = force_linear(filtered_time, filtered_frequency)
    elif linearization_method == 'preserve_small_deviations':
        linearized_frequency, trend_data = preserve_small_deviations(filtered_time, filtered_frequency, max_deviation, smoothing_window)
    elif linearization_method == 'constrained_smooth':
        linearized_frequency, trend_data = constrained_smooth(filtered_time, filtered_frequency, max_deviation)
    
    print(f"Linearization completed using method: {linearization_method}")
    
    # Apply averaging if requested
    if apply_averaging:
        df = pd.DataFrame({'time': filtered_time, 'original': filtered_frequency, 'linearized': linearized_frequency, 'trend': trend_data})
        df = df.sort_values('time')
        
        # Create bins
        bin_edges = np.arange(df['time'].min(), df['time'].max() + bins, bins)
        df['time_bin'] = pd.cut(df['time'], bins=bin_edges, labels=False, include_lowest=True)
        
        # Calculate average for each bin
        averaged = df.groupby('time_bin').agg({
            'time': 'mean',
            'original': 'mean',
            'linearized': 'mean',
            'trend': 'mean'
        }).reset_index(drop=True)
        
        # Use averaged data for output
        output_time = averaged['time'].values
        output_original = averaged['original'].values
        output_linearized = averaged['linearized'].values
        output_trend = averaged['trend'].values
        
        print(f"Data averaged into {len(output_time)} bins of {bins} seconds each")
    else:
        output_time = filtered_time
        output_original = filtered_frequency
        output_linearized = linearized_frequency
        output_trend = trend_data
    
    # Generate timestamp for file naming
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # Save linearized data in same format as original (simple rewrite)
    original_filename = os.path.basename(input_file)
    output_filename = f"linearized_{original_filename}"
    output_file = os.path.join(output_dir, output_filename)
    
    with open(output_file, 'w') as f:
        f.write(f"% Linearized frequency data\n")
        f.write(f"% Method: {linearization_method}\n")
        f.write(f"% Original file: {os.path.basename(input_file)}\n")
        f.write(f"% Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"% Columns: Time(s); Linearized_Frequency(Hz)\n")
        f.write("%\n")
        
        for i in range(len(output_time)):
            f.write(f"{output_time[i]:.6f};{output_linearized[i]:.6f}\n")
    
    print(f"Linearized data saved to: {output_file}")
    
    # Also save a backup with all data for analysis
    backup_file = os.path.join(output_dir, f"backup_{output_filename}")
    with open(backup_file, 'w') as f:
        f.write(f"% Complete linearized frequency data with all columns\n")
        f.write(f"% Method: {linearization_method}\n")
        f.write(f"% Original file: {os.path.basename(input_file)}\n")
        f.write(f"% Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        if apply_averaging:
            f.write(f"% Averaging: {bins} second bins\n")
        f.write(f"% Columns: Time(s); Original_Frequency(Hz); Linearized_Frequency(Hz); Removed_Trend(Hz)\n")
        f.write("%\n")
        
        for i in range(len(output_time)):
            f.write(f"{output_time[i]:.6f};{output_original[i]:.6f};{output_linearized[i]:.6f};{output_trend[i]:.6f}\n")
    
    print(f"Backup data saved to: {backup_file}")
    
    # Create and save plots
    if create_plots:
        create_comparison_plots(filtered_time, filtered_frequency, linearized_frequency, trend_data,
                               output_time, output_original, output_linearized, output_trend, timestamp, output_file)
    
    # Print statistics
    print_statistics(filtered_frequency, linearized_frequency, output_original, output_linearized)
    
    return {
        'main_file': output_file,
        'backup_file': backup_file,
        'stats': {
            'original_mean': np.mean(output_original),
            'original_std': np.std(output_original),
            'linearized_mean': np.mean(output_linearized),
            'linearized_std': np.std(output_linearized),
            'data_points': len(output_time)
        }
    }

def create_comparison_plots(raw_time, raw_original, raw_linearized, raw_trend,
                           proc_time, proc_original, proc_linearized, proc_trend, timestamp, main_output_file):
    """Create comparison plots showing original vs linearized data"""
    
    # Calculate offset if needed
    if use_offset:
        base_freq_hz = base_freq_mhz * 1e6
        raw_original_offset = raw_original - base_freq_hz
        raw_linearized_offset = raw_linearized - base_freq_hz
        proc_original_offset = proc_original - base_freq_hz
        proc_linearized_offset = proc_linearized - base_freq_hz
        ylabel = f'Frequency Offset (Hz) +{base_freq_mhz} MHz'
    else:
        raw_original_offset = raw_original
        raw_linearized_offset = raw_linearized
        proc_original_offset = proc_original
        proc_linearized_offset = proc_linearized
        ylabel = 'Frequency (Hz)'
    
    # Create figure with subplots
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(12, 12))
    
    # Plot 1: Raw data comparison
    ax1.plot(raw_time, raw_original_offset, linewidth=1, alpha=0.5, color='blue', label='Original raw')
    ax1.plot(raw_time, raw_linearized_offset, linewidth=1, alpha=0.7, color='red', label='Linearized raw')
    if show_trend:
        ax1.plot(raw_time, raw_trend, linewidth=1, alpha=0.7, color='orange', linestyle='--', label='Removed trend')
    ax1.set_xlabel('Time (s)', fontsize=Lfont-2)
    ax1.set_ylabel(ylabel, fontsize=Lfont-2)
    ax1.set_title('Raw Data Comparison', fontsize=Lfont)
    ax1.grid(True, alpha=0.3)
    ax1.legend()
    ax1.set_xlim(xmin, xmax)
    
    # Plot 2: Processed data comparison
    ax2.plot(proc_time, proc_original_offset, linewidth=2, color='blue', label='Original processed')
    ax2.plot(proc_time, proc_linearized_offset, linewidth=2, color='red', label='Linearized processed')
    if show_trend:
        ax2.plot(proc_time, proc_trend, linewidth=2, alpha=0.7, color='orange', linestyle='--', label='Removed trend')
    ax2.set_xlabel('Time (s)', fontsize=Lfont-2)
    ax2.set_ylabel(ylabel, fontsize=Lfont-2)
    ax2.set_title(f'Processed Data Comparison ({bins}s bins)', fontsize=Lfont)
    ax2.grid(True, alpha=0.3)
    ax2.legend()
    ax2.set_xlim(xmin, xmax)
    
    # Plot 3: Linearized data only (clean view)
    ax3.plot(proc_time, proc_linearized_offset, linewidth=3, color='green', label='Linearized data')
    ax3.set_xlabel('Time (s)', fontsize=Lfont-2)
    ax3.set_ylabel(ylabel, fontsize=Lfont-2)
    ax3.set_title(f'Linearized Data - {linearization_method.replace("_", " ").title()}', fontsize=Lfont)
    ax3.grid(True, alpha=0.3)
    ax3.legend()
    ax3.set_xlim(xmin, xmax)
    
    plt.tight_layout()
    
    # Save plot
    plot_file = os.path.join(output_dir, f"{output_prefix}_plot_{timestamp}.png")
    plt.savefig(plot_file, dpi=300, bbox_inches='tight')
    
    print(f"Comparison plot saved to: {plot_file}")
    
    # Show plot
    plt.show()

def print_statistics(raw_original, raw_linearized, proc_original, proc_linearized):
    """Print comprehensive statistics"""
    
    print(f"\n{'='*60}")
    print(f"LINEARIZATION STATISTICS")
    print(f"{'='*60}")
    
    print(f"\nRaw Data Statistics:")
    print(f"Original - Mean: {np.mean(raw_original):.2f} Hz, Std: {np.std(raw_original):.2f} Hz")
    print(f"Linearized - Mean: {np.mean(raw_linearized):.2f} Hz, Std: {np.std(raw_linearized):.2f} Hz")
    print(f"Std Reduction: {((np.std(raw_original) - np.std(raw_linearized))/np.std(raw_original)*100):.1f}%")
    
    print(f"\nProcessed Data Statistics:")
    print(f"Original - Mean: {np.mean(proc_original):.2f} Hz, Std: {np.std(proc_original):.2f} Hz")
    print(f"Linearized - Mean: {np.mean(proc_linearized):.2f} Hz, Std: {np.std(proc_linearized):.2f} Hz")
    print(f"Std Reduction: {((np.std(proc_original) - np.std(proc_linearized))/np.std(proc_original)*100):.1f}%")
    
    print(f"\nLinearization Method: {linearization_method}")
    if linearization_method == 'polynomial_detrend':
        print(f"Polynomial Degree: {polynomial_degree}")
    elif linearization_method == 'moving_average_detrend':
        print(f"Moving Window: {moving_window}")
    elif linearization_method == 'constrained_smooth':
        print(f"Max Deviation: {max_deviation_hz} Hz")
        print(f"Smooth Window: {smooth_window}")
        print(f"Max deviation in linearized data: {np.max(np.abs(proc_linearized - np.mean(proc_linearized))):.2f} Hz")
    
    print(f"\nData Points: {len(proc_original)}")
    print(f"Time Range: {xmin} to {xmax} seconds")

# =====================================================
# EXECUTION
# =====================================================

if __name__ == "__main__":
    # Run the main processing function
    result = process_frequency_data()
    
    if result:
        print(f"\n{'='*60}")
        print("PROCESSING COMPLETE!")
        print(f"{'='*60}")
        print(f"Files created in: {output_dir}")
        print(f"- Main linearized file: {os.path.basename(result['main_file'])}")
        print(f"- Backup with all data: {os.path.basename(result['backup_file'])}")
        
        print(f"\nTo use the linearized data in your original plotter:")
        print(f"Change the data_file path to: {result['main_file']}")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import os

# Plot settings
ymin = None  # Set to None for auto-scaling, or specify a value
ymax = None  # Set to None for auto-scaling, or specify a value
Lfont = 20  # Label font size
y_unit = 'Hz'  # Options: 'auto', 'Hz', 'kHz', 'MHz' - Set which unit to display on y-axis
y_decimals = 0  # Number of decimal places to show on y-axis
use_offset = True  # Set to True to subtract base MHz and show offset label, False to show full values
bins = 10.0  # Bin size in seconds for averaging (10s as requested)
base_freq_mhz = 9.883  # Get MHz value as integer

# Selected data files based on timestamps: 175739, 143941, 110017, 122431 (removed 110028)
data_files = [
    '/Users/vladkovtunovych/Downloads/meas_plotter_20251106_175739.txt',
    '/Users/vladkovtunovych/Downloads/meas_plotter_20251107_143941.txt',
    '/Users/vladkovtunovych/Downloads/meas_plotter_20251110_110017.txt',
    '/Users/vladkovtunovych/Downloads/meas_plotter_20251111_122431.txt'
]

def read_data_file(filename):
    """Read data from a measurement file and return time and frequency arrays."""
    time_data = []
    frequency_data = []
    
    if not os.path.exists(filename):
        print(f"Warning: File not found - {filename}")
        return np.array([]), np.array([])
    
    try:
        with open(filename, 'r') as f:
            for line in f:
                if line.startswith('%'):
                    continue
                if line.strip():  # Skip empty lines
                    parts = line.strip().split(';')
                    if len(parts) == 2:
                        time_data.append(float(parts[0]))
                        frequency_data.append(float(parts[1]))
        
        return np.array(time_data), np.array(frequency_data)
    except Exception as e:
        print(f"Error reading {filename}: {e}")
        return np.array([]), np.array([])

def process_data(time_data, frequency_data, xmin, xmax):
    """Process data with filtering and averaging."""
    if len(time_data) == 0:
        return np.array([]), np.array([]), np.array([]), np.array([])
    
    # Filter data for the x-axis range
    mask = (time_data >= xmin) & (time_data <= xmax)
    
    # Add y-axis filtering if limits are specified
    if ymin is not None:
        mask = mask & (frequency_data >= ymin)
    if ymax is not None:
        mask = mask & (frequency_data <= ymax)
    
    filtered_time = time_data[mask]
    filtered_frequency = frequency_data[mask]
    
    if len(filtered_time) == 0:
        return filtered_time, filtered_frequency, np.array([]), np.array([])
    
    # Calculate average every specified time bins
    df = pd.DataFrame({'time': filtered_time, 'frequency': filtered_frequency})
    df = df.sort_values('time')
    
    # Create bins
    bin_edges = np.arange(df['time'].min(), df['time'].max() + bins, bins)
    df['time_bin'] = pd.cut(df['time'], bins=bin_edges, labels=False, include_lowest=True)
    
    # Calculate average for each bin
    averaged = df.groupby('time_bin').agg({
        'time': 'mean',
        'frequency': 'mean'
    }).reset_index(drop=True)
    
    return filtered_time, filtered_frequency, averaged['time'].values, averaged['frequency'].values

# First pass: determine the full x-range from all files
all_time_ranges = []
for data_file in data_files:
    time_data, frequency_data = read_data_file(data_file)
    if len(time_data) > 0:
        all_time_ranges.extend([time_data.min(), time_data.max()])

if len(all_time_ranges) == 0:
    print("No data found in any files!")
    exit()

# Set automatic x-range based on all data
xmin = min(all_time_ranges)
xmax = max(all_time_ranges)
print(f"Automatic x-range: {xmin:.1f} to {xmax:.1f} seconds")

# Create figure with subplots (2x2 square layout)
fig = plt.figure(figsize=(16, 12))
fig.suptitle('LAO strain 70V', fontsize=Lfont+2)

# Define subplot positions: 2x2 grid
subplot_positions = [
    (2, 2, 1),  # Row 1, Col 1
    (2, 2, 2),  # Row 1, Col 2
    (2, 2, 3),  # Row 2, Col 1
    (2, 2, 4)   # Row 2, Col 2
]

# Define colors for each file
colors = ['blue', 'red', 'green', 'orange', 'purple']

all_filtered_frequencies = []
file_labels = []

# Determine frequency unit first (do this only once)
all_freqs = []
for f in data_files:
    t_data, f_data = read_data_file(f)
    if len(f_data) > 0:
        all_freqs.extend(f_data)

if len(all_freqs) > 0:
    all_freqs = np.array(all_freqs)
    if use_offset:
        base_freq_hz = base_freq_mhz * 1e6  # Convert back to Hz
        all_freqs = all_freqs - base_freq_hz
    freq_range = all_freqs.max() - all_freqs.min()
else:
    freq_range = 1000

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

for i, data_file in enumerate(data_files):
    # Extract timestamp from filename for label
    filename = os.path.basename(data_file)
    timestamp = filename.replace('meas_plotter_', '').replace('.txt', '')
    file_labels.append(timestamp)
    
    print(f"Processing {filename}...")
    
    # Read and process data
    time_data, frequency_data = read_data_file(data_file)
    if len(time_data) == 0:
        continue
    
    # Use individual file's time range for each subplot
    file_xmin = time_data.min()
    file_xmax = time_data.max()
        
    filtered_time, filtered_frequency, avg_time, avg_frequency = process_data(time_data, frequency_data, file_xmin, file_xmax)
    
    if len(filtered_time) == 0:
        continue
    
    all_filtered_frequencies.extend(filtered_frequency)
    
    # Calculate offset if needed
    if use_offset:
        base_freq_hz = base_freq_mhz * 1e6  # Convert back to Hz
        filtered_frequency_offset = filtered_frequency - base_freq_hz
        avg_frequency_offset = avg_frequency - base_freq_hz if len(avg_frequency) > 0 else np.array([])
    else:
        filtered_frequency_offset = filtered_frequency
        avg_frequency_offset = avg_frequency
    
    # Scale the data for plotting
    filtered_frequency_scaled = filtered_frequency_offset / freq_scale
    avg_frequency_scaled = avg_frequency_offset / freq_scale if len(avg_frequency_offset) > 0 else np.array([])
    
    # Create subplot with proper positioning
    ax = plt.subplot(subplot_positions[i][0], subplot_positions[i][1], subplot_positions[i][2])
    
    # Plot raw data with transparency
    ax.plot(filtered_time, filtered_frequency_scaled, 
            color=colors[i], linewidth=1, alpha=0.3, label='Raw data')
    
    # Plot averaged data if available
    if len(avg_frequency_scaled) > 0:
        ax.plot(avg_time, avg_frequency_scaled, 
                color=colors[i], linewidth=2, alpha=0.8, 
                label=f'{bins:.0f}s avg')
    
    # Set individual subplot properties
    ax.set_xlabel('Time (s)', fontsize=Lfont-2)
    ax.set_ylabel(f'Frequency ({freq_unit})', fontsize=Lfont-2)
    #ax.set_title(f'File: {timestamp}', fontsize=Lfont-1, fontweight='bold')
    ax.grid(True, alpha=0.3)
    ax.set_xlim(file_xmin, file_xmax)
    
    # Set y-axis limits with scaling for individual file
    if ymin is not None and ymax is not None:
        if use_offset:
            ax.set_ylim((ymin - base_freq_hz) / freq_scale, (ymax - base_freq_hz) / freq_scale)
        else:
            ax.set_ylim(ymin / freq_scale, ymax / freq_scale)
    
    # Format y-axis to show specified decimal places
    ax.ticklabel_format(style='plain', axis='y', useOffset=False)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.{y_decimals}f}"))
    
    # Add offset text in top left corner if offset is enabled
    if use_offset:
        offset_text = f'+{base_freq_mhz} MHz'
        ax.text(0.02, 0.98, offset_text, transform=ax.transAxes, 
                fontsize=Lfont-4, verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    # Add legend to each subplot
    ax.legend(loc='upper right', fontsize=Lfont-6)
    ax.tick_params(axis='both', which='major', labelsize=Lfont-4)

plt.tick_params(axis='both', which='major', labelsize=Lfont - 2)
plt.tight_layout()

# Display statistics for all filtered data
if len(all_filtered_frequencies) > 0:
    all_filtered_frequencies = np.array(all_filtered_frequencies)
    mean_freq = np.mean(all_filtered_frequencies)
    std_freq = np.std(all_filtered_frequencies)
    print(f"\nOverall Statistics for full range ({xmin:.1f} to {xmax:.1f} s):")
    print(f"Mean Frequency: {mean_freq:.2f} Hz")
    print(f"Std Deviation: {std_freq:.2f} Hz")
    print(f"Min Frequency: {all_filtered_frequencies.min():.2f} Hz")
    print(f"Max Frequency: {all_filtered_frequencies.max():.2f} Hz")
    print(f"Total data points: {len(all_filtered_frequencies)}")
    print(f"Display unit: {freq_unit}")
    if use_offset:
        print(f"Base frequency (offset): {base_freq_mhz} MHz ({base_freq_hz:.0f} Hz)")
    print(f"Files processed: {len([f for f in data_files if os.path.exists(f)])}")
    print(f"Bin size: {bins} seconds")

plt.show()
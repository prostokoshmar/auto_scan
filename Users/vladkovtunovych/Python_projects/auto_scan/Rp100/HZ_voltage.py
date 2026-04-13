import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# Plot limits - adjust these to cut the data
xmin = -9000
xmax = 0
ymin = None  # Set to None for auto-scaling, or specify a value
ymax = None  # Set to None for auto-scaling, or specify a value
Lfont = 20  # Label font size
y_unit = 'Hz'  # Options: 'auto', 'Hz', 'kHz', 'MHz' - Set which unit to display on y-axis
y_decimals = 0  # Number of decimal places to show on y-axis
use_offset = True  # Set to True to subtract base MHz and show offset label, False to show full values

# Voltage mapping: define time points and corresponding voltages
# Format: (time_in_seconds, voltage_in_volts)
voltage_map = [
    (-8600, 0),      # Starting point: -950s = 0V
    (-4400, 70),    
    (-4300, 70),
    (-100, 0)
    
]

def time_to_voltage(time_array):
    """
    Convert time values to voltage values using linear interpolation
    between the defined voltage map points.
    """
    times = np.array([point[0] for point in voltage_map])
    voltages = np.array([point[1] for point in voltage_map])
    
    # Use numpy's interp for linear interpolation
    # For times outside the range, it will extrapolate using the edge values
    voltage_array = np.interp(time_array, times, voltages)
    
    return voltage_array

# Read the data file
data_file = '/Users/vladkovtunovych/Downloads/The_measurement_LAO_70V.txt'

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

# Convert time to voltage
voltage_data = time_to_voltage(time_data)

# Filter data for the x-axis range (still using time for filtering)
mask = (time_data >= xmin) & (time_data <= xmax)

# Add y-axis filtering if limits are specified
if ymin is not None:
    mask = mask & (frequency_data >= ymin)
if ymax is not None:
    mask = mask & (frequency_data <= ymax)

filtered_time = time_data[mask]
filtered_voltage = voltage_data[mask]
filtered_frequency = frequency_data[mask]

# Calculate average every half second
df = pd.DataFrame({'time': filtered_time, 'voltage': filtered_voltage, 'frequency': filtered_frequency})
df = df.sort_values('time')

# Create 0.5 second bins
bin_edges = np.arange(df['time'].min(), df['time'].max() + 0.5, 0.5)
df['time_bin'] = pd.cut(df['time'], bins=bin_edges, labels=False, include_lowest=True)

# Calculate average for each bin
averaged = df.groupby('time_bin').agg({
    'time': 'mean',
    'voltage': 'mean',
    'frequency': 'mean'
}).reset_index(drop=True)

# Create the plot
plt.figure(figsize=(12, 6))

# Calculate offset if needed
if use_offset:
    # Determine which frequency values to use for base calculation
    if ymin is not None and ymax is not None:
        freq_for_base = np.array([ymin, ymax])
    else:
        freq_for_base = filtered_frequency
    
    # Calculate the base frequency (in MHz) for offset display
    base_freq_mhz = 9.874  # Get MHz value as integer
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

plt.plot(filtered_voltage, filtered_frequency_scaled, linewidth=2, alpha=0.5, label='Raw data')
plt.plot(averaged['voltage'], averaged_frequency_scaled, linewidth=2, color='red', label='Average (0.5s bins)')

plt.xlabel('Voltage (V)', fontsize=Lfont)
plt.ylabel(f'. Frequency ({freq_unit})', fontsize=Lfont)
plt.title('Calibrtion curve', fontsize=Lfont)
plt.grid(True, alpha=0.3)

# Set x-axis limits based on voltage range
voltage_xmin = time_to_voltage(np.array([xmin]))[0]
voltage_xmax = time_to_voltage(np.array([xmax]))[0]
plt.xlim(voltage_xmin, voltage_xmax)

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
print(f"Statistics for visible range ({xmin} to {xmax} s, {voltage_xmin:.1f} to {voltage_xmax:.1f} V):")
print(f"Mean Frequency: {mean_freq:.2f} Hz")
print(f"Std Deviation: {std_freq:.2f} Hz")
print(f"Min Frequency: {filtered_frequency.min():.2f} Hz")
print(f"Max Frequency: {filtered_frequency.max():.2f} Hz")
print(f"Data points in range: {len(filtered_time)}")
print(f"Display unit: {freq_unit} (range: {freq_range:.2f} Hz)")
if use_offset:
    print(f"Base frequency (offset): {base_freq_mhz} MHz ({base_freq_hz:.0f} Hz)")

plt.show()

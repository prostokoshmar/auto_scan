import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.io import wavfile
from scipy.interpolate import interp1d
import matplotlib.animation as animation
import os
import subprocess

# --- Configuration ---
# Plot limits
xmin = 0  # Minimum voltage
xmax = 70  # Maximum voltage
ymin = None  # Set to a frequency value (Hz) to filter, or None for auto
ymax = None  # Set to a frequency value (Hz) to filter, or None for auto
Lfont = 20
y_unit = 'Hz'
y_decimals = 0
use_offset = True
base_freq_mhz = 9.879
bins = 0.5  # Bin size in voltage (V) for averaging
show_raw_data = False  # Set to False to hide raw data points

# Audio/Video Configuration
DURATION_SEC = 11.0
FPS = 30
AUDIO_SAMPLE_RATE = 44100
MIN_AUDIO_FREQ = 100.0  # Hz
MAX_AUDIO_FREQ = 500.0  # Hz (Adjust this to scale the "120Hz change to 500Hz")
OUTPUT_FILENAME = "frequency_voltage_sonification.mp4"

# --- Data Loading ---
# Update this path to your frequency-voltage txt file
data_file = '/Users/vladkovtunovych/Desktop/auto_scan/Rp100/calibration_output/corrected_data.txt'

voltage_data = []
frequency_data = []

try:
    with open(data_file, 'r') as f:
        for line in f:
            if line.startswith('%') or line.startswith('#'):
                continue
            if line.strip():
                # Try semicolon first, then spaces/tabs
                if ';' in line:
                    parts = line.strip().split(';')
                else:
                    parts = line.strip().split()
                
                if len(parts) >= 2:
                    try:
                        voltage_data.append(float(parts[0]))
                        frequency_data.append(float(parts[1]))
                    except ValueError:
                        continue  # Skip lines that can't be parsed
except FileNotFoundError:
    print(f"Error: File {data_file} not found. Please check the path.")
    # Create dummy data for demonstration if file not found
    print("Generating dummy data for demonstration...")
    voltage_data = np.linspace(0, 70, 1000)
    frequency_data = 9.875e6 + 100 * np.sin(voltage_data / 10)

voltage_data = np.array(voltage_data)
frequency_data = np.array(frequency_data)

if len(voltage_data) == 0:
    print("Error: No data loaded. Check file format.")
    print("Generating dummy data for demonstration...")
    voltage_data = np.linspace(0, 70, 1000)
    frequency_data = 9.875e6 + 100 * np.sin(voltage_data / 10)

print(f"Loaded {len(voltage_data)} data points")
print(f"Voltage range: {voltage_data.min():.2f} to {voltage_data.max():.2f} V")
print(f"Frequency range: {frequency_data.min():.2e} to {frequency_data.max():.2e} Hz")

# Filter data
mask = (voltage_data >= xmin) & (voltage_data <= xmax)
if ymin is not None:
    mask = mask & (frequency_data >= ymin)
if ymax is not None:
    mask = mask & (frequency_data <= ymax)

filtered_voltage = voltage_data[mask]
filtered_frequency = frequency_data[mask]

if len(filtered_voltage) == 0:
    print(f"Error: No data in voltage range {xmin} to {xmax} V")
    print("Using all available data instead...")
    filtered_voltage = voltage_data
    filtered_frequency = frequency_data

print(f"Filtered to {len(filtered_voltage)} data points")

# Separate into forward and backward sweeps
# Assuming forward sweep is increasing voltage, backward is decreasing
# Find the peak voltage point to split
voltage_diff = np.diff(filtered_voltage)
# Find where voltage changes from increasing to decreasing
direction_changes = np.where(voltage_diff[:-1] * voltage_diff[1:] < 0)[0]

if len(direction_changes) > 0:
    split_idx = direction_changes[0] + 1
    forward_voltage = filtered_voltage[:split_idx]
    forward_frequency = filtered_frequency[:split_idx]
    backward_voltage = filtered_voltage[split_idx:]
    backward_frequency = filtered_frequency[split_idx:]
else:
    # If no clear split, check if voltage is generally increasing or decreasing
    if np.mean(voltage_diff) > 0:
        # Mostly increasing - treat as forward only
        forward_voltage = filtered_voltage
        forward_frequency = filtered_frequency
        backward_voltage = np.array([])
        backward_frequency = np.array([])
    else:
        # Mostly decreasing - treat as backward only
        forward_voltage = np.array([])
        forward_frequency = np.array([])
        backward_voltage = filtered_voltage
        backward_frequency = filtered_frequency

# Calculate average every 'bins' volts for both sweeps
def average_data(voltage, freq):
    if len(voltage) == 0:
        return pd.DataFrame(columns=['voltage', 'frequency'])
    df = pd.DataFrame({'voltage': voltage, 'frequency': freq})
    df = df.sort_values('voltage')
    bin_edges = np.arange(df['voltage'].min(), df['voltage'].max() + bins, bins)
    df['voltage_bin'] = pd.cut(df['voltage'], bins=bin_edges, labels=False, include_lowest=True)
    averaged = df.groupby('voltage_bin').agg({
        'voltage': 'mean',
        'frequency': 'mean'
    }).reset_index(drop=True)
    return averaged

forward_avg = average_data(forward_voltage, forward_frequency)
backward_avg = average_data(backward_voltage, backward_frequency)

# Calculate overall average for audio and animation
all_avg = average_data(filtered_voltage, filtered_frequency)

if len(all_avg) == 0:
    print("Error: No data after averaging. Using raw filtered data instead...")
    all_avg = pd.DataFrame({'voltage': filtered_voltage, 'frequency': filtered_frequency})

print(f"Using {len(all_avg)} averaged data points for audio/video")

# --- Audio Generation ---
print("Generating audio...")

# 1. Interpolate frequency data to audio sample rate
num_samples = int(DURATION_SEC * AUDIO_SAMPLE_RATE)
audio_time = np.linspace(0, DURATION_SEC, num_samples)

# Use averaged data for audio
# Map averaged voltage to 0..DURATION_SEC
avg_voltage = all_avg['voltage'].values
avg_freq = all_avg['frequency'].values

if len(avg_voltage) == 0:
    print("Error: Cannot generate audio with no data points.")
    exit(1)

# We need to interpolate the frequency values over the new time axis
# Original voltage is avg_voltage (e.g. 0 to 70)
# We map this range to 0 to DURATION_SEC
norm_voltage = (avg_voltage - avg_voltage.min()) / (avg_voltage.max() - avg_voltage.min())
# Interpolate frequency at these normalized voltage points
# We need to query at audio_time points (which are 0..DURATION_SEC)
# So we normalize audio_time to 0..1 as well
norm_audio_time = audio_time / DURATION_SEC

# Use zero-order hold interpolation (steps)
# 'previous' means the value is held constant from the previous data point
interpolator = interp1d(norm_voltage, avg_freq, kind='previous', fill_value="extrapolate")
interpolated_freq_data = interpolator(norm_audio_time)

# 2. Map frequency data to audible range
# Use logarithmic mapping to make nonlinear changes more audible
freq_min_data = interpolated_freq_data.min()
freq_max_data = interpolated_freq_data.max()

if freq_max_data - freq_min_data == 0:
    audio_freqs = np.full_like(interpolated_freq_data, MIN_AUDIO_FREQ)
else:
    # Logarithmic mapping: log scale makes relative changes more perceptible
    # First normalize to 0-1 range
    normalized = (interpolated_freq_data - freq_min_data) / (freq_max_data - freq_min_data)
    
    # Apply logarithmic scaling in the audio domain
    # This makes steps/changes more audible
    log_min = np.log(MIN_AUDIO_FREQ)
    log_max = np.log(MAX_AUDIO_FREQ)
    audio_freqs = np.exp(log_min + normalized * (log_max - log_min))

# 3. Generate waveform
# Phase integration is needed for changing frequencies
phases = np.cumsum(audio_freqs / AUDIO_SAMPLE_RATE) * 2 * np.pi
audio_waveform = 0.5 * np.sin(phases)  # 0.5 amplitude

# Save audio
wav_filename = "temp_audio_voltage.wav"
wavfile.write(wav_filename, AUDIO_SAMPLE_RATE, (audio_waveform * 32767).astype(np.int16))
print(f"Audio saved to {wav_filename}")

# --- Video Generation ---
print("Generating video...")

# Setup plot
fig, ax = plt.subplots(figsize=(12, 6))

# Calculate offset for plotting
base_freq_hz = base_freq_mhz * 1e6
if use_offset:
    # Apply offset
    forward_frequency_offset = forward_frequency - base_freq_hz if len(forward_frequency) > 0 else np.array([])
    backward_frequency_offset = backward_frequency - base_freq_hz if len(backward_frequency) > 0 else np.array([])
    forward_avg_freq_offset = forward_avg['frequency'] - base_freq_hz if len(forward_avg) > 0 else np.array([])
    backward_avg_freq_offset = backward_avg['frequency'] - base_freq_hz if len(backward_avg) > 0 else np.array([])
    
    # Also offset the all_avg for the moving dot
    all_avg_freq_offset = all_avg['frequency'] - base_freq_hz
    
    plot_freq = filtered_frequency - base_freq_hz
    offset_text = f'+{base_freq_mhz} MHz'
else:
    forward_frequency_offset = forward_frequency if len(forward_frequency) > 0 else np.array([])
    backward_frequency_offset = backward_frequency if len(backward_frequency) > 0 else np.array([])
    forward_avg_freq_offset = forward_avg['frequency'] if len(forward_avg) > 0 else np.array([])
    backward_avg_freq_offset = backward_avg['frequency'] if len(backward_avg) > 0 else np.array([])
    
    all_avg_freq_offset = all_avg['frequency']
    
    plot_freq = filtered_frequency
    offset_text = ""

# Determine unit
freq_range = plot_freq.max() - plot_freq.min()
if y_unit == 'auto':
    if freq_range >= 1e6:
        freq_unit, freq_scale = 'MHz', 1e6
    elif freq_range >= 1e3:
        freq_unit, freq_scale = 'kHz', 1e3
    else:
        freq_unit, freq_scale = 'Hz', 1
else:
    # Simplified for brevity, assuming Hz or auto
    freq_unit, freq_scale = 'Hz', 1

# Scale the data for plotting
forward_frequency_scaled = forward_frequency_offset / freq_scale if len(forward_frequency_offset) > 0 else np.array([])
backward_frequency_scaled = backward_frequency_offset / freq_scale if len(backward_frequency_offset) > 0 else np.array([])
forward_avg_freq_scaled = forward_avg_freq_offset / freq_scale if len(forward_avg) > 0 else np.array([])
backward_avg_freq_scaled = backward_avg_freq_offset / freq_scale if len(backward_avg) > 0 else np.array([])
plot_freq_scaled = plot_freq / freq_scale

# Scale all_avg for the moving dot
all_avg_freq_scaled = all_avg_freq_offset / freq_scale
all_avg_voltage_values = all_avg['voltage'].values

# Plot forward and backward sweeps separately with different colors
if show_raw_data:
    if len(forward_voltage) > 0:
        ax.plot(forward_voltage, forward_frequency_scaled, linewidth=2, alpha=0.15, 
                 color='blue', label='Forward (0→70V)')
    if len(backward_voltage) > 0:
        ax.plot(backward_voltage, backward_frequency_scaled, linewidth=2, alpha=0.15, 
                 color='red', label='Backward (70→0V)')

if len(forward_avg) > 0:
    ax.plot(forward_avg['voltage'], forward_avg_freq_scaled, linewidth=2, 
             color='blue', label='Forward Avg')
if len(backward_avg) > 0:
    ax.plot(backward_avg['voltage'], backward_avg_freq_scaled, linewidth=2, 
             color='red', label='Backward Avg')

# The moving dot
dot, = ax.plot([], [], 'ro', markersize=10, label='Current (Avg)')

ax.set_xlabel('Voltage (V)', fontsize=Lfont)
ax.set_ylabel(f'Frequency ({freq_unit})', fontsize=Lfont)
ax.set_title('Frequency vs Voltage - Sonification', fontsize=Lfont)
ax.grid(True, alpha=0.3)
ax.set_xlim(xmin - 5, xmax + 5)
# Set ylim with some padding
y_min_plot = plot_freq_scaled.min()
y_max_plot = plot_freq_scaled.max()
y_pad = (y_max_plot - y_min_plot) * 0.1
ax.set_ylim(y_min_plot - y_pad, y_max_plot + y_pad)

if use_offset:
    ax.text(0.02, 0.98, offset_text, transform=ax.transAxes, 
             fontsize=Lfont, verticalalignment='top',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

ax.legend(loc='best', fontsize=14)
ax.tick_params(axis='both', which='major', labelsize=Lfont - 2)
plt.tight_layout()

# Animation update function
num_frames = int(DURATION_SEC * FPS)
# We need to map frame index to data index
# We use all_avg_voltage_values, all_avg_freq_scaled
def update(frame):
    t_current = frame / FPS  # Current time in video (0 to DURATION_SEC)
    # Map to original data voltage
    v_current = all_avg_voltage_values.min() + (t_current / DURATION_SEC) * (all_avg_voltage_values.max() - all_avg_voltage_values.min())
    
    # Find closest point in averaged data
    idx = (np.abs(all_avg_voltage_values - v_current)).argmin()
    
    x = all_avg_voltage_values[idx]
    y = all_avg_freq_scaled[idx]
    
    dot.set_data([x], [y])
    return dot,

ani = animation.FuncAnimation(fig, update, frames=num_frames, blit=True)

# Save video (without audio first)
video_filename = "temp_video_voltage.mp4"
# Use ffmpeg writer
writer = animation.FFMpegWriter(fps=FPS, metadata=dict(artist='Me'), bitrate=1800)
ani.save(video_filename, writer=writer)
print(f"Video saved to {video_filename}")

# --- Combine Audio and Video ---
print("Combining audio and video...")
cmd = [
    'ffmpeg', '-y',  # -y to overwrite
    '-i', video_filename,
    '-i', wav_filename,
    '-c:v', 'copy',
    '-c:a', 'aac',
    '-strict', 'experimental',
    OUTPUT_FILENAME
]

subprocess.run(cmd, check=True)
print(f"Final output saved to {OUTPUT_FILENAME}")

# Cleanup
os.remove(wav_filename)
os.remove(video_filename)
print("Done!")

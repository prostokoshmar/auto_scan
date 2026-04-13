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
xmin = -41894
xmax = -33494
ymin = None  # Set to a frequency value (Hz) to filter, or None for auto
ymax = None  # Set to a frequency value (Hz) to filter, or None for auto
Lfont = 20
y_unit = 'Hz'
y_decimals = 0
use_offset = True
base_freq_mhz = 9.879
bins = 30.0  # Bin size in seconds for averaging
show_raw_data = False  # Set to False to hide raw data points

# Audio/Video Configuration
DURATION_SEC = 11.0
FPS = 30
AUDIO_SAMPLE_RATE = 44100
MIN_AUDIO_FREQ = 100.0  # Hz
MAX_AUDIO_FREQ = 500.0 # Hz (Adjust this to scale the "120Hz change to 500Hz")
OUTPUT_FILENAME = "frequency_sonification_no_baseline.mp4"
USE_ORIGINAL_FREQ_FOR_AUDIO = False  # True: use raw frequency from txt, False: use displayed/offset frequency

# Voltage Map
voltage_map = [
    (-41894, 0),      # Starting point: -950s = 0V
    (-37694, 70),    
    (-33494, 0)
    
]

def time_to_voltage(time_array):
    times = np.array([point[0] for point in voltage_map])
    voltages = np.array([point[1] for point in voltage_map])
    voltage_array = np.interp(time_array, times, voltages)
    return voltage_array

def find_sweep_midpoint():
    return voltage_map[1][0]

# --- Data Loading ---
data_file = '/Users/vladkovtunovych/Desktop/auto_scan/Rp100/calibration_output/corrected_data.txt'

time_data = []
frequency_data = []

try:
    with open(data_file, 'r') as f:
        for line in f:
            if line.startswith('%'):
                continue
            if line.strip():
                parts = line.strip().split(';')
                if len(parts) == 2:
                    time_data.append(float(parts[0]))
                    frequency_data.append(float(parts[1]))
except FileNotFoundError:
    print(f"Error: File {data_file} not found. Please check the path.")
    # Create dummy data for demonstration if file not found
    print("Generating dummy data for demonstration...")
    time_data = np.linspace(-9000, 0, 1000)
    frequency_data = 9.875e6 + 100 * np.sin(time_data / 1000)

time_data = np.array(time_data)
frequency_data = np.array(frequency_data)
voltage_data = time_to_voltage(time_data)

# Filter data
mask = (time_data >= xmin) & (time_data <= xmax)
if ymin is not None:
    mask = mask & (frequency_data >= ymin)
if ymax is not None:
    mask = mask & (frequency_data <= ymax)

filtered_time = time_data[mask]
filtered_voltage = voltage_data[mask]
filtered_frequency = frequency_data[mask]

# Separate into forward and backward sweeps
midpoint_time = find_sweep_midpoint()
forward_mask = filtered_time <= midpoint_time
backward_mask = filtered_time > midpoint_time

forward_time = filtered_time[forward_mask]
forward_voltage = filtered_voltage[forward_mask]
forward_frequency = filtered_frequency[forward_mask]

backward_time = filtered_time[backward_mask]
backward_voltage = filtered_voltage[backward_mask]
backward_frequency = filtered_frequency[backward_mask]

# Calculate average every 30 seconds for both sweeps
def average_data(time, voltage, freq):
    if len(time) == 0:
        return pd.DataFrame(columns=['time', 'voltage', 'frequency'])
    df = pd.DataFrame({'time': time, 'voltage': voltage, 'frequency': freq})
    df = df.sort_values('time')
    bin_edges = np.arange(df['time'].min(), df['time'].max() + bins, bins)
    df['time_bin'] = pd.cut(df['time'], bins=bin_edges, labels=False, include_lowest=True)
    averaged = df.groupby('time_bin').agg({
        'time': 'mean',
        'voltage': 'mean',
        'frequency': 'mean'
    }).reset_index(drop=True)
    return averaged

forward_avg = average_data(forward_time, forward_voltage, forward_frequency)
backward_avg = average_data(backward_time, backward_voltage, backward_frequency)

# Calculate overall average for audio and animation
all_avg = average_data(filtered_time, filtered_voltage, filtered_frequency)

# --- Audio Generation ---
print("Generating audio...")

# 1. Interpolate frequency data to audio sample rate
num_samples = int(DURATION_SEC * AUDIO_SAMPLE_RATE)
audio_time = np.linspace(0, DURATION_SEC, num_samples)

# Use averaged data for audio
# Map averaged time to 0..DURATION_SEC
avg_time = all_avg['time'].values

# Choose frequency data based on configuration
if USE_ORIGINAL_FREQ_FOR_AUDIO:
    # Use original frequency from txt file (raw, not offset)
    avg_freq = all_avg['frequency'].values
    print("Using original frequency from txt file for audio")
else:
    # Use displayed frequency (with offset applied if use_offset=True)
    base_freq_hz = base_freq_mhz * 1e6
    if use_offset:
        avg_freq = all_avg['frequency'].values - base_freq_hz
        print(f"Using displayed frequency (offset by -{base_freq_mhz} MHz) for audio")
    else:
        avg_freq = all_avg['frequency'].values
        print("Using original frequency for audio (no offset in plot)")

# We need to interpolate the frequency values over the new time axis
# Original time is avg_time (e.g. -9000 to 0)
# We map this range to 0 to DURATION_SEC
norm_time = (avg_time - avg_time.min()) / (avg_time.max() - avg_time.min())
# Interpolate frequency at these normalized time points
# We need to query at audio_time points (which are 0..DURATION_SEC)
# So we normalize audio_time to 0..1 as well
norm_audio_time = audio_time / DURATION_SEC

# Use zero-order hold interpolation (steps)
# 'previous' means the value is held constant from the previous data point
interpolator = interp1d(norm_time, avg_freq, kind='previous', fill_value="extrapolate")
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
audio_waveform = 0.5 * np.sin(phases) # 0.5 amplitude

# Save audio
wav_filename = "temp_audio.wav"
wavfile.write(wav_filename, AUDIO_SAMPLE_RATE, (audio_waveform * 32767).astype(np.int16))
print(f"Audio saved to {wav_filename}")

# --- Video Generation ---
print("Generating video...")

# Setup plot
fig, ax = plt.subplots(figsize=(12, 6))

# Calculate offset for plotting (same as original script)
base_freq_hz = base_freq_mhz * 1e6
if use_offset:
    # Apply offset
    forward_frequency_offset = forward_frequency - base_freq_hz
    backward_frequency_offset = backward_frequency - base_freq_hz
    forward_avg_freq_offset = forward_avg['frequency'] - base_freq_hz if len(forward_avg) > 0 else np.array([])
    backward_avg_freq_offset = backward_avg['frequency'] - base_freq_hz if len(backward_avg) > 0 else np.array([])
    
    # Also offset the all_avg for the moving dot
    all_avg_freq_offset = all_avg['frequency'] - base_freq_hz
    
    plot_freq = filtered_frequency - base_freq_hz
    offset_text = f'+{base_freq_mhz} MHz'
else:
    forward_frequency_offset = forward_frequency
    backward_frequency_offset = backward_frequency
    forward_avg_freq_offset = forward_avg['frequency'] if len(forward_avg) > 0 else np.array([])
    backward_avg_freq_offset = backward_avg['frequency'] if len(backward_avg) > 0 else np.array([])
    
    all_avg_freq_offset = all_avg['frequency']
    
    plot_freq = filtered_frequency
    offset_text = ""

# Determine unit
freq_range = plot_freq.max() - plot_freq.min()
if y_unit == 'auto':
    if freq_range >= 1e6: freq_unit, freq_scale = 'MHz', 1e6
    elif freq_range >= 1e3: freq_unit, freq_scale = 'kHz', 1e3
    else: freq_unit, freq_scale = 'Hz', 1
else:
    # Simplified for brevity, assuming Hz or auto
    freq_unit, freq_scale = 'Hz', 1

# Scale the data for plotting
forward_frequency_scaled = forward_frequency_offset / freq_scale
backward_frequency_scaled = backward_frequency_offset / freq_scale
forward_avg_freq_scaled = forward_avg_freq_offset / freq_scale if len(forward_avg) > 0 else np.array([])
backward_avg_freq_scaled = backward_avg_freq_offset / freq_scale if len(backward_avg) > 0 else np.array([])
plot_freq_scaled = plot_freq / freq_scale

# Scale all_avg for the moving dot
all_avg_freq_scaled = all_avg_freq_offset / freq_scale
all_avg_voltage = all_avg['voltage'].values
all_avg_time = all_avg['time'].values

# Plot forward and backward sweeps separately with different colors
if show_raw_data:
    ax.plot(forward_voltage, forward_frequency_scaled, linewidth=2, alpha=0.15, 
             color='blue', label='Forward (0→70V)')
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
ax.set_title('LaAlO3 - Sonification', fontsize=Lfont)
ax.grid(True, alpha=0.3)
ax.set_xlim(-5, 75)
# Set ylim based on averaged data only (what's actually plotted)
# Combine forward and backward averaged data to get accurate range
y_values = []
if len(forward_avg_freq_scaled) > 0:
    y_values.extend(forward_avg_freq_scaled)
if len(backward_avg_freq_scaled) > 0:
    y_values.extend(backward_avg_freq_scaled)
if len(y_values) > 0:
    y_min_plot = np.min(y_values)
    y_max_plot = np.max(y_values)
    y_range = y_max_plot - y_min_plot
    # Use minimal padding (1%)
    y_pad = y_range * 0.01 if y_range > 0 else 1
    ax.set_ylim(y_min_plot - y_pad, y_max_plot + y_pad)
else:
    # Fallback to auto if no averaged data
    ax.autoscale(enable=True, axis='y', tight=True)

if use_offset:
    ax.text(0.02, 0.98, offset_text, transform=ax.transAxes, 
             fontsize=Lfont, verticalalignment='top',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

ax.legend(loc='best', fontsize=14)
ax.tick_params(axis='both', which='major', labelsize=Lfont - 2)
# Adjust layout to minimize white space
plt.tight_layout(pad=0.5)
plt.subplots_adjust(top=0.95, bottom=0.1, left=0.08, right=0.97)

# Animation update function
num_frames = int(DURATION_SEC * FPS)
# We need to map frame index to data index
# We use all_avg_time, all_avg_voltage, all_avg_freq_scaled
def update(frame):
    t_current = frame / FPS # Current time in video (0 to 11s)
    # Map to original data time
    t_original = all_avg_time.min() + (t_current / DURATION_SEC) * (all_avg_time.max() - all_avg_time.min())
    
    # Find closest point in averaged data
    idx = (np.abs(all_avg_time - t_original)).argmin()
    
    x = all_avg_voltage[idx]
    y = all_avg_freq_scaled[idx]
    
    dot.set_data([x], [y])
    return dot,

ani = animation.FuncAnimation(fig, update, frames=num_frames, blit=True)

# Save video (without audio first)
video_filename = "temp_video.mp4"
# Use ffmpeg writer
writer = animation.FFMpegWriter(fps=FPS, metadata=dict(artist='Me'), bitrate=1800)
ani.save(video_filename, writer=writer)
print(f"Video saved to {video_filename}")

# --- Combine Audio and Video ---
print("Combining audio and video...")
cmd = [
    'ffmpeg', '-y', # -y to overwrite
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

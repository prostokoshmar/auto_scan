# Set matplotlib backend for faster rendering (comment out to see live animation)
# import matplotlib
# matplotlib.use('Agg')  # Non-interactive backend for faster rendering/saving

import matplotlib.pyplot as plt
import matplotlib.animation as animation
import numpy as np
import pandas as pd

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
    "legend.fontsize": 20,
    "legend.framealpha": 0.9,
})

# Animation settings
animation_speed = 15.0  # seconds for one complete cycle (0V -> 70V -> 0V)
progressive_visibility = True  # Set to True to make graph visible as dot passes over it
show_animation = True  # Set to False to only save file without showing window

# Plot limits - adjust these to cut the data
xmin = -9000
xmax = 0
ymin = None  # Set to None for auto-scaling, or specify a value
ymax = None  # Set to None for auto-scaling, or specify a value
Lfont = 30  # Label font size
HZ_PER_UM = 200.0 / 6.0  # Hz per µm
separate_sweeps = True  # Set to True to show forward/backward sweeps separately
bins = 10.0  # Bin size in seconds for averaging
on_forward = True # Format: (time_in_seconds, voltage_in_volts)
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
    voltage_array = np.interp(time_array, times, voltages)
    
    return voltage_array

def find_sweep_midpoint():
    """Find the time point where voltage reaches maximum (transition from forward to backward)"""
    # Return the time at peak voltage
    return voltage_map[1][0]  # Middle point time

# Read the data file (chunked — only loads the xmin..xmax window)
data_file = '/Users/vladkovtunovych/Downloads/The_measurement_LAO_70V.txt'
_CHUNK = 500_000
_chunks = []

for _chunk in pd.read_csv(
    data_file,
    sep=';',
    comment='%',
    header=None,
    names=['time', 'frequency'],
    dtype=np.float64,
    engine='c',
    na_filter=False,
    chunksize=_CHUNK,
):
    _t0, _t1 = _chunk['time'].iloc[0], _chunk['time'].iloc[-1]
    if _t1 < xmin:
        continue
    if _t0 > xmax:
        break
    _m = (_chunk['time'] >= xmin) & (_chunk['time'] <= xmax)
    if ymin is not None:
        _m &= _chunk['frequency'] >= ymin
    if ymax is not None:
        _m &= _chunk['frequency'] <= ymax
    _keep = _chunk[_m]
    if len(_keep):
        _chunks.append(_keep)

df_raw = pd.concat(_chunks, ignore_index=True) if _chunks else pd.DataFrame(columns=['time', 'frequency'])
time_data = df_raw['time'].to_numpy(dtype=np.float64)
frequency_data = df_raw['frequency'].to_numpy(dtype=np.float64)

if len(time_data) == 0:
    print(f"No data found in the window [{xmin}, {xmax}]. Check xmin/xmax or the data file.")
    import sys; sys.exit(0)

# Convert time to voltage
voltage_data = time_to_voltage(time_data)

filtered_time = time_data
filtered_voltage = voltage_data
filtered_frequency = frequency_data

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

# Calculate average every half second for both sweeps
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

# Create the figure
fig, ax_plot = plt.subplots(figsize=(16, 9))

# Calculate time range for animation
time_range = filtered_time.max() - filtered_time.min()
voltage_range = filtered_voltage.max() - filtered_voltage.min()

print(f"Data time range: {time_range:.2f}s, voltage range: {voltage_range:.2f}V")

# Baseline = first forward frequency point (at 0V)
_baseline_freq = forward_avg['frequency'].iloc[0] if len(forward_avg) > 0 else (
    backward_avg['frequency'].iloc[-1] if len(backward_avg) > 0 else 0.0
)

def freq_to_um(freq_array):
    """Convert frequency array to µm compression (positive = compressed, starts at 0)."""
    return -(np.asarray(freq_array) - _baseline_freq) / HZ_PER_UM

forward_frequency_scaled = freq_to_um(forward_frequency)
backward_frequency_scaled = freq_to_um(backward_frequency)
forward_avg_freq_scaled = freq_to_um(forward_avg['frequency'].to_numpy()) if len(forward_avg) > 0 else np.array([])
backward_avg_freq_scaled = freq_to_um(backward_avg['frequency'].to_numpy()) if len(backward_avg) > 0 else np.array([])

# Plot the data with conditional transparency
if separate_sweeps:
    # Plot forward and backward sweeps separately with different colors
    initial_alpha = 0.1 if progressive_visibility else 0.15
    
    forward_raw_line, = ax_plot.plot(forward_voltage, forward_frequency_scaled, linewidth=1, alpha=initial_alpha, 
                                   color='blue', label='Forward (0→120V)')
    backward_raw_line, = ax_plot.plot(backward_voltage, backward_frequency_scaled, linewidth=1, alpha=initial_alpha, 
                                    color='red', label='Backward (120→0V)')
    
    if len(forward_avg) > 0:
        forward_avg_line, = ax_plot.plot(forward_avg['voltage'], forward_avg_freq_scaled,
                                        alpha=initial_alpha, color='blue')
    else:
        forward_avg_line = None
        
    if len(backward_avg) > 0:
        backward_avg_line, = ax_plot.plot(backward_avg['voltage'], backward_avg_freq_scaled,
                                         alpha=initial_alpha, color='red')
    else:
        backward_avg_line = None
else:
    # Plot all data together
    initial_alpha = 0.1 if progressive_visibility else 0.5
    all_raw_line, = ax_plot.plot(filtered_voltage, freq_to_um(filtered_frequency),
                                linewidth=1, alpha=initial_alpha, label='Raw data')
    all_avg = pd.concat([forward_avg, backward_avg]).sort_values('time')
    all_avg_line, = ax_plot.plot(all_avg['voltage'], freq_to_um(all_avg['frequency']),
                                color='red', alpha=initial_alpha, label=f'Average ({bins}s bins)')
    # Set dummy variables for separate_sweeps=False case
    forward_raw_line = backward_raw_line = forward_avg_line = backward_avg_line = None

# Initialize cycling dot
dot, = ax_plot.plot([], [], 'o', color='black', markersize=10, alpha=0.8, label='Current Position')

ax_plot.set_xlabel('Voltage (V)', fontsize=Lfont)
ax_plot.set_ylabel('Displacement (µm)', fontsize=Lfont)
ax_plot.set_title('LaAlO3 70V strain', fontsize=Lfont)

# Set x-axis limits
ax_plot.set_xlim(0, 70)

ax_plot.ticklabel_format(style='plain', axis='y', useOffset=False)
ax_plot.set_ylim(bottom=-0.5)
ax_plot.tick_params(axis='both', which='both', direction='in', top=False, right=False)
ax_plot.minorticks_off()
ax_plot.legend(loc='best')



# Animation function
def animate(frame_num):
    # Calculate animation progress (0 to 1)
    total_frames = int(animation_speed * 30)  # 30 FPS
    progress = (frame_num % total_frames) / total_frames
    
    # Map progress to voltage cycle: 0V → 70V → 0V
    if progress <= 0.5:
        # First half: 0V to 70V (forward sweep)
        current_voltage = progress * 2 * 70  # 0 to 70V
        on_forward = True
        # Find corresponding frequency on forward sweep
        if len(forward_avg) > 0:
            # Interpolate on forward sweep
            current_freq = np.interp(current_voltage, forward_avg['voltage'], forward_avg_freq_scaled)
        else:
            current_freq = 0
    else:
        # Second half: 70V to 0V (backward sweep)
        current_voltage = 70 - ((progress - 0.5) * 2 * 70)  # 70V to 0V
        on_forward = False
        # Find corresponding frequency on backward sweep
        if len(backward_avg) > 0:
            # Interpolate on backward sweep (reverse order since voltage decreases)
            current_freq = np.interp(current_voltage, backward_avg['voltage'][::-1], backward_avg_freq_scaled[::-1])
        else:
            current_freq = 0
    
    # Update dot position
    dot.set_data([current_voltage], [current_freq])
    
    # Progressive visibility effect - cycling trail behind the dot
    if progressive_visibility and separate_sweeps:
        if on_forward:
            # FORWARD SWEEP: Blue visible following dot, Red translucent
            
            # Make red lines translucent
            if backward_avg_line:
                backward_avg_line.set_alpha(0.1)
            if backward_raw_line:
                backward_raw_line.set_alpha(0.05)
                
            # Blue lines follow the dot
            if len(forward_avg) > 0:
                passed_mask = forward_avg['voltage'] <= current_voltage
                
                if forward_avg_line:
                    visible_voltage = forward_avg['voltage'][passed_mask]
                    visible_freq = forward_avg_freq_scaled[passed_mask]
                    if len(visible_voltage) > 0:
                        forward_avg_line.set_data(visible_voltage, visible_freq)
                        forward_avg_line.set_alpha(1.0)
                    else:
                        forward_avg_line.set_data([], [])
                        
                if forward_raw_line:
                    raw_passed_mask = forward_voltage <= current_voltage
                    visible_raw_voltage = forward_voltage[raw_passed_mask]
                    visible_raw_freq = forward_frequency_scaled[raw_passed_mask]
                    if len(visible_raw_voltage) > 0:
                        forward_raw_line.set_data(visible_raw_voltage, visible_raw_freq)
                        forward_raw_line.set_alpha(0.15)
                    else:
                        forward_raw_line.set_data([], [])
                        
        else:
            # BACKWARD SWEEP: Red visible following dot, Blue translucent
            
            # Make blue lines translucent  
            if forward_avg_line:
                forward_avg_line.set_alpha(0.1)
            if forward_raw_line:
                forward_raw_line.set_alpha(0.05)
                
            # Red lines follow the dot (voltage decreasing from 70V to 0V)
            if len(backward_avg) > 0:
                passed_mask = backward_avg['voltage'] >= current_voltage
                
                if backward_avg_line:
                    visible_voltage = backward_avg['voltage'][passed_mask]
                    visible_freq = backward_avg_freq_scaled[passed_mask]
                    if len(visible_voltage) > 0:
                        backward_avg_line.set_data(visible_voltage, visible_freq)
                        backward_avg_line.set_alpha(1.0)
                    else:
                        backward_avg_line.set_data([], [])
                        
                if backward_raw_line:
                    raw_passed_mask = backward_voltage >= current_voltage
                    visible_raw_voltage = backward_voltage[raw_passed_mask]
                    visible_raw_freq = backward_frequency_scaled[raw_passed_mask]
                    if len(visible_raw_voltage) > 0:
                        backward_raw_line.set_data(visible_raw_voltage, visible_raw_freq)
                        backward_raw_line.set_alpha(0.15)
                    else:
                        backward_raw_line.set_data([], [])
    
    return_list = [dot]
    if progressive_visibility and separate_sweeps:
        if forward_raw_line:
            return_list.append(forward_raw_line)
        if backward_raw_line:
            return_list.append(backward_raw_line)
        if forward_avg_line:
            return_list.append(forward_avg_line)
        if backward_avg_line:
            return_list.append(backward_avg_line)
    
    return return_list

# Create animation
print("Creating animation...")
total_frames = int(animation_speed * 30)  # 30 FPS
anim = animation.FuncAnimation(fig, animate, frames=total_frames, interval=33, 
                              blit=True, repeat=True)

plt.tight_layout()

# Display statistics for filtered data
mean_freq = np.mean(filtered_frequency)
std_freq = np.std(filtered_frequency)
voltage_xmin = filtered_voltage.min()
voltage_xmax = filtered_voltage.max()
print(f"Statistics for visible range ({xmin} to {xmax} s, {voltage_xmin:.1f} to {voltage_xmax:.1f} V):")
print(f"Mean Frequency: {mean_freq:.2f} Hz")
print(f"Std Deviation: {std_freq:.2f} Hz")
print(f"Min Frequency: {filtered_frequency.min():.2f} Hz")
print(f"Max Frequency: {filtered_frequency.max():.2f} Hz")
print(f"Data points in range: {len(filtered_time)}")
if separate_sweeps:
    print(f"\nForward sweep: {len(forward_time)} points")
    print(f"Backward sweep: {len(backward_time)} points")

# Save animation as MP4 (much faster than GIF; requires ffmpeg)
print("Saving animation as MP4...")
anim.save('cycling_plot_10s_16_9.mp4', writer='ffmpeg', fps=30, dpi=72,
          extra_args=['-vcodec', 'libx264', '-crf', '23', '-preset', 'fast'])
print("Animation saved as cycling_plot_10s_16_9.mp4")

# Fallback: save as GIF (slow — only use if ffmpeg is unavailable)
# anim.save('cycling_plot_10s_16_9.gif', writer='pillow', fps=15, dpi=72)

# Show animation window (only if show_animation is True and not using Agg backend)
if show_animation:
    plt.show()
else:
    print("Animation saved. Set show_animation=True to display window.")

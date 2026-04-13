import matplotlib.pyplot as plt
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

# Calibration: 200 Hz shift = 6 µm compression
HZ_PER_UM = 200.0 / 6.0  # Hz per µm


# Plot limits - adjust these to cut the data
xmin = -350  # Set to None for auto-scaling, or specify a value
xmax = -0
ymin = None  # Set to None for auto-scaling, or specify a value
ymax = None  # Set to None for auto-scaling, or specify a value
Lfont = 30  # Label font size
separate_sweeps = True  # Set to True to show forward/backward sweeps separately
show_raw_data = True  # Set to True to draw raw (un-binned) data behind the averages
bins = 10.0  # Bin size in seconds for averaging
# Format: (time_in_seconds, voltage_in_volts)
voltage_map = [
(-344, 0), # Starting point
(-265, 120), # Ramp up to 120V
(-260, 120), # Hold at 120V
(-185, 0) # Ramp down to 0V
]

_vm_times = np.array([p[0] for p in voltage_map])
_vm_volts = np.array([p[1] for p in voltage_map])

def time_to_voltage(time_array):
    """Convert time values to voltage via linear interpolation."""
    return np.interp(time_array, _vm_times, _vm_volts)

def find_sweep_midpoint():
    """Find the time point where voltage reaches maximum."""
    return voltage_map[1][0]

# ── Fast file read (chunked — only loads the xmin..xmax window) ───────────────
data_file = '/Users/vladkovtunovych/exchangefolder/calibration/HZ_voltage/meas_plotter_filtered2.txt'
_CHUNK = 500_000   # rows per chunk; tune to available RAM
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
    if _t1 < xmin:          # entire chunk is before our window — skip
        continue
    if _t0 > xmax:          # entire chunk is after our window — done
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

time_data      = df_raw['time'].to_numpy(dtype=np.float64)
frequency_data = df_raw['frequency'].to_numpy(dtype=np.float64)

if len(time_data) == 0:
    print(f"No data found in the window [{xmin}, {xmax}]. Check xmin/xmax or the data file.")
    import sys; sys.exit(0)

# ── Voltage conversion (data already filtered to xmin..xmax) ─────────────────
voltage_data = time_to_voltage(time_data)

filtered_time      = time_data
filtered_voltage   = voltage_data
filtered_frequency = frequency_data

# ── Sweep split ───────────────────────────────────────────────────────────────
midpoint_time  = find_sweep_midpoint()
forward_mask   = filtered_time <= midpoint_time
backward_mask  = ~forward_mask

forward_time      = filtered_time[forward_mask]
forward_voltage   = filtered_voltage[forward_mask]
forward_frequency = filtered_frequency[forward_mask]

backward_time      = filtered_time[backward_mask]
backward_voltage   = filtered_voltage[backward_mask]
backward_frequency = filtered_frequency[backward_mask]

# ── Fast binned average ───────────────────────────────────────────────────────
def average_data(time, voltage, freq):
    """Bin-average using integer arithmetic — much faster than pd.cut."""
    if len(time) == 0:
        return pd.DataFrame(columns=['time', 'voltage', 'frequency'])
    t_min = time.min()
    bin_idx = ((time - t_min) / bins).astype(np.int32)
    df = pd.DataFrame({'bin': bin_idx, 'time': time, 'voltage': voltage, 'frequency': freq})
    return (
        df.groupby('bin', sort=True)
          .mean()
          .reset_index(drop=True)
    )

forward_avg  = average_data(forward_time,  forward_voltage,  forward_frequency)
backward_avg = average_data(backward_time, backward_voltage, backward_frequency)

# Trim flat 0V tails while keeping the ramp endpoint at 0V
if len(forward_avg) > 0:
    _vf = forward_avg['voltage'].to_numpy()
    _first_nz = int(np.argmax(_vf > 0))          # first bin where voltage rises
    forward_avg = forward_avg.iloc[max(0, _first_nz - 1):].reset_index(drop=True)
if len(backward_avg) > 0:
    _vb = backward_avg['voltage'].to_numpy()
    _last_nz = int(len(_vb) - 1 - np.argmax((_vb > 0)[::-1]))  # last bin > 0
    backward_avg = backward_avg.iloc[:_last_nz + 2].reset_index(drop=True)

# ── Average frequency arrays → displacement (µm, compression, zero-referenced) ──
# Baseline = frequency at zero voltage (first point of forward sweep)
_baseline_freq = forward_avg['frequency'].iloc[0] if len(forward_avg) > 0 else (
    backward_avg['frequency'].iloc[-1] if len(backward_avg) > 0 else 0.0
)

def freq_to_um(freq_array):
    """Convert frequency array to µm compression (positive = compressed, starts at 0)."""
    return -(freq_array - _baseline_freq) / HZ_PER_UM

fwd_avg_scaled = freq_to_um(forward_avg['frequency'].to_numpy()) if len(forward_avg) > 0 else np.empty(0)
bwd_avg_scaled = freq_to_um(backward_avg['frequency'].to_numpy()) if len(backward_avg) > 0 else np.empty(0)

# ── Plotting ──────────────────────────────────────────────────────────────────
plt.figure(figsize=(8, 6))

if separate_sweeps:
    if show_raw_data:
        if len(forward_time) > 0:
            plt.plot(forward_voltage, freq_to_um(forward_frequency),
                     linewidth=1, alpha=0.25, color='blue')
        if len(backward_time) > 0:
            plt.plot(backward_voltage, freq_to_um(backward_frequency),
                     linewidth=1, alpha=0.25, color='red')
    if len(forward_avg) > 0:
        plt.plot(forward_avg['voltage'],  fwd_avg_scaled, color='blue', label='Compression')
    if len(backward_avg) > 0:
        plt.plot(backward_avg['voltage'], bwd_avg_scaled, color='red',  label='Relaxation')
else:
    all_avg = pd.concat([forward_avg, backward_avg]).sort_values('time')
    all_avg_um = freq_to_um(all_avg['frequency'].to_numpy())
    if show_raw_data:
        plt.plot(filtered_voltage, freq_to_um(filtered_frequency),
                 linewidth=1, alpha=0.25, color='red')
    plt.plot(all_avg['voltage'], all_avg_um, color='red', label='Average')

plt.xlabel('Voltage (V)', fontsize=Lfont)
plt.ylabel('Displacement (µm)', fontsize=Lfont)

_v_min, _v_max = _vm_volts.min(), _vm_volts.max()
_v_pad = (_v_max - _v_min) * 0.05 or 5
plt.xlim(_v_min - _v_pad, _v_max + _v_pad)

# Force y to start at 0
_y_top = ymax if ymax is not None else None
plt.ylim(bottom=-0.5, top=_y_top)

ax = plt.gca()
ax.ticklabel_format(style='plain', axis='y', useOffset=False)
ax.tick_params(axis='both', which='both', direction='in', top=False, right=False)
ax.xaxis.set_major_locator(plt.MultipleLocator(40))
ax.yaxis.set_major_locator(plt.MultipleLocator(2.0))
ax.minorticks_off()

plt.legend(loc='best')
plt.tight_layout()

# ── Statistics ────────────────────────────────────────────────────────────────
if len(filtered_frequency) > 0:
    mean_freq = filtered_frequency.mean()
    std_freq  = filtered_frequency.std()
    print(f"Statistics for visible range ({xmin} to {xmax} s, "
          f"{filtered_voltage.min():.1f} to {filtered_voltage.max():.1f} V):")
    print(f"Mean Frequency: {mean_freq:.2f} Hz")
    print(f"Std Deviation:  {std_freq:.2f} Hz")
    print(f"Min Frequency:  {filtered_frequency.min():.2f} Hz")
    print(f"Max Frequency:  {filtered_frequency.max():.2f} Hz")
else:
    print("No data in range — statistics unavailable.")
print(f"Data points in range: {len(filtered_time)}")
if separate_sweeps:
    print(f"\nForward sweep:  {len(forward_time)} points")
    print(f"Backward sweep: {len(backward_time)} points")

plt.show()

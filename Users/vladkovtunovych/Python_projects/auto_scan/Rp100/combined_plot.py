import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ============ CONFIGURATION ============
# Inset position and size: [x, y, width, height] in figure coordinates (0 to 1)
# Adjust these values to move the inset plot
inset_position = [0.55, 0.15, 0.4, 0.35]  # [left, bottom, width, height]

# Frequency plot limits
xmin = -250
xmax = -15
ymin = 9931100
ymax = 9931600

# ============ READ DISPLACEMENT-CAPACITANCE DATA ============
displacement_file = '/Users/vladkovtunovych/Desktop/auto_scan/Rp100/company_calibration/auto_cal_um_pF.txt'

displacement = []
capacitance = []

with open(displacement_file, 'r') as f:
    for line in f:
        if line.startswith('#'):
            continue
        if line.strip():
            parts = line.strip().split('\t')
            if len(parts) == 2:
                displacement.append(float(parts[0]))
                capacitance.append(float(parts[1]))

displacement = np.array(displacement)
capacitance = np.array(capacitance)

# Theoretical model parameters
alpha = 43.16  # um * pF
d0 = 43.47     # um
Cp = 0.1769    # pF

# Compute theoretical capacitance
capacitance_theoretical = alpha / (displacement + d0) + Cp

# ============ READ FREQUENCY-TIME DATA ============
frequency_file = '/Users/vladkovtunovych/exchangefolder/calibration/non_succsesfull_try/tension.txt'

time_data = []
frequency_data = []

with open(frequency_file, 'r') as f:
    for line in f:
        if line.startswith('%'):
            continue
        if line.strip():
            parts = line.strip().split(';')
            if len(parts) == 2:
                time_data.append(float(parts[0]))
                frequency_data.append(float(parts[1]))

time_data = np.array(time_data)
frequency_data = np.array(frequency_data)

# Filter frequency data
mask = (time_data >= xmin) & (time_data <= xmax)
if ymin is not None:
    mask = mask & (frequency_data >= ymin)
if ymax is not None:
    mask = mask & (frequency_data <= ymax)

filtered_time = time_data[mask]
filtered_frequency = frequency_data[mask]

# Calculate average every half second
df = pd.DataFrame({'time': filtered_time, 'frequency': filtered_frequency})
df = df.sort_values('time')

bin_edges = np.arange(df['time'].min(), df['time'].max() + 0.5, 0.5)
df['time_bin'] = pd.cut(df['time'], bins=bin_edges, labels=False, include_lowest=True)

averaged = df.groupby('time_bin').agg({
    'time': 'mean',
    'frequency': 'mean'
}).reset_index(drop=True)

# ============ CREATE COMBINED PLOT ============
fig = plt.figure(figsize=(14, 8))

# Main plot: Displacement-Capacitance
ax_main = fig.add_subplot(111)
sort_idx = np.argsort(displacement)
ax_main.plot(displacement[sort_idx], capacitance_theoretical[sort_idx], 'r-', linewidth=2,
            label=f'C = α/(d+d₀)+Cₚ\nα={alpha:.2f} μm·pF, d₀={d0:.2f} μm, Cₚ={Cp:.4f} pF')

ax_main.set_xlabel('Displacement (μm)', fontsize=12)
ax_main.set_ylabel('Capacitance (pF)', fontsize=12)
ax_main.set_title('Capacitance vs Displacement with Frequency Data Inset', fontsize=14, fontweight='bold')
ax_main.grid(True, alpha=0.3)
ax_main.legend(loc='upper left')

# Inset plot: Frequency-Time
ax_inset = fig.add_axes(inset_position)  # [left, bottom, width, height]
ax_inset.plot(filtered_time, filtered_frequency, linewidth=0.5, alpha=0.5, label='Raw data')
ax_inset.plot(averaged['time'], averaged['frequency'], linewidth=2, color='red', label='Average (0.5s bins)')

ax_inset.set_xlabel('Time (s)', fontsize=10)
ax_inset.set_ylabel('Frequency (Hz)', fontsize=10)
ax_inset.set_title('Demod Frequency vs Time', fontsize=11)
ax_inset.grid(True, alpha=0.3)
ax_inset.set_xlim(xmin, xmax)
if ymin is not None and ymax is not None:
    ax_inset.set_ylim(ymin, ymax)
ax_inset.ticklabel_format(style='plain', axis='y', useOffset=False)
ax_inset.legend(fontsize=8, loc='best')

# Print statistics
print("=" * 60)
print("CAPACITANCE DATA:")
print(f"Displacement range: {displacement.min():.2f} to {displacement.max():.2f} μm")
print(f"Capacitance range: {capacitance.min():.2f} to {capacitance.max():.2f} pF")
print(f"Model: α={alpha:.2f} μm·pF, d₀={d0:.2f} μm, Cₚ={Cp:.4f} pF")

print("\n" + "=" * 60)
print("FREQUENCY DATA:")
mean_freq = np.mean(filtered_frequency)
std_freq = np.std(filtered_frequency)
print(f"Time range: {xmin} to {xmax} s")
print(f"Mean Frequency: {mean_freq:.2f} Hz")
print(f"Std Deviation: {std_freq:.2f} Hz")
print(f"Min Frequency: {filtered_frequency.min():.2f} Hz")
print(f"Max Frequency: {filtered_frequency.max():.2f} Hz")
print(f"Data points: {len(filtered_time)}")
print("=" * 60)

print("\nTo reposition the inset plot, modify the 'inset_position' variable at the top of the script:")
print(f"Current position: {inset_position}")
print("Format: [left, bottom, width, height] (values from 0 to 1)")

plt.tight_layout()
plt.show()

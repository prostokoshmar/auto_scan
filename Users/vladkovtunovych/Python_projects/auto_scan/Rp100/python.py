import numpy as np

import matplotlib.pyplot as plt

# Parameters
slew_rate = 100/60  # V/s
target_voltage = 120  # V
hold_time = 57  # seconds
initial_hold = 60  # seconds at 0V before ramp
final_hold = 60  # seconds at 0V after ramp

# Calculate ramp time
ramp_time = target_voltage / slew_rate  # 1.2 seconds

# Time segments
t0 = np.linspace(0, initial_hold, 100)  # Initial hold at 0V
t1 = np.linspace(initial_hold, initial_hold + ramp_time, 100)  # Ramp up
t2 = np.linspace(initial_hold + ramp_time, initial_hold + ramp_time + hold_time, 100)  # Hold
t3 = np.linspace(initial_hold + ramp_time + hold_time, initial_hold + 2 * ramp_time + hold_time, 100)  # Ramp down
t4 = np.linspace(initial_hold + 2 * ramp_time + hold_time, initial_hold + 2 * ramp_time + hold_time + final_hold, 100)  # Final hold at 0V

# Voltage values
v0 = np.zeros_like(t0)  # Hold at 0V
v1 = slew_rate * (t1 - initial_hold)  # Linear ramp up
v2 = np.full_like(t2, target_voltage)  # Hold at 120V
v3 = target_voltage - slew_rate * (t3 - (initial_hold + ramp_time + hold_time))  # Linear ramp down
v4 = np.zeros_like(t4)  # Hold at 0V

# Combine time and voltage arrays
time = np.concatenate([t0, t1, t2, t3, t4])
voltage = np.concatenate([v0, v1, v2, v3, v4])

# Create plot
plt.figure(figsize=(10, 6))
plt.plot(time, voltage, linewidth=6)
plt.xlabel('Time (s)', fontsize=16)
plt.ylabel('Voltage (V)', fontsize=16)
plt.title('Tension stack voltage', fontsize=18)
plt.grid(True, alpha=0.3)
plt.ylim(-5, 130)
plt.xlim(0, max(time))
plt.tick_params(axis='both', which='major', labelsize=14)
plt.show()
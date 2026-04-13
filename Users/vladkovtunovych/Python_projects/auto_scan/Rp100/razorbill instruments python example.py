import pyvisa
import time
import numpy as np
from tqdm import tqdm  # for progress bar

# ------------------ Configuration ------------------

# Manual temperature setting
TEMPERATURE_K = 295.0

# Voltage sweep: [CH1, CH2] pairs
voltages = np.array([
    [0, 0],
    [10, 0],
    [20, 0],
    [10, 0],
    [0, 0]
])
repeats = 1

# ------------------ Voltage Safety Check ------------------

if TEMPERATURE_K > 100:
    v_max = 120
else:
    v_max = (-4 / 5) * TEMPERATURE_K + 200
if TEMPERATURE_K > 225:
    v_min = -20
else:
    v_min = (4 / 5) * TEMPERATURE_K - 200

v_peak = np.max(voltages)
v_trough = np.min(voltages)

if v_peak > v_max:
    raise ValueError(f'Voltage {v_peak}V exceeds limit {v_max:.1f}V at {TEMPERATURE_K}K')
if v_trough < v_min:
    raise ValueError(f'Voltage {v_trough}V below limit {v_min:.1f}V at {TEMPERATURE_K}K')

# ------------------ Connect to RP100 ------------------

RP100_ADDR = 'ASRL/dev/tty.usbmodem1301::INSTR'
rm = pyvisa.ResourceManager('@py')
psu = rm.open_resource(RP100_ADDR)

# Ensure serial settings
psu.baud_rate = 9600
psu.data_bits = 8
psu.stop_bits = pyvisa.constants.StopBits.one
psu.parity = pyvisa.constants.Parity.none
psu.flow_control = pyvisa.constants.ControlFlow.none

# ------------------ Initialize PSU ------------------

psu.write('OUTP1 1')
psu.write('OUTP2 1')
psu.write('SOUR1:VOLT:SLEW 100')
psu.write('SOUR2:VOLT:SLEW 100')

# ------------------ Run Experiment ------------------

total_steps = len(voltages) * repeats
start_time = time.time()

print(f"Running {len(voltages)} voltage steps × {repeats} repeats...")

with tqdm(total=total_steps, desc="Progress", unit="step") as pbar:
    for row in voltages:
        psu.write(f'SOUR1:VOLT {row[0]}')
        psu.write(f'SOUR2:VOLT {row[1]}')
        time.sleep(5)  # wait for piezo to stabilize
        for _ in range(repeats):
            elapsed = time.time() - start_time
            print(f"[{elapsed:.1f}s] Applied CH1={row[0]}V, CH2={row[1]}V")
            time.sleep(0.5)
            pbar.update(1)

# ------------------ Shutdown ------------------

psu.write('SOUR1:VOLT 0')
psu.write('SOUR2:VOLT 0')
time.sleep(2)
psu.write('OUTP1 0')
time.sleep(0.5)
psu.write('OUTP2 0')

psu.close()
rm.close()

print("Experiment complete.")
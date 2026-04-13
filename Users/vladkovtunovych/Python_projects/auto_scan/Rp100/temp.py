# -*- coding: utf-8 -*-
import numpy as np

input_file = "/Users/vladkovtunovych/exchangefolder/calibration/HZ_voltage/meas_plotter_filtered3.txt"
output_file = "/Users/vladkovtunovych/exchangefolder/calibration/HZ_voltage/meas_plotter_filtered4.txt"

range1 = (265, 345)  # First range
range2 = (-95, -23)    # Second range

# Зчитування числових рядків
data = []
with open(input_file, "r") as f:
    for line in f:
        if line.startswith("%") or not line.strip():
            continue
        try:
            t, val = map(float, line.strip().split(";"))
            data.append((t, val))
        except:
            pass

print(f"Total data points loaded: {len(data)}")
if data:
    times = [t for t, val in data]
    print(f"Time range in data: {min(times):.2f} to {max(times):.2f}")

# Вибір по діапазонах
part1 = [(t, val) for t, val in data if range1[0] <= t <= range1[1]]
part2 = [(t, val) for t, val in data if range2[0] <= t <= range2[1]]

print(f"Points in range1 {range1}: {len(part1)}")
print(f"Points in range2 {range2}: {len(part2)}")

# Check if we have data in both ranges
if len(part1) == 0:
    print(f"❌ No data found in range1 {range1}")
if len(part2) == 0:
    print(f"❌ No data found in range2 {range2}")

if len(part1) == 0 or len(part2) == 0:
    print("Cannot proceed without data in both ranges. Please check your ranges.")
    exit(1)

# Сортування
part1.sort(key=lambda x: x[0])
part2.sort(key=lambda x: x[0])

# Витягаємо часи і значення
t1, v1 = zip(*part1)
t2, v2 = zip(*part2)

# Обчислюємо Δt для кожного діапазону окремо
dt1 = np.mean(np.diff(t1))
dt2 = np.mean(np.diff(t2))
print(f"Δt1 = {dt1:.6f}  Δt2 = {dt2:.6f}")

# Робимо нові шкали часу з неперервністю
t2_new = np.arange(0, len(t2)) * dt2                # починається з 0
t1_new = t2_new[-1] + dt2 + np.arange(0, len(t1)) * dt1  # продовження після t2

# Об’єднуємо все
merged_time = np.concatenate([t2_new, t1_new])
merged_val = np.concatenate([v2, v1])

# Запис у файл
with open(output_file, "w") as f:
    f.write(f"# Continuous merge preserving Δt per segment\n")
    f.write(f"# Second range ({range2[0]}, {range2[1]}) then First range ({range1[0]}, {range1[1]})\n")
    for t, val in zip(merged_time, merged_val):
        f.write(f"{t:.8f}; {val:.8f}\n")

print(f"✅ Збережено у {output_file}")
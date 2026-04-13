import numpy as np

# === CONFIGURATION ===
input_txt = "auto_cal.txt"      # your file with pixel x, y
output_txt = "auto_cal_um_pF.txt"

# Axis calibration — change if you used different ranges
x_min_um, x_max_um = -6.0, 6.0          # µm
y_min_pf, y_max_pf = 1.043, 1.327         # pF

# Define calibration anchors
# These are the pixel coordinates of the known points on your plot
x_pix_neg6 = 0.07459261661752062  # pixel x position for -6 µm
x_pix_pos6 = 0.9103064731604943  # pixel x position for +6 µm
y_pix_low_pf =  0.9153428079215163  # pixel y for lowest capacitance (≈1.05 pF)
y_pix_high_pf = 0.07917905716043805 # pixel y for highest capacitance (≈1.35 pF)

data = np.loadtxt(input_txt, delimiter=",")
x_pix, y_pix = data[:, 0], data[:, 1]

x_pix_min, x_pix_max = x_pix_neg6, x_pix_pos6
y_pix_min, y_pix_max = y_pix_low_pf, y_pix_high_pf

print(f"Pixel X range: {x_pix_min:.2f} – {x_pix_max:.2f}")
print(f"Pixel Y range: {y_pix_min:.2f} – {y_pix_max:.2f}")

# === Convert ===
x_um = x_min_um + (x_pix - x_pix_min) / (x_pix_max - x_pix_min) * (x_max_um - x_min_um)
# y-axis is inverted (top of image = higher pF)
y_pf = y_max_pf - (y_pix - y_pix_min) / (y_pix_max - y_pix_min) * (y_max_pf - y_min_pf)

# === Save result ===
np.savetxt(output_txt, np.column_stack((x_um, y_pf)),
           fmt="%.5f\t%.6f", header="Displacement_um\tCapacitance_pF")

print(f"✅ Saved calibrated data to {output_txt}")

# === Report endpoints ===
idx_min = np.argmin(np.abs(x_um - (-6.0)))
idx_max = np.argmin(np.abs(x_um - 6.0))

print(f"At -6 µm: C = {y_pf[idx_min]:.6f} pF")
print(f"At +6 µm: C = {y_pf[idx_max]:.6f} pF")
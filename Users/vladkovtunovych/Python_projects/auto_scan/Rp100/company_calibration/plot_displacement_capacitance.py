import matplotlib.pyplot as plt
import numpy as np

# Read the data file
data_file = '/Users/vladkovtunovych/Desktop/auto_scan/Rp100/company_calibration/auto_cal_um_pF.txt'

displacement = []
capacitance = []

with open(data_file, 'r') as f:
    for line in f:
        if line.startswith('#'):
            continue
        if line.strip():  # Skip empty lines
            parts = line.strip().split('\t')
            if len(parts) == 2:
                displacement.append(float(parts[0]))
                capacitance.append(float(parts[1]))

# Convert to numpy arrays
displacement = np.array(displacement)
capacitance = np.array(capacitance)

# Theoretical model parameters (provided)
alpha = 43.16  # um * pF
d0 = 43.47     # um
Cp = 0.1769    # pF

# Compute theoretical capacitance for each displacement: C_i = α / (d_i + d_0) + C_p
capacitance_theoretical = alpha / (displacement + d0) + Cp

# Calculate residuals and R-squared
residuals = capacitance - capacitance_theoretical
ss_res = np.sum(residuals**2)
ss_tot = np.sum((capacitance - np.mean(capacitance))**2)
r_squared = 1 - (ss_res / ss_tot)
rmse = np.sqrt(np.mean(residuals**2))

# Create the plot
plt.figure(figsize=(12, 6))
# plt.plot(displacement, capacitance, 'b.', markersize=5, alpha=0.6, label='Measured data')

# Sort for smooth theoretical curve
sort_idx = np.argsort(displacement)
plt.plot(displacement[sort_idx], capacitance_theoretical[sort_idx], 'r-', linewidth=2, 
         label=f'C = α/(d+d₀)+Cₚ\nα={alpha:.2f} μm·pF, d₀={d0:.2f} μm, Cₚ={Cp:.4f} pF')

plt.xlabel('Displacement (μm)', fontsize=16)
plt.ylabel('Capacitance (pF)', fontsize=16)
plt.title('Capacitance vs Displacement', fontsize=16, fontweight='bold')
plt.grid(True, alpha=0.3)
plt.legend(loc='best', fontsize=14)
plt.tick_params(axis='both', which='major', labelsize=16 - 2)
# Print statistics
mean_cap = np.mean(capacitance)
std_cap = np.std(capacitance)

print(f"Theoretical Model Parameters:")
print(f"α (alpha) = {alpha:.2f} μm·pF")
print(f"d₀ = {d0:.2f} μm")
print(f"Cₚ (parasitic) = {Cp:.4f} pF")
print(f"\nFit Quality:")
print(f"R² = {r_squared:.6f}")
print(f"RMSE = {rmse:.4f} pF")
print(f"\nData Statistics:")
print(f"Displacement range: {displacement.min():.2f} to {displacement.max():.2f} μm")
print(f"Capacitance range: {capacitance.min():.2f} to {capacitance.max():.2f} pF")
print(f"Mean Capacitance: {mean_cap:.2f} pF")
print(f"Std Deviation: {std_cap:.2f} pF")
print(f"Total data points: {len(displacement)}")

plt.tight_layout()
plt.show()

import numpy as np
import pandas as pd
from scipy import fft
import tkinter as tk
from tkinter import ttk, messagebox
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure


# Plot limits - adjust these to cut the data
xmin = -43000
xmax = 0
ymin = None  # Set to None for auto-scaling, or specify a value
ymax = None  # Set to None for auto-scaling, or specify a value
Lfont = 20  # Label font size
y_unit = 'Hz'  # Options: 'auto', 'Hz', 'kHz', 'MHz' - Set which unit to display on y-axis
y_decimals = 0  # Number of decimal places to show on y-axis
use_offset = True  # Set to True to subtract base MHz and show offset label, False to show full values
bins = 10.0  # Bin size in seconds for averaging
base_freq_mhz = 9.879  # Get MHz value as integer
show_raw_data = False  # Set to False to hide raw data and only show averaged data

# Noise subtraction settings
subtract_noise = False  # Set to True to enable noise subtraction
noise_xmin = -25000  # Start of noise reference region
noise_xmax = 0  # End of noise reference region
n_frequencies_to_remove = 100  # Number of dominant noise frequencies to remove (try 50-500 for smoother results)

# Read the data file'
data_file = '/Users/vladkovtunovych/LAO/LAO_long_stb_70V.txt'

# Skip the header lines (lines starting with %)
time_data = []
frequency_data = []

with open(data_file, 'r') as f:
    for line in f:
        if line.startswith('%'):
            continue
        if line.strip():  # Skip empty lines
            parts = line.strip().split(';')
            if len(parts) == 2:
                time_data.append(float(parts[0]))
                frequency_data.append(float(parts[1]))

# Convert to numpy arrays
time_data = np.array(time_data)
frequency_data = np.array(frequency_data)

# Noise subtraction (if enabled)
if subtract_noise:
    # Extract noise reference region
    noise_mask = (time_data >= noise_xmin) & (time_data <= noise_xmax)
    noise_time = time_data[noise_mask]
    noise_freq = frequency_data[noise_mask]
    
    if len(noise_freq) > 10:
        # Sort noise data by time to ensure even spacing
        sort_idx = np.argsort(noise_time)
        noise_time_sorted = noise_time[sort_idx]
        noise_freq_sorted = noise_freq[sort_idx]
        
        # Calculate sampling rate from noise region
        dt = np.median(np.diff(noise_time_sorted))
        sampling_rate = 1.0 / dt
        
        # Perform FFT on noise region
        noise_fft = fft.rfft(noise_freq_sorted)
        noise_freqs = fft.rfftfreq(len(noise_freq_sorted), dt)
        noise_power = np.abs(noise_fft) ** 2
        
        # Find dominant frequencies in noise (exclude DC component)
        dominant_indices = np.argsort(noise_power[1:])[-n_frequencies_to_remove:] + 1
        dominant_freqs = noise_freqs[dominant_indices]
        
        print(f"FFT-based noise removal:")
        print(f"  Noise region: {noise_xmin} to {noise_xmax} s ({len(noise_freq)} points)")
        print(f"  Sampling rate: {sampling_rate:.4f} Hz (dt: {dt:.2f} s)")
        print(f"  Removing {n_frequencies_to_remove} dominant frequencies:")
        for i, freq_hz in enumerate(sorted(dominant_freqs)):
            period_s = 1.0 / freq_hz if freq_hz > 0 else np.inf
            print(f"    {i+1}. {freq_hz:.6f} Hz (period: {period_s:.1f} s)")
        
        # Create filter: reconstruct noise signal from dominant frequencies
        noise_model = np.zeros_like(noise_freq_sorted)
        for idx in dominant_indices:
            # Extract amplitude and phase
            amplitude = np.abs(noise_fft[idx]) / len(noise_freq_sorted) * 2
            phase = np.angle(noise_fft[idx])
            freq_hz = noise_freqs[idx]
            
            # Add this frequency component to noise model
            noise_model += amplitude * np.cos(2 * np.pi * freq_hz * noise_time_sorted + phase)
        
        # Now apply this noise model to ALL data
        # Sort all data by time
        all_sort_idx = np.argsort(time_data)
        time_data_sorted = time_data[all_sort_idx]
        frequency_data_sorted = frequency_data[all_sort_idx]
        
        # Reconstruct noise pattern for all data points
        all_noise_model = np.zeros_like(frequency_data_sorted)
        for idx in dominant_indices:
            amplitude = np.abs(noise_fft[idx]) / len(noise_freq_sorted) * 2
            phase = np.angle(noise_fft[idx])
            freq_hz = noise_freqs[idx]
            all_noise_model += amplitude * np.cos(2 * np.pi * freq_hz * time_data_sorted + phase)
        
        # Subtract noise model from all data
        frequency_data_cleaned = frequency_data_sorted - all_noise_model
        
        # Restore original order
        restore_order = np.argsort(all_sort_idx)
        frequency_data = frequency_data_cleaned[restore_order]
        
        print(f"  Noise removed from all {len(frequency_data)} data points")
    else:
        print("Warning: Not enough data points in noise region for FFT analysis")

# Filter data for the x-axis range
mask = (time_data >= xmin) & (time_data <= xmax)

# Add y-axis filtering if limits are specified
if ymin is not None:
    mask = mask & (frequency_data >= ymin)
if ymax is not None:
    mask = mask & (frequency_data <= ymax)

filtered_time = time_data[mask]
filtered_frequency = frequency_data[mask]

# Calculate average every half second
df = pd.DataFrame({'time': filtered_time, 'frequency': filtered_frequency})
df = df.sort_values('time')

# Create 0.5 second bins
bin_edges = np.arange(df['time'].min(), df['time'].max() + bins, bins)
df['time_bin'] = pd.cut(df['time'], bins=bin_edges, labels=False, include_lowest=True)

# Calculate average for each bin
averaged = df.groupby('time_bin').agg({
    'time': 'mean',
    'frequency': 'mean'
}).reset_index(drop=True)

# Create the plot
plt.figure(figsize=(8, 6))

# Calculate offset if needed
if use_offset:
    # Determine which frequency values to use for base calculation
    if ymin is not None and ymax is not None:
        freq_for_base = np.array([ymin, ymax])
    else:
        freq_for_base = filtered_frequency
    
    # Calculate the base frequency (in MHz) for offset display
    
    base_freq_hz = base_freq_mhz * 1e6  # Convert back to Hz
    
    # Apply offset
    filtered_frequency_offset = filtered_frequency - base_freq_hz
    averaged_frequency_offset = averaged['frequency'] - base_freq_hz
else:
    # No offset
    filtered_frequency_offset = filtered_frequency
    averaged_frequency_offset = averaged['frequency']

# Determine the range of frequencies to choose appropriate unit
if ymin is not None and ymax is not None:
    freq_range = ymax - ymin
else:
    freq_range = filtered_frequency_offset.max() - filtered_frequency_offset.min()

# Automatically select unit based on range or manual selection
if y_unit == 'auto':
    if freq_range >= 1e6:  # Range is >= 1 MHz
        freq_unit = 'MHz'
        freq_scale = 1e6
    elif freq_range >= 1e3:  # Range is >= 1 kHz
        freq_unit = 'kHz'
        freq_scale = 1e3
    else:  # Range is < 1 kHz
        freq_unit = 'Hz'
        freq_scale = 1
elif y_unit == 'Hz':
    freq_unit = 'Hz'
    freq_scale = 1
elif y_unit == 'kHz':
    freq_unit = 'kHz'
    freq_scale = 1e3
elif y_unit == 'MHz':
    freq_unit = 'MHz'
    freq_scale = 1e6

# Scale the data for plotting
filtered_frequency_scaled = filtered_frequency_offset / freq_scale
averaged_frequency_scaled = averaged_frequency_offset / freq_scale

# Store original data for manual frequency removal
original_frequency_data = frequency_data.copy()
manual_frequencies_to_remove = []  # List of (freq_hz, amplitude) tuples

# Display statistics for filtered data
mean_freq = np.mean(filtered_frequency)
std_freq = np.std(filtered_frequency)
print(f"Statistics for visible range ({xmin} to {xmax} s):")
print(f"Mean Frequency: {mean_freq:.2f} Hz")
print(f"Std Deviation: {std_freq:.2f} Hz")
print(f"Min Frequency: {filtered_frequency.min():.2f} Hz")
print(f"Max Frequency: {filtered_frequency.max():.2f} Hz")
print(f"Data points in range: {len(filtered_time)}")
print(f"Display unit: {freq_unit} (range: {freq_range:.2f} Hz)")
if use_offset:
    print(f"Base frequency (offset): {base_freq_mhz} MHz ({base_freq_hz:.0f} Hz)")

# Create Tkinter GUI
class FrequencyRemoverGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Manual Frequency Removal Tool")
        self.root.geometry("1400x800")
        
        # Create main container
        main_frame = ttk.Frame(root)
        main_frame.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        # Left side - Plot
        plot_frame = ttk.Frame(main_frame)
        plot_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        
        # Create matplotlib figure
        self.fig = Figure(figsize=(10, 6), dpi=100)
        self.ax = self.fig.add_subplot(111)
        
        # Create canvas
        self.canvas = FigureCanvasTkAgg(self.fig, master=plot_frame)
        self.canvas.draw()
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        
        # Add toolbar
        toolbar = NavigationToolbar2Tk(self.canvas, plot_frame)
        toolbar.update()
        
        # Right side - Controls
        control_frame = ttk.Frame(main_frame, width=300)
        control_frame.pack(side=tk.RIGHT, fill=tk.BOTH, padx=(10, 0))
        control_frame.pack_propagate(False)
        
        # Title
        ttk.Label(control_frame, text="Frequency Removal", 
                 font=('Arial', 14, 'bold')).pack(pady=(0, 10))
        
        # Period input
        period_frame = ttk.LabelFrame(control_frame, text="Period (s)", padding=10)
        period_frame.pack(fill=tk.X, pady=5)
        
        self.period_var = tk.StringVar(value="1000.0")
        self.period_entry = ttk.Entry(period_frame, textvariable=self.period_var, font=('Arial', 12))
        self.period_entry.pack(fill=tk.X)
        
        # Frequency hint
        self.freq_label = ttk.Label(period_frame, text="Frequency: 0.001000 Hz", 
                                      font=('Arial', 9), foreground='gray')
        self.freq_label.pack()
        self.period_var.trace_add('write', lambda *args: self.update_frequency_label())
        
        # Amplitude input
        amp_frame = ttk.LabelFrame(control_frame, text="Amplitude (Hz)", padding=10)
        amp_frame.pack(fill=tk.X, pady=5)
        
        self.amp_var = tk.StringVar(value="10.0")
        self.amp_entry = ttk.Entry(amp_frame, textvariable=self.amp_var, font=('Arial', 12))
        self.amp_entry.pack(fill=tk.X)
        
        # Buttons
        button_frame = ttk.Frame(control_frame)
        button_frame.pack(fill=tk.X, pady=10)
        
        self.add_btn = ttk.Button(button_frame, text="Add Frequency", 
                                   command=self.add_frequency)
        self.add_btn.pack(fill=tk.X, pady=2)
        
        self.remove_btn = ttk.Button(button_frame, text="Remove Last", 
                                      command=self.remove_last_frequency)
        self.remove_btn.pack(fill=tk.X, pady=2)
        
        self.clear_btn = ttk.Button(button_frame, text="Clear All", 
                                     command=self.clear_all_frequencies)
        self.clear_btn.pack(fill=tk.X, pady=2)
        
        # List of removed frequencies
        list_frame = ttk.LabelFrame(control_frame, text="Removed Frequencies", padding=5)
        list_frame.pack(fill=tk.BOTH, expand=True, pady=5)
        
        # Scrollbar
        scrollbar = ttk.Scrollbar(list_frame)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        
        # Listbox
        self.freq_listbox = tk.Listbox(list_frame, yscrollcommand=scrollbar.set,
                                        font=('Courier', 9), height=15)
        self.freq_listbox.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.config(command=self.freq_listbox.yview)
        
        # Status bar
        self.status_var = tk.StringVar(value="Ready")
        status_bar = ttk.Label(control_frame, textvariable=self.status_var, 
                              relief=tk.SUNKEN, anchor=tk.W)
        status_bar.pack(fill=tk.X, pady=(5, 0))
        
        # Initial plot
        self.update_plot()
    
    def update_frequency_label(self):
        """Update frequency label when period changes"""
        try:
            period = float(self.period_var.get())
            if period > 0:
                freq = 1.0 / period
                self.freq_label.config(text=f"Frequency: {freq:.6f} Hz")
            else:
                self.freq_label.config(text="Frequency: Invalid")
        except:
            self.freq_label.config(text="Frequency: ---")
    
    def remove_manual_frequencies(self):
        """Remove manually specified frequencies from the data"""
        global frequency_data, filtered_frequency, filtered_frequency_offset
        global filtered_frequency_scaled, averaged_frequency_scaled
        
        if not manual_frequencies_to_remove:
            frequency_data = original_frequency_data.copy()
        else:
            # Sort all data by time for frequency reconstruction
            all_sort_idx = np.argsort(time_data)
            time_data_sorted = time_data[all_sort_idx]
            frequency_data_sorted = original_frequency_data[all_sort_idx]
            
            # Calculate sampling rate
            dt = np.median(np.diff(time_data_sorted))
            
            # Reconstruct and subtract each manual frequency
            manual_noise_model = np.zeros_like(frequency_data_sorted)
            for freq_hz, amplitude in manual_frequencies_to_remove:
                manual_noise_model += amplitude * np.cos(2 * np.pi * freq_hz * time_data_sorted)
            
            # Subtract manual noise model
            frequency_data_cleaned = frequency_data_sorted - manual_noise_model
            
            # Restore original order
            restore_order = np.argsort(all_sort_idx)
            frequency_data = frequency_data_cleaned[restore_order]
        
        # Refilter data
        mask = (time_data >= xmin) & (time_data <= xmax)
        if ymin is not None:
            mask = mask & (frequency_data >= ymin)
        if ymax is not None:
            mask = mask & (frequency_data <= ymax)
        
        filtered_frequency = frequency_data[mask]
        
        # Recalculate offset and scaling
        if use_offset:
            filtered_frequency_offset = filtered_frequency - base_freq_hz
        else:
            filtered_frequency_offset = filtered_frequency
        
        filtered_frequency_scaled = filtered_frequency_offset / freq_scale
        
        # Recalculate averaging
        df = pd.DataFrame({'time': filtered_time, 'frequency': filtered_frequency})
        df = df.sort_values('time')
        bin_edges = np.arange(df['time'].min(), df['time'].max() + bins, bins)
        df['time_bin'] = pd.cut(df['time'], bins=bin_edges, labels=False, include_lowest=True)
        averaged = df.groupby('time_bin').agg({
            'time': 'mean',
            'frequency': 'mean'
        }).reset_index(drop=True)
        
        if use_offset:
            averaged_frequency_offset = averaged['frequency'] - base_freq_hz
        else:
            averaged_frequency_offset = averaged['frequency']
        
        averaged_frequency_scaled = averaged_frequency_offset / freq_scale
        
        return averaged
    
    def update_plot(self):
        """Update the plot with current frequency removals"""
        averaged = self.remove_manual_frequencies()
        
        # Clear and redraw
        self.ax.clear()
        
        if show_raw_data:
            self.ax.plot(filtered_time, filtered_frequency_scaled, linewidth=2, 
                        alpha=0.5, label='Raw data')
        self.ax.plot(averaged['time'], averaged_frequency_scaled, linewidth=2, 
                    color='red', label=f'Average ({bins}s bins)')
        
        self.ax.set_xlabel('Time (s)', fontsize=Lfont)
        self.ax.set_ylabel(f'Frequency ({freq_unit})', fontsize=Lfont)
        self.ax.set_title('Frequency vs Time - Manual Noise Removal', fontsize=Lfont)
        self.ax.grid(True, alpha=0.3)
        self.ax.set_xlim(xmin, xmax)
        
        # Set y-axis limits
        if ymin is not None and ymax is not None:
            if use_offset:
                self.ax.set_ylim((ymin - base_freq_hz) / freq_scale, 
                                (ymax - base_freq_hz) / freq_scale)
            else:
                self.ax.set_ylim(ymin / freq_scale, ymax / freq_scale)
        else:
            self.ax.set_ylim(filtered_frequency_scaled.min(), 
                            filtered_frequency_scaled.max())
        
        # Format y-axis
        self.ax.ticklabel_format(style='plain', axis='y', useOffset=False)
        self.ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.{y_decimals}f}"))
        
        # Add offset text
        if use_offset:
            offset_text = f'+{base_freq_mhz} MHz'
            self.ax.text(0.02, 0.98, offset_text, transform=self.ax.transAxes, 
                     fontsize=Lfont, verticalalignment='top',
                     bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
        
        self.ax.legend(loc='best', fontsize=14)
        self.ax.tick_params(axis='both', which='major', labelsize=Lfont - 2)
        
        self.fig.tight_layout()
        self.canvas.draw()
        
        # Update list
        self.update_removed_list()
    
    def update_removed_list(self):
        """Update the listbox showing removed frequencies"""
        self.freq_listbox.delete(0, tk.END)
        
        if manual_frequencies_to_remove:
            for i, (freq_hz, amp) in enumerate(manual_frequencies_to_remove, 1):
                period_s = 1.0 / freq_hz if freq_hz > 0 else np.inf
                self.freq_listbox.insert(tk.END, 
                    f"{i}. {freq_hz:.6f} Hz (T={period_s:.1f}s)")
                self.freq_listbox.insert(tk.END, 
                    f"   Amplitude: {amp:.2f} Hz")
        else:
            self.freq_listbox.insert(tk.END, "No frequencies removed yet")
    
    def add_frequency(self):
        """Add frequency to removal list"""
        try:
            # Force update from entry widgets
            self.period_entry.update()
            self.amp_entry.update()
            
            # Get the actual text from the entry widgets
            period_text = self.period_entry.get()
            amp_text = self.amp_entry.get()
            
            print(f"\n--- Adding Frequency ---")
            print(f"Period text from entry: '{period_text}'")
            print(f"Amplitude text from entry: '{amp_text}'")
            
            period_s = float(period_text)
            amplitude = float(amp_text)
            
            if period_s <= 0:
                messagebox.showerror("Error", "Period must be positive")
                return
            
            freq_hz = 1.0 / period_s
            
            # Debug output
            print(f"Period entered: {period_s} s")
            print(f"Calculated frequency: {freq_hz:.10f} Hz")
            print(f"Amplitude: {amplitude:.2f} Hz")
            
            manual_frequencies_to_remove.append((freq_hz, amplitude))
            self.status_var.set(f"Added: Period={period_s:.1f}s, Freq={freq_hz:.6f}Hz")
            print(f"Successfully added to list. Total frequencies: {len(manual_frequencies_to_remove)}")
            self.update_plot()
            
        except ValueError as e:
            print(f"Error converting values: {e}")
            messagebox.showerror("Error", "Please enter valid numbers")
    
    def remove_last_frequency(self):
        """Remove the last added frequency"""
        if manual_frequencies_to_remove:
            removed = manual_frequencies_to_remove.pop()
            self.status_var.set(f"Removed: {removed[0]:.6f} Hz")
            print(f"Removed: {removed[0]:.6f} Hz")
            self.update_plot()
        else:
            messagebox.showinfo("Info", "No frequencies to remove")
    
    def clear_all_frequencies(self):
        """Clear all manually removed frequencies"""
        if manual_frequencies_to_remove:
            manual_frequencies_to_remove.clear()
            self.status_var.set("Cleared all removals")
            print("Cleared all manual frequency removals")
            self.update_plot()
        else:
            messagebox.showinfo("Info", "No frequencies to clear")

# Create and run GUI
print("\n" + "="*60)
print("MANUAL FREQUENCY REMOVAL GUI (Tkinter)")
print("="*60)
print("Instructions:")
print("1. Enter the period (s) of the noise oscillation")
print("2. Enter the amplitude (Hz) of that frequency component")
print("3. Click 'Add Frequency' to remove it from the plot")
print("4. Add multiple frequencies as needed")
print("5. Use 'Remove Last' to undo or 'Clear All' to reset")
print("="*60)

root = tk.Tk()
app = FrequencyRemoverGUI(root)
root.mainloop()

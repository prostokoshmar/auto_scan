import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime
import os

# =====================================================
# CONFIGURATION SETTINGS
# =====================================================

# Input/Output settings
input_file = '/Users/vladkovtunovych/Downloads/meas_plotter_20251115_195714.txt'
output_dir = '/Users/vladkovtunovych/Desktop/auto_scan/Rp100'

# Processing settings
segment_duration = 300  # Duration of each segment in seconds
max_jump_threshold = 0.0  # Maximum allowed jump between segments (Hz)
preserve_small_variations = True  # Keep small variations within segments
create_plots = True
show_segments = True  # Show segment boundaries on plots

# =====================================================
# MAIN PROCESSING FUNCTION
# =====================================================

def process_linear_segments():
    """Automatically create 100-second segments and make them horizontal while preserving small variations"""
    
    print(f"Processing automatic 100-second segments")
    print(f"Input file: {input_file}")
    print(f"Segment duration: {segment_duration} seconds")
    print(f"Max jump threshold: {max_jump_threshold} Hz")
    
    # Read the data file
    time_data = []
    frequency_data = []
    
    try:
        with open(input_file, 'r') as f:
            for line in f:
                if line.startswith('%'):
                    continue
                if line.strip():  # Skip empty lines
                    parts = line.strip().split(';')
                    if len(parts) == 2:
                        time_data.append(float(parts[0]))
                        frequency_data.append(float(parts[1]))
    except FileNotFoundError:
        print(f"Error: Could not find input file {input_file}")
        return
    except Exception as e:
        print(f"Error reading file: {e}")
        return
    
    # Convert to numpy arrays
    time_data = np.array(time_data)
    frequency_data = np.array(frequency_data)
    corrected_frequency = frequency_data.copy()
    
    print(f"Loaded {len(time_data)} data points")
    
    # Determine time range and create segments automatically
    min_time = time_data.min()
    max_time = time_data.max()
    print(f"Time range: {min_time:.1f}s to {max_time:.1f}s")
    
    # Create segments every 100 seconds
    segments = []
    current_time = min_time
    while current_time < max_time:
        segment_end = min(current_time + segment_duration, max_time)
        segments.append((current_time, segment_end))
        current_time = segment_end
    
    print(f"Created {len(segments)} automatic segments")
    
    # Process each segment with continuity and small variation preservation
    segment_info = []
    last_segment_level = None  # Track frequency level of previous segment
    
    for i, (start_time, end_time) in enumerate(segments):
        print(f"\nProcessing segment {i+1}/{len(segments)}: {start_time:.1f}s to {end_time:.1f}s")
        
        # Find data points in this segment
        mask = (time_data >= start_time) & (time_data <= end_time)
        segment_indices = np.where(mask)[0]
        
        if len(segment_indices) < 2:
            print(f"  Warning: Not enough data points in segment {i+1}")
            continue
            
        segment_time = time_data[segment_indices]
        segment_freq = frequency_data[segment_indices]
        
        # Calculate statistics for this segment
        mean_freq = np.mean(segment_freq)
        std_freq = np.std(segment_freq)
        
        # Calculate linear trend to remove
        coeffs = np.polyfit(segment_time, segment_freq, 1)
        slope = coeffs[0]
        
        # Determine the horizontal level for this segment
        if last_segment_level is None:
            # First segment: use mean frequency
            horizontal_level = mean_freq
        else:
            # Check if there would be a big jump
            potential_level = mean_freq
            jump_size = abs(potential_level - last_segment_level)
            
            if jump_size > max_jump_threshold:
                # Limit the jump to preserve continuity
                if potential_level > last_segment_level:
                    horizontal_level = last_segment_level + max_jump_threshold
                else:
                    horizontal_level = last_segment_level - max_jump_threshold
                print(f"  Limited jump from {last_segment_level:.2f} to {horizontal_level:.2f} Hz (was {potential_level:.2f})")
            else:
                horizontal_level = potential_level
        
        if preserve_small_variations:
            # Remove linear trend but keep small deviations
            linear_trend = slope * segment_time + (coeffs[1])
            deviations = segment_freq - linear_trend
            
            # Limit deviations to reasonable range (e.g., ±2 standard deviations)
            max_deviation = min(2 * std_freq, 3.0)  # Max 3Hz deviation or 2 std
            limited_deviations = np.clip(deviations, -max_deviation, max_deviation)
            
            # Apply to horizontal level
            corrected_frequency[segment_indices] = horizontal_level + limited_deviations
        else:
            # Pure horizontal segments
            corrected_frequency[segment_indices] = horizontal_level
        
        # Update last segment level for next iteration
        last_segment_level = horizontal_level
        
        # Store segment info for reporting
        segment_info.append({
            'segment': i+1,
            'time_range': (start_time, end_time),
            'data_points': len(segment_indices),
            'original_mean': mean_freq,
            'original_std': std_freq,
            'original_slope': slope,
            'horizontal_level': horizontal_level,
            'freq_range_before': (segment_freq.min(), segment_freq.max()),
            'freq_range_after': (corrected_frequency[segment_indices].min(), corrected_frequency[segment_indices].max())
        })
        
        print(f"  Data points: {len(segment_indices)}")
        print(f"  Original: mean={mean_freq:.2f} Hz, std={std_freq:.2f} Hz, slope={slope:.6f} Hz/s")
        print(f"  Corrected: horizontal_level={horizontal_level:.2f} Hz")
        print(f"  Range: {segment_freq.min():.1f}-{segment_freq.max():.1f} → {corrected_frequency[segment_indices].min():.1f}-{corrected_frequency[segment_indices].max():.1f} Hz")
    
    # Save corrected data
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    original_filename = os.path.basename(input_file)
    output_filename = f"linear_corrected_{original_filename}"
    output_file = os.path.join(output_dir, output_filename)
    
    with open(output_file, 'w') as f:
        f.write(f"% Linear segments corrected frequency data (100s segments)\n")
        f.write(f"% Original file: {original_filename}\n")
        f.write(f"% Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"% Segment duration: {segment_duration} seconds\n")
        f.write(f"% Max jump threshold: {max_jump_threshold} Hz\n")
        f.write(f"% Preserve small variations: {preserve_small_variations}\n")
        f.write(f"% Total segments: {len(segments)}\n")
        f.write(f"% Columns: Time(s); Corrected_Frequency(Hz)\n")
        f.write("%\n")
        
        for i in range(len(time_data)):
            f.write(f"{time_data[i]:.6f};{corrected_frequency[i]:.6f}\n")
    
    print(f"\nCorrected data saved to: {output_file}")
    
    # Save detailed analysis
    analysis_file = os.path.join(output_dir, f"linear_correction_analysis_{timestamp}.txt")
    with open(analysis_file, 'w') as f:
        f.write(f"Automatic Linear Segments Correction Analysis\n")
        f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Original file: {original_filename}\n")
        f.write(f"Segment duration: {segment_duration} seconds\n")
        f.write(f"Max jump threshold: {max_jump_threshold} Hz\n")
        f.write(f"Preserve small variations: {preserve_small_variations}\n\n")
        
        for info in segment_info:
            f.write(f"Segment {info['segment']}: {info['time_range'][0]:.1f}s to {info['time_range'][1]:.1f}s\n")
            f.write(f"  Data points: {info['data_points']}\n")
            f.write(f"  Original mean: {info['original_mean']:.2f} Hz, std: {info['original_std']:.2f} Hz\n")
            f.write(f"  Original slope: {info['original_slope']:.6f} Hz/s\n")
            f.write(f"  Horizontal level: {info['horizontal_level']:.2f} Hz\n")
            f.write(f"  Range before: {info['freq_range_before'][0]:.1f} to {info['freq_range_before'][1]:.1f} Hz\n")
            f.write(f"  Range after: {info['freq_range_after'][0]:.1f} to {info['freq_range_after'][1]:.1f} Hz\n\n")
    
    print(f"Analysis saved to: {analysis_file}")
    
    # Create comparison plots
    if create_plots:
        create_comparison_plots(time_data, frequency_data, corrected_frequency, segments, timestamp)
    
    # Print summary statistics
    print_summary_statistics(time_data, frequency_data, corrected_frequency, segment_info)
    
    return {
        'output_file': output_file,
        'analysis_file': analysis_file,
        'segments_processed': len(segment_info),
        'total_points': len(time_data),
        'segments': segments
    }

def create_comparison_plots(time_data, original_freq, corrected_freq, segments, timestamp):
    """Create comparison plots showing original vs corrected data"""
    
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(15, 12))
    
    # Colors for segments
    colors = ['red', 'green', 'blue', 'orange', 'purple']
    
    # Plot 1: Original data with segment highlights
    ax1.plot(time_data, original_freq, linewidth=1, alpha=0.7, color='black', label='Original data')
    
    for i, (start_time, end_time) in enumerate(segments):
        mask = (time_data >= start_time) & (time_data <= end_time)
        if np.any(mask):
            ax1.plot(time_data[mask], original_freq[mask], linewidth=2, 
                    color=colors[i % len(colors)], label=f'Segment {i+1}: {start_time}s to {end_time}s')
            
            # Add vertical lines for segment boundaries
            if show_segments:
                ax1.axvline(start_time, color=colors[i % len(colors)], linestyle='--', alpha=0.5)
                ax1.axvline(end_time, color=colors[i % len(colors)], linestyle='--', alpha=0.5)
    
    ax1.set_xlabel('Time (s)', fontsize=12)
    ax1.set_ylabel('Original Frequency (Hz)', fontsize=12)
    ax1.set_title('Original Data with Segments to Correct', fontsize=14)
    ax1.grid(True, alpha=0.3)
    ax1.legend()
    
    # Plot 2: Corrected data with segment highlights  
    ax2.plot(time_data, corrected_freq, linewidth=1, alpha=0.7, color='black', label='Corrected data')
    
    for i, (start_time, end_time) in enumerate(segments):
        mask = (time_data >= start_time) & (time_data <= end_time)
        if np.any(mask):
            ax2.plot(time_data[mask], corrected_freq[mask], linewidth=2, 
                    color=colors[i % len(colors)], label=f'Segment {i+1}: {start_time}s to {end_time}s')
            
            # Add vertical lines for segment boundaries
            if show_segments:
                ax2.axvline(start_time, color=colors[i % len(colors)], linestyle='--', alpha=0.5)
                ax2.axvline(end_time, color=colors[i % len(colors)], linestyle='--', alpha=0.5)
    
    ax2.set_xlabel('Time (s)', fontsize=12)
    ax2.set_ylabel('Corrected Frequency (Hz)', fontsize=12)
    ax2.set_title('Corrected Data (Linear Segments Made Horizontal)', fontsize=14)
    ax2.grid(True, alpha=0.3)
    ax2.legend()
    
    # Plot 3: Overlay comparison
    ax3.plot(time_data, original_freq, linewidth=1, alpha=0.5, color='blue', label='Original')
    ax3.plot(time_data, corrected_freq, linewidth=1, alpha=0.7, color='red', label='Corrected')
    
    # Highlight segments
    for i, (start_time, end_time) in enumerate(segments):
        if show_segments:
            ax3.axvspan(start_time, end_time, alpha=0.2, color=colors[i % len(colors)], 
                       label=f'Segment {i+1}' if i < 3 else '')
    
    ax3.set_xlabel('Time (s)', fontsize=12)
    ax3.set_ylabel('Frequency (Hz)', fontsize=12)
    ax3.set_title('Comparison: Original vs Corrected', fontsize=14)
    ax3.grid(True, alpha=0.3)
    ax3.legend()
    
    plt.tight_layout()
    
    # Save plot
    plot_file = os.path.join(output_dir, f"linear_correction_plot_{timestamp}.png")
    plt.savefig(plot_file, dpi=300, bbox_inches='tight')
    print(f"Comparison plot saved to: {plot_file}")
    
    plt.show()

def print_summary_statistics(time_data, original_freq, corrected_freq, segment_info):
    """Print comprehensive statistics"""
    
    print(f"\n{'='*60}")
    print(f"LINEAR CORRECTION SUMMARY")
    print(f"{'='*60}")
    
    print(f"\nOverall Statistics:")
    print(f"Total data points: {len(time_data)}")
    print(f"Time range: {time_data.min():.1f}s to {time_data.max():.1f}s")
    print(f"Original frequency range: {original_freq.min():.2f} to {original_freq.max():.2f} Hz")
    print(f"Corrected frequency range: {corrected_freq.min():.2f} to {corrected_freq.max():.2f} Hz")
    
    print(f"\nStandard Deviation:")
    print(f"Original: {np.std(original_freq):.4f} Hz")
    print(f"Corrected: {np.std(corrected_freq):.4f} Hz")
    print(f"Change: {((np.std(corrected_freq) - np.std(original_freq))/np.std(original_freq)*100):+.1f}%")
    
    print(f"\nSegments Processed: {len(segment_info)}")
    for info in segment_info[:5]:  # Show first 5 segments
        print(f"Segment {info['segment']}: {info['time_range'][0]:.1f}s to {info['time_range'][1]:.1f}s")
        print(f"  Horizontal level: {info['horizontal_level']:.2f} Hz")
        print(f"  Original slope: {info['original_slope']:.6f} Hz/s")
    
    if len(segment_info) > 5:
        print(f"... and {len(segment_info) - 5} more segments")

# =====================================================
# EXECUTION
# =====================================================

if __name__ == "__main__":
    result = process_linear_segments()
    
    if result:
        print(f"\n{'='*60}")
        print("PROCESSING COMPLETE!")
        print(f"{'='*60}")
        print(f"Output file: {result['output_file']}")
        print(f"Analysis file: {result['analysis_file']}")
        print(f"Segments processed: {result['segments_processed']}")
        print(f"Segment duration: {segment_duration} seconds")
        print(f"Total data points: {result['total_points']}")
        
        print(f"\nTo use the corrected data in your plotter:")
        print(f"Change the data_file path to: {result['output_file']}")
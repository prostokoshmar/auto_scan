import pandas as pd
import sys

def cut_time_ranges(input_file, output_file, time_ranges):
    """
    Cut and save data from specified time ranges.
    
    Parameters:
    - input_file: path to input CSV file
    - output_file: path to output CSV file
    - time_ranges: list of tuples [(start1, end1), (start2, end2), ...]
    """
    # Read the CSV file, skipping comment lines
    df = pd.read_csv(input_file, comment='#')
    
    # Filter data based on time ranges
    filtered_data = []
    for start_time, end_time in time_ranges:
        mask = (df['elapsed_s'] >= start_time) & (df['elapsed_s'] <= end_time)
        filtered_data.append(df[mask])
    
    # Combine all filtered data
    result_df = pd.concat(filtered_data, ignore_index=True)
    
    # Sort by elapsed time
    result_df = result_df.sort_values('elapsed_s')
    
    # Save to new file
    result_df.to_csv(output_file, index=False)
    print(f"Filtered data saved to {output_file}")
    print(f"Total rows: {len(result_df)}")
    print(f"Time range 1 (-870s to -790s): {len(filtered_data[0])} rows")
    print(f"Time range 2 (-191s to -22s): {len(filtered_data[1])} rows")

def cut_time_ranges_txt(input_file, output_file, time_ranges, time_offset=0, hz_offset=0):
    """
    Cut and save data from specified time ranges from a text file.
    
    Parameters:
    - input_file: path to input TXT file
    - output_file: path to output TXT file
    - time_ranges: list of tuples [(start1, end1), (start2, end2), ...]
    - time_offset: value to add to time values before -191s to glue ranges together
    - hz_offset: value to add to Hz (frequency) values in the second range only
    """
    header_lines = []
    filtered_lines = []
    total_data_lines = 0
    range_counts = [0] * len(time_ranges)
    
    with open(input_file, 'r') as f:
        for line in f:
            # Keep header lines
            if line.startswith('%'):
                header_lines.append(line)
                continue
            
            total_data_lines += 1
            
            # Parse the time value (first column before semicolon)
            try:
                parts = line.split(';')
                if len(parts) >= 2:
                    time_value = float(parts[0].strip())
                    hz_value = float(parts[1].strip())
                    
                    # Check if time is in any of the specified ranges
                    for i, (start_time, end_time) in enumerate(time_ranges):
                        if start_time <= time_value <= end_time:
                            # Apply time offset to first range only
                            if i == 0:  # First range
                                adjusted_time = time_value + time_offset
                                adjusted_hz = hz_value  # No Hz offset for first range
                            else:  # Second range and beyond
                                adjusted_time = time_value
                                adjusted_hz = hz_value + hz_offset  # Hz offset only for second range
                            
                            # Create new line with adjusted values
                            new_line = f"{adjusted_time:.8f}; {adjusted_hz:.8f}\n"
                            filtered_lines.append(new_line)
                            range_counts[i] += 1
                            break
            except ValueError:
                continue
    
    # Write filtered data to output file
    with open(output_file, 'w') as f:
        # Write header
        for line in header_lines:
            f.write(line)
        
        # Write filtered data
        for line in filtered_lines:
            f.write(line)
    
    # Print statistics
    print(f"Filtered data saved to {output_file}")
    print(f"Total data lines in input: {total_data_lines}")
    print(f"Total filtered lines: {len(filtered_lines)}")
    print(f"Time offset applied to first range: {time_offset}")
    print(f"Hz offset applied to second range only: {hz_offset}")
    for i, (start, end) in enumerate(time_ranges):
        print(f"Time range {i+1} ({start}s to {end}s): {range_counts[i]} rows")

if __name__ == "__main__":
    # Define time ranges
    time_ranges = [ 
        (0, 72), # First range
        (72, 145)# Second range
    ]
    
    # Time offset to glue the ranges together (add to times before -191s)
    # For example: if you want -870 to -790 to become -191 to -111, use offset = 680
    time_offset = 0  # Change this value as needed
    
    # Hz offset to add to frequency values in the second range only
    hz_offset = 110  # Change this value as needed
    
    # Use command line arguments if provided
    if len(sys.argv) >= 2:
        input_file = sys.argv[1]
        output_file = sys.argv[2] if len(sys.argv) >= 3 else input_file.replace('.txt', '_filtered.txt')
        
        # Optional: allow time_offset and hz_offset as command line args
        if len(sys.argv) >= 4:
            time_offset = float(sys.argv[3])
        if len(sys.argv) >= 5:
            hz_offset = float(sys.argv[4])
    else:
        # Default file
        input_file = '/Users/vladkovtunovych/exchangefolder/calibration/HZ_voltage/meas_plotter_filtered4.txt'
        output_file = '/Users/vladkovtunovych/exchangefolder/calibration/HZ_voltage/meas_plotter_filtered5.txt'
    
    print(f"Processing {input_file}...")
    cut_time_ranges_txt(input_file, output_file, time_ranges, time_offset, hz_offset)

from manim import *
import numpy as np
import pandas as pd

class FrequencyVoltageAnimation(Scene):
    def construct(self):
        # =====================================================
        # CONFIGURATION SETTINGS
        # =====================================================
        
        # Data file settings
        data_file = '/Users/vladkovtunovych/Downloads/The_measurement_LAO_70V.txt'
        video_file = '/Users/vladkovtunovych/Desktop/auto_scan/Rp100/LAO_gray_crop_4k.mov'
        
        # Plot limits
        xmin = -9000
        xmax = 0
        ymin = None
        ymax = None
        
        # Display settings
        use_offset = True
        base_freq_mhz = 9.875
        y_decimals = 0
        bins = 10.0  # Averaging bin size in seconds
        
        # Animation settings
        animation_duration = 15.0  # seconds for one complete cycle
        
        # Voltage mapping (time in seconds, voltage in volts)
        voltage_map = [
            (-8600, 0),
            (-4400, 70),
            (-4300, 70),
            (-100, 0)
        ]
        
        # =====================================================
        # HELPER FUNCTIONS
        # =====================================================
        
        def time_to_voltage(time_array):
            """Convert time values to voltage using interpolation"""
            times = np.array([point[0] for point in voltage_map])
            voltages = np.array([point[1] for point in voltage_map])
            return np.interp(time_array, times, voltages)
        
        def find_sweep_midpoint():
            """Find the time point where voltage reaches maximum"""
            return voltage_map[1][0]
        
        # =====================================================
        # LOAD AND PROCESS DATA
        # =====================================================
        
        # Read data file
        time_data = []
        frequency_data = []
        
        with open(data_file, 'r') as f:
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
        voltage_data = time_to_voltage(time_data)
        
        # Filter data
        mask = (time_data >= xmin) & (time_data <= xmax)
        if ymin is not None:
            mask = mask & (frequency_data >= ymin)
        if ymax is not None:
            mask = mask & (frequency_data <= ymax)
        
        filtered_time = time_data[mask]
        filtered_voltage = voltage_data[mask]
        filtered_frequency = frequency_data[mask]
        
        # Separate into forward and backward sweeps
        midpoint_time = find_sweep_midpoint()
        forward_mask = filtered_time <= midpoint_time
        backward_mask = filtered_time > midpoint_time
        
        forward_time = filtered_time[forward_mask]
        forward_voltage = filtered_voltage[forward_mask]
        forward_frequency = filtered_frequency[forward_mask]
        
        backward_time = filtered_time[backward_mask]
        backward_voltage = filtered_voltage[backward_mask]
        backward_frequency = filtered_frequency[backward_mask]
        
        # Average data
        def average_data(time, voltage, freq):
            if len(time) == 0:
                return pd.DataFrame(columns=['time', 'voltage', 'frequency'])
            df = pd.DataFrame({'time': time, 'voltage': voltage, 'frequency': freq})
            df = df.sort_values('time')
            bin_edges = np.arange(df['time'].min(), df['time'].max() + bins, bins)
            df['time_bin'] = pd.cut(df['time'], bins=bin_edges, labels=False, include_lowest=True)
            averaged = df.groupby('time_bin').agg({
                'time': 'mean',
                'voltage': 'mean',
                'frequency': 'mean'
            }).reset_index(drop=True)
            return averaged
        
        forward_avg = average_data(forward_time, forward_voltage, forward_frequency)
        backward_avg = average_data(backward_time, backward_voltage, backward_frequency)
        
        # Apply offset
        base_freq_hz = base_freq_mhz * 1e6 if use_offset else 0
        
        forward_freq_offset = (forward_avg['frequency'].values - base_freq_hz) if len(forward_avg) > 0 else np.array([])
        backward_freq_offset = (backward_avg['frequency'].values - base_freq_hz) if len(backward_avg) > 0 else np.array([])
        
        # =====================================================
        # CREATE MANIM OBJECTS
        # =====================================================
        
        # Create axes
        axes = Axes(
            x_range=[0, 70, 10],
            y_range=[
                float(np.min(np.concatenate([forward_freq_offset, backward_freq_offset]))),
                float(np.max(np.concatenate([forward_freq_offset, backward_freq_offset]))),
                10
            ],
            x_length=10,
            y_length=5,
            axis_config={"color": WHITE, "include_numbers": True},
            tips=False
        ).shift(UP * 1.5)
        
        # Create labels
        x_label = Text("Voltage (V)", font_size=24).next_to(axes.x_axis, DOWN)
        y_label = Text(f"Frequency (Hz)", font_size=24).next_to(axes.y_axis, LEFT).rotate(PI/2)
        
        # Add offset label
        if use_offset:
            offset_label = Text(f"+{base_freq_mhz} MHz", font_size=20, color=YELLOW)
            offset_label.to_corner(UL).shift(DOWN * 0.5 + RIGHT * 0.5)
        
        # Title
        title = Text("LaAlO3 70V strain", font_size=32).to_edge(UP)
        
        # Create curves from data
        forward_points = []
        for i in range(len(forward_avg)):
            v = forward_avg['voltage'].values[i]
            f = forward_freq_offset[i]
            point = axes.coords_to_point(v, f)
            forward_points.append(point)
        
        backward_points = []
        for i in range(len(backward_avg)):
            v = backward_avg['voltage'].values[i]
            f = backward_freq_offset[i]
            point = axes.coords_to_point(v, f)
            backward_points.append(point)
        
        # Create forward curve (blue)
        forward_curve = VMobject(color=BLUE, stroke_width=3)
        if len(forward_points) > 1:
            forward_curve.set_points_smoothly(forward_points)
        
        # Create backward curve (red)
        backward_curve = VMobject(color=RED, stroke_width=3)
        if len(backward_points) > 1:
            backward_curve.set_points_smoothly(backward_points)
        
        # Create moving dot
        moving_dot = Dot(color=YELLOW, radius=0.1)
        
        # Note: Video will be composited in post-processing
        # Manim doesn't support embedding videos directly in scenes easily
        # We'll leave space for it and composite later
        has_video = False
        video = None
        
        # =====================================================
        # ANIMATION SEQUENCE
        # =====================================================
        
        # Add static elements
        self.add(axes, x_label, y_label, title)
        if use_offset:
            self.add(offset_label)
        
        # Add curves with low opacity initially
        forward_curve.set_opacity(0.3)
        backward_curve.set_opacity(0.3)
        self.add(forward_curve, backward_curve)
        
        # Add video if available
        if has_video and video is not None:
            self.add(video)
        
        # Add moving dot
        self.add(moving_dot)
        
        # Create animation function
        def update_dot(mob, alpha):
            """Update dot position based on animation progress"""
            # alpha goes from 0 to 1
            
            if alpha <= 0.5:
                # Forward sweep: 0V to 70V
                progress = alpha * 2  # 0 to 1
                current_voltage = progress * 70
                
                # Interpolate frequency on forward sweep
                if len(forward_avg) > 0:
                    current_freq = np.interp(
                        current_voltage,
                        forward_avg['voltage'].values,
                        forward_freq_offset
                    )
                    
                    # Update curve opacity for progressive visibility
                    passed_progress = progress
                    forward_curve.set_opacity(0.3 + 0.7 * passed_progress)
                    backward_curve.set_opacity(0.2)
                else:
                    current_freq = 0
            else:
                # Backward sweep: 70V to 0V
                progress = (alpha - 0.5) * 2  # 0 to 1
                current_voltage = 70 - (progress * 70)
                
                # Interpolate frequency on backward sweep
                if len(backward_avg) > 0:
                    # Reverse arrays for decreasing voltage
                    current_freq = np.interp(
                        current_voltage,
                        backward_avg['voltage'].values[::-1],
                        backward_freq_offset[::-1]
                    )
                    
                    # Update curve opacity
                    forward_curve.set_opacity(0.2)
                    backward_curve.set_opacity(0.3 + 0.7 * progress)
                else:
                    current_freq = 0
            
            # Update dot position
            new_point = axes.coords_to_point(current_voltage, current_freq)
            mob.move_to(new_point)
        
        # Run the animation
        self.play(
            UpdateFromAlphaFunc(moving_dot, update_dot),
            run_time=animation_duration,
            rate_func=linear
        )
        
        # Hold final frame
        self.wait(1)


class FrequencyVoltageLoop(Scene):
    """Looping version of the animation"""
    
    def construct(self):
        # Same setup as above but with looping
        # (Copy the entire construct method from FrequencyVoltageAnimation)
        # and add looping logic
        
        # For now, just call the main animation multiple times
        main_anim = FrequencyVoltageAnimation()
        
        # Run animation 3 times
        for i in range(3):
            main_anim.construct()

#!/usr/bin/env python3
"""
Frequency vs Voltage Animation with Video
Combines Manim-generated plot animation with video footage
"""

from manim import *
import numpy as np
import pandas as pd
from pathlib import Path

# Configuration
CONFIG = {
    'data_file': '/Users/vladkovtunovych/Downloads/The_measurement_LAO_70V.txt',
    'video_file': '/Users/vladkovtunovych/Desktop/auto_scan/Rp100/LAO_gray_crop_4k.mov',
    'xmin': -9000,
    'xmax': 0,
    'ymin': None,
    'ymax': None,
    'use_offset': True,
    'base_freq_mhz': 9.875,
    'bins': 10.0,
    'animation_duration': 15.0,
    'voltage_map': [
        (-8600, 0),
        (-4400, 70),
        (-4300, 70),
        (-100, 0)
    ]
}


class PlotAnimation(Scene):
    """Main plot animation scene"""
    
    def construct(self):
        self.camera.background_color = WHITE
        # Load and process data
        data = self.load_data()
        
        # Create axes with proper scaling
        y_min = float(min(data['forward_freq'].min(), data['backward_freq'].min()))
        y_max = float(max(data['forward_freq'].max(), data['backward_freq'].max()))
        y_range = y_max - y_min
        y_padding = y_range * 0.1
        
        axes = Axes(
            x_range=[0, 75, 10],
            y_range=[y_min - y_padding, y_max + y_padding, y_range / 5],
            x_length=11,
            y_length=5,
            axis_config={
                "color": BLACK,
                "include_numbers": True,
                "font_size": 24,
            },
            tips=False
        )
        
        # Position axes to leave room for video below
        axes.shift(UP * 1.8)
        
        # Labels
        x_label = Text("Voltage (V)", font_size=28, color=BLACK).next_to(axes.x_axis, DOWN, buff=0.3)
        y_label = Text("Frequency (Hz)", font_size=28, color=BLACK).next_to(axes.y_axis, LEFT, buff=0.5).rotate(PI/2)
        title = Text("LaAlO₃ 70V Strain", font_size=36, color=BLACK).to_edge(UP, buff=0.3)
        
        # Offset label
        if CONFIG['use_offset']:
            offset_label = Text(
                f"+{CONFIG['base_freq_mhz']} MHz",
                font_size=24,
                color=ORANGE
            ).to_corner(UL, buff=0.5)
        
        # Create curves
        forward_curve = self.create_curve(axes, data['forward_voltage'], data['forward_freq'], BLUE)
        backward_curve = self.create_curve(axes, data['backward_voltage'], data['backward_freq'], RED)
        
        # Create moving dot
        dot = Dot(color=RED, radius=0.12)
        
        # Add legend
        legend = self.create_legend()
        
        # Add all static elements
        self.add(axes, x_label, y_label, title)
        if CONFIG['use_offset']:
            self.add(offset_label)
        self.add(legend)
        
        # Add curves with initial opacity
        forward_curve.set_opacity(0.3)
        backward_curve.set_opacity(0.3)
        self.add(forward_curve, backward_curve, dot)
        
        # Animate the dot
        self.play(
            UpdateFromAlphaFunc(
                dot,
                lambda m, a: self.update_dot(
                    m, a, axes, data, forward_curve, backward_curve
                )
            ),
            run_time=CONFIG['animation_duration'],
            rate_func=linear
        )
        
        self.wait(0.5)
    
    def load_data(self):
        """Load and process frequency data"""
        # Read data
        time_data = []
        frequency_data = []
        
        with open(CONFIG['data_file'], 'r') as f:
            for line in f:
                if line.startswith('%') or not line.strip():
                    continue
                parts = line.strip().split(';')
                if len(parts) == 2:
                    time_data.append(float(parts[0]))
                    frequency_data.append(float(parts[1]))
        
        time_data = np.array(time_data)
        frequency_data = np.array(frequency_data)
        
        # Convert time to voltage
        voltage_data = self.time_to_voltage(time_data)
        
        # Filter data
        mask = (time_data >= CONFIG['xmin']) & (time_data <= CONFIG['xmax'])
        if CONFIG['ymin'] is not None:
            mask = mask & (frequency_data >= CONFIG['ymin'])
        if CONFIG['ymax'] is not None:
            mask = mask & (frequency_data <= CONFIG['ymax'])
        
        filtered_time = time_data[mask]
        filtered_voltage = voltage_data[mask]
        filtered_frequency = frequency_data[mask]
        
        # Separate sweeps
        midpoint_time = CONFIG['voltage_map'][1][0]
        forward_mask = filtered_time <= midpoint_time
        
        forward_df = self.average_data(
            filtered_time[forward_mask],
            filtered_voltage[forward_mask],
            filtered_frequency[forward_mask]
        )
        
        backward_df = self.average_data(
            filtered_time[~forward_mask],
            filtered_voltage[~forward_mask],
            filtered_frequency[~forward_mask]
        )
        
        # Apply offset
        base_freq_hz = CONFIG['base_freq_mhz'] * 1e6 if CONFIG['use_offset'] else 0
        
        return {
            'forward_voltage': forward_df['voltage'].values,
            'forward_freq': forward_df['frequency'].values - base_freq_hz,
            'backward_voltage': backward_df['voltage'].values,
            'backward_freq': backward_df['frequency'].values - base_freq_hz,
        }
    
    def time_to_voltage(self, time_array):
        """Convert time to voltage using interpolation"""
        times = np.array([p[0] for p in CONFIG['voltage_map']])
        voltages = np.array([p[1] for p in CONFIG['voltage_map']])
        return np.interp(time_array, times, voltages)
    
    def average_data(self, time, voltage, frequency):
        """Average data into bins"""
        if len(time) == 0:
            return pd.DataFrame(columns=['voltage', 'frequency'])
        
        df = pd.DataFrame({'time': time, 'voltage': voltage, 'frequency': frequency})
        df = df.sort_values('time')
        
        bin_edges = np.arange(df['time'].min(), df['time'].max() + CONFIG['bins'], CONFIG['bins'])
        df['time_bin'] = pd.cut(df['time'], bins=bin_edges, labels=False, include_lowest=True)
        
        averaged = df.groupby('time_bin').agg({
            'voltage': 'mean',
            'frequency': 'mean'
        }).reset_index(drop=True)
        
        return averaged
    
    def create_curve(self, axes, voltage, frequency, color):
        """Create a curve from voltage and frequency data"""
        points = [axes.coords_to_point(v, f) for v, f in zip(voltage, frequency)]
        curve = VMobject(color=color, stroke_width=4)
        if len(points) > 1:
            curve.set_points_smoothly(points)
        return curve
    
    def create_legend(self):
        """Create a legend for the plot"""
        forward_line = Line(ORIGIN, RIGHT * 0.5, color=BLUE, stroke_width=4)
        forward_text = Text("Forward (0→70V)", font_size=20, color=BLUE)
        forward_text.next_to(forward_line, RIGHT, buff=0.2)
        forward_item = VGroup(forward_line, forward_text)
        
        backward_line = Line(ORIGIN, RIGHT * 0.5, color=RED, stroke_width=4)
        backward_text = Text("Backward (70→0V)", font_size=20, color=RED)
        backward_text.next_to(backward_line, RIGHT, buff=0.2)
        backward_item = VGroup(backward_line, backward_text)
        
        dot_legend = Dot(color=RED, radius=0.08)
        dot_text = Text("Current", font_size=20, color=RED)
        dot_text.next_to(dot_legend, RIGHT, buff=0.2)
        dot_item = VGroup(dot_legend, dot_text)
        
        legend = VGroup(forward_item, backward_item, dot_item).arrange(DOWN, aligned_edge=LEFT, buff=0.2)
        legend.to_corner(UR, buff=0.5)
        
        return legend
    
    def update_dot(self, dot, alpha, axes, data, forward_curve, backward_curve):
        """Update dot position based on animation progress"""
        if alpha <= 0.5:
            # Forward sweep
            progress = alpha * 2
            voltage = progress * 70
            
            freq = np.interp(
                voltage,
                data['forward_voltage'],
                data['forward_freq']
            )
            
            # Fade in forward curve
            forward_curve.set_opacity(0.3 + 0.7 * progress)
            backward_curve.set_opacity(0.2)
        else:
            # Backward sweep
            progress = (alpha - 0.5) * 2
            voltage = 70 - (progress * 70)
            
            freq = np.interp(
                voltage,
                data['backward_voltage'][::-1],
                data['backward_freq'][::-1]
            )
            
            # Fade in backward curve
            forward_curve.set_opacity(0.2)
            backward_curve.set_opacity(0.3 + 0.7 * progress)
        
        dot.move_to(axes.coords_to_point(voltage, freq))


# Render command:
# manim -pqh frequency_voltage_animation.py PlotAnimation

# To composite with video, use ffmpeg after rendering:
# ffmpeg -i PlotAnimation.mp4 -i LAO_gray_crop_4k.mov -filter_complex \
#   "[1:v]scale=1920:600[vid];[0:v][vid]vstack" \
#   -c:a copy final_output.mp4

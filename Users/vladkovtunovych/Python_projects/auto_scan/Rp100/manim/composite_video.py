#!/usr/bin/env python3
"""
Composite Manim animation with video footage
"""

import subprocess
import os
from pathlib import Path

# Configuration
MANIM_VIDEO = "/Users/vladkovtunovych/Desktop/auto_scan/Rp100/manim/media/videos/frequency_voltage_manim/1080p60/PlotAnimation.mp4"
LAO_VIDEO = "/Users/vladkovtunovych/Desktop/auto_scan/Rp100/LAO_gray_crop_4k.mov"
OUTPUT_VIDEO = "/Users/vladkovtunovych/Desktop/auto_scan/Rp100/manim/frequency_voltage_with_sample.mp4"

# Check if manim video exists, if not use lower quality
if not os.path.exists(MANIM_VIDEO):
    MANIM_VIDEO = "/Users/vladkovtunovych/Desktop/auto_scan/Rp100/manim/media/videos/frequency_voltage_manim/480p15/PlotAnimation.mp4"
    print(f"Using lower quality video: {MANIM_VIDEO}")

def composite_videos():
    """Composite the Manim animation with LAO video using ffmpeg"""
    
    # First, render high quality manim video if not already done
    if not os.path.exists(MANIM_VIDEO):
        print("Rendering high-quality Manim animation...")
        subprocess.run([
            "manim", "-pqh",
            "/Users/vladkovtunovych/Desktop/auto_scan/Rp100/manim/frequency_voltage_manim.py",
            "PlotAnimation"
        ], cwd="/Users/vladkovtunovych/Desktop/auto_scan/Rp100/manim")
    
    print("Compositing videos...")
    
    # FFmpeg command to stack videos vertically
    # Plot on top, video on bottom
    cmd = [
        "ffmpeg",
        "-i", MANIM_VIDEO,
        "-i", LAO_VIDEO,
        "-filter_complex",
        (
            # Scale LAO video to match width of Manim video and set height
            "[1:v]scale=1920:600:force_original_aspect_ratio=decrease,"
            "pad=1920:600:(ow-iw)/2:(oh-ih)/2[vid];"
            # Stack vertically: plot on top, video on bottom
            "[0:v][vid]vstack=inputs=2"
        ),
        "-c:v", "libx264",
        "-preset", "medium",
        "-crf", "18",
        "-pix_fmt", "yuv420p",
        "-y",  # Overwrite output file
        OUTPUT_VIDEO
    ]
    
    try:
        subprocess.run(cmd, check=True)
        print(f"\n✓ Successfully created composite video:")
        print(f"  {OUTPUT_VIDEO}")
    except subprocess.CalledProcessError as e:
        print(f"\n✗ Error during video composition: {e}")
        return False
    
    return True

if __name__ == "__main__":
    print("=" * 60)
    print("Video Composition Script")
    print("=" * 60)
    print(f"\nManim animation: {MANIM_VIDEO}")
    print(f"LAO video: {LAO_VIDEO}")
    print(f"Output: {OUTPUT_VIDEO}")
    print()
    
    success = composite_videos()
    
    if success:
        print("\n" + "=" * 60)
        print("DONE! You can now view the final video.")
        print("=" * 60)

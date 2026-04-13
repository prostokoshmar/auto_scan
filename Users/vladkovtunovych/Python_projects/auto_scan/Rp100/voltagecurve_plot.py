from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

#!/usr/bin/env python3
"""
voltagecurve_plot.py

Read an RP100 CSV-style log (comments start with '#') and plot voltage vs seconds.
"""
Lfont = 25  # Label font size
def read_log(path: Path) -> pd.DataFrame:
    # pandas can skip comment lines beginning with '#'
    df = pd.read_csv(path, comment="#", skip_blank_lines=True)
    # Accept either 'elapsed_s' (preferred) or compute from unix_time_s if needed
    if "elapsed_s" not in df.columns and "unix_time_s" in df.columns:
        df["elapsed_s"] = df["unix_time_s"] - df["unix_time_s"].iloc[0]
    return df


def plot_voltage(df: pd.DataFrame, out: Path | None, show: bool) -> None:
    if "voltage_V" not in df.columns:
        raise SystemExit("Input does not contain 'voltage_V' column.")
    if "elapsed_s" not in df.columns:
        raise SystemExit("Input does not contain 'elapsed_s' column.")

    x = df["elapsed_s"].astype(float)
    y = df["voltage_V"].astype(float)

    #plt.style.use("seaborn-v0_8-darkgrid")  # Updated style name for newer matplotlib
    fig, ax = plt.subplots(figsize=(6,6))
    ax.plot(x, y, marker=".", linestyle="-", color="C0", label="voltage_V")
    ax.set_xlabel("Elapsed time (s)", fontsize = Lfont)
    ax.set_ylabel("Voltage (V)", fontsize = Lfont)
    ax.set_title("Voltage vs elapsed seconds", fontsize = Lfont)
    ax.legend()
    ax.grid(True)
    plt.tick_params(axis='both', which='major', labelsize=Lfont - 5)
    fig.tight_layout()
    if out:
        fig.savefig(out, dpi=150)
        print(f"Saved plot to: {out}")
    if show:
        plt.show()


def main():
    logfile = Path("/Users/vladkovtunovych/Desktop/auto_scan/Rp100/last_cvs/wide.csv")
    out = None  # Set to Path("output.png") if you want to save
    show = True  # Set to False if you don't want to show the plot
    
    if not logfile.exists():
        raise SystemExit(f"File not found: {logfile}")

    df = read_log(logfile)
    plot_voltage(df, out, show)


if __name__ == "__main__":
    main()